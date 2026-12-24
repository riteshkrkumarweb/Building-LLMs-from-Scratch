# Top-k Sampling in Large Language Models

## Table of Contents

- [1. Why Decoding Strategies Are Needed](#1-why-decoding-strategies-are-needed)
- [2. From Greedy Decoding to Probabilistic Sampling](#2-from-greedy-decoding-to-probabilistic-sampling)
  - [2.1 Greedy decoding](#21-greedy-decoding)
  - [2.2 Multinomial sampling](#22-multinomial-sampling)
- [3. The Limitation of Temperature Scaling Alone](#3-the-limitation-of-temperature-scaling-alone)
- [4. What Top-k Sampling Does](#4-what-top-k-sampling-does)
  - [4.1 Selecting the top K logits](#41-selecting-the-top-k-logits)
  - [4.2 Masking the remaining logits](#42-masking-the-remaining-logits)
  - [4.3 Applying softmax after filtering](#43-applying-softmax-after-filtering)
- [5. Combining Top-k Sampling with Temperature](#5-combining-top-k-sampling-with-temperature)
- [6. PyTorch Implementation](#6-pytorch-implementation)
  - [6.1 Inspecting top-k values and indices](#61-inspecting-top-k-values-and-indices)
  - [6.2 Filtering logits](#62-filtering-logits)
  - [6.3 Generating tokens with top-k and temperature](#63-generating-tokens-with-top-k-and-temperature)
- [7. Understanding the Generation Loop](#7-understanding-the-generation-loop)
- [8. Choosing K and Temperature](#8-choosing-k-and-temperature)
- [9. Common Mistakes and Important Clarifications](#9-common-mistakes-and-important-clarifications)
- [10. Key Takeaways](#10-key-takeaways)
- [11. Glossary](#11-glossary)
- [References](#references)

---

## 1. Why Decoding Strategies Are Needed

A language model produces a score for every token in its vocabulary when it predicts the next token. These scores are called **logits**. A vocabulary may contain tens of thousands of possible tokens, but only a small subset is likely to make sense in a given context.

The model's logits are converted into probabilities with softmax. A decoding strategy determines how the next token is selected from those probabilities.

Two broad choices are possible:

1. Select the highest-probability token every time. This is deterministic and is called **greedy decoding**.
2. Sample a token from a probability distribution. This introduces variation because a token other than the most likely one can sometimes be selected.

Top-k sampling improves probability-based sampling by limiting the candidate set to the K tokens with the highest logits.

### The overall idea

Suppose the prompt is:

> Every effort moves you ...

The model might assign probabilities to continuations such as `forward`, `toward`, `closer`, and many other vocabulary tokens. A token such as `pizza` might also receive a small nonzero probability, even though it is an implausible continuation.

Temperature can make the distribution more or less concentrated, but by itself it does not remove low-probability vocabulary entries. Top-k sampling addresses this by removing all but the K highest-scoring candidates before sampling.

## 2. From Greedy Decoding to Probabilistic Sampling

### 2.1 Greedy decoding

Greedy decoding chooses the token with the largest logit (equivalently, the largest softmax probability):

$$
\text{next token ID} = \arg\max_i z_i
$$

where $z_i$ is the logit for vocabulary token $i$.

In PyTorch:

```python
next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
```

**Meaning:** `argmax` returns the index of the largest value.

**Real example:** If the next-token probabilities are `[0.10, 0.70, 0.15, 0.05]`, greedy decoding always selects token ID `1`, whose probability is `0.70`.

**How it works:** The same input and model parameters produce the same logits, so `argmax` selects the same token on every run.

**Why it matters:** Greedy decoding is simple and reproducible, but it does not explore alternative continuations. It can also produce repetitive or overly predictable text.

### 2.2 Multinomial sampling

Instead of always selecting the largest probability, sample a token according to the probability distribution.

For example, suppose the probabilities are:

| Token | Probability |
|---|---:|
| `forward` | 0.58 |
| `toward` | 0.34 |
| `closer` | 0.07 |
| `inches` | 0.01 |

A sample is not guaranteed to be `forward`. However, `forward` is more likely to be selected because it has the largest probability.

PyTorch provides `torch.multinomial()` for this operation:

```python
next_token_id = torch.multinomial(
    probabilities,
    num_samples=1,
)
```

`num_samples=1` means that one token ID is drawn for each probability row.

Sampling is stochastic: repeated calls can return different token IDs even when the probability distribution is unchanged. The distribution still controls how likely each token is to be selected.

## 3. The Limitation of Temperature Scaling Alone

Temperature scaling changes the sharpness of a probability distribution. It operates on logits before softmax:

$$
P(x_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

where:

- $z_i$ is the logit for token $i$.
- $T$ is the temperature, which must be greater than zero.
- $P(x_i)$ is the resulting probability for token $i$.

The general behavior is:

| Temperature | Distribution | Typical effect |
|---|---|---|
| $T < 1$ | Sharper | Concentrates probability around high-logit tokens |
| $T = 1$ | Unscaled | Uses the original softmax distribution |
| $T > 1$ | Flatter | Gives lower-ranked tokens relatively more probability |

A high temperature can make unlikely tokens more competitive. It does not remove them from the candidate set. For example, even an implausible token can retain a small probability and therefore still be sampled.

**The problem:** Temperature adjusts the distribution over the vocabulary, but the full vocabulary remains eligible for selection. Top-k sampling adds a candidate restriction.

## 4. What Top-k Sampling Does

Top-k sampling retains only the K tokens with the highest logits and excludes every other token from being selected at that step.

- `top_k = 1`: only the highest-logit token remains. Sampling becomes equivalent to greedy selection.
- A small `top_k`: only a small set of strong candidates can be sampled.
- A larger `top_k`: more alternatives remain available.
- `top_k = vocabulary_size`: no candidates are removed; this is ordinary sampling from the full vocabulary after temperature scaling.

### 4.1 Selecting the top K logits

Assume the next-token logits are:

```python
next_token_logits = torch.tensor([
    2.10,  # token 0
    1.25,  # token 1
    6.75,  # token 2
    4.51,  # token 3
    0.80,  # token 4
    2.70,  # token 5
    1.90,  # token 6
    6.28,  # token 7
])
```

For `top_k = 3`, the three largest values are `6.75`, `6.28`, and `4.51`. Their token IDs are `2`, `7`, and `3` respectively.

PyTorch's `torch.topk()` returns both the selected values and their original indices:

```python
top_k_values, top_k_indices = torch.topk(
    next_token_logits,
    k=3,
)
```

- `top_k_values` contains the highest K logits.
- `top_k_indices` contains the vocabulary positions of those logits.

The returned values are sorted from largest to smallest by default. The indices are the original token IDs, not their new positions in the sorted result.

### 4.2 Masking the remaining logits

Softmax assigns a probability to every finite logit. To make excluded tokens impossible to sample, replace their logits with negative infinity:

$$
z_i' =
\begin{cases}
z_i & \text{if token } i \text{ is in the top K} \\
-\infty & \text{otherwise}
\end{cases}
$$

For a masked logit of negative infinity:

$$
\exp(-\infty) = 0
$$

Therefore, softmax assigns that token a probability of zero.

A robust way to keep exactly K selected entries is to create a tensor filled with negative infinity and scatter the top K values back into their original positions:

```python
filtered_logits = torch.full_like(
    next_token_logits,
    float("-inf"),
)

filtered_logits.scatter_(
    dim=-1,
    index=top_k_indices,
    src=top_k_values,
)
```

After this operation, only the selected K positions contain their original logits. All other positions contain negative infinity.

The transcript also demonstrates a cutoff-based method: find the smallest value among the top K and replace logits below that threshold with negative infinity. That approach is concise, but ties at the cutoff can leave more than K tokens. The scatter-based implementation above keeps exactly K selected indices.

### 4.3 Applying softmax after filtering

Now apply softmax to the filtered logits:

```python
probabilities = torch.softmax(filtered_logits, dim=-1)
```

Only the selected K tokens receive nonzero probabilities. Their probabilities are renormalized so that they add up to one:

$$
\sum_{i=1}^{V} P(x_i) = 1
$$

where $V$ is the vocabulary size. The excluded tokens contribute zero to this sum.

The next token can now be sampled from this restricted distribution:

```python
next_token_id = torch.multinomial(
    probabilities,
    num_samples=1,
)
```

## 5. Combining Top-k Sampling with Temperature

Top-k sampling and temperature solve related but different problems:

- **Top-k** determines which tokens are eligible to be selected.
- **Temperature** controls how probability is distributed among the eligible tokens.
- **Multinomial sampling** makes the actual probabilistic selection.

The complete sequence is:

```text
GPT model
   │
   ▼
Next-token logits
   │
   ▼
Keep the top K logits
   │
   ▼
Replace all other logits with -infinity
   │
   ▼
Divide the remaining logits by temperature
   │
   ▼
Softmax
   │
   ▼
Probability distribution over the K candidates
   │
   ▼
Multinomial sampling
   │
   ▼
Next token ID
```

Mathematically, define the top-k filtered logits as $z_i'$. Then:

$$
P(x_i) = \frac{\exp(z_i' / T)}{\sum_j \exp(z_j' / T)}
$$

For excluded tokens, $z_i' = -\infty$, so their probability is zero.

### Does the order of top-k and temperature matter?

For positive temperature, dividing all logits in one row by the same positive number does not change their ranking. Therefore, selecting the top K logits before or after temperature scaling selects the same token IDs, except for implementation details involving ties and floating-point precision.

The implementation below follows the sequence used in the transcript: top-k filtering, temperature scaling, softmax, and multinomial sampling.

## 6. PyTorch Implementation

The following examples assume that the GPT model returns a logits tensor with shape `(batch_size, sequence_length, vocabulary_size)`.

### 6.1 Inspecting top-k values and indices

```python
import torch

next_token_logits = torch.tensor([
    [2.10, 1.25, 6.75, 4.51, 0.80, 2.70, 1.90, 6.28]
])

# Keep the three largest logits in the row.
top_k_values, top_k_indices = torch.topk(
    next_token_logits,
    k=3,
    dim=-1,
)

print("Top-k values:", top_k_values)
print("Top-k token IDs:", top_k_indices)
```

Expected values (ordering shown from largest to smallest):

```text
Top-k values:     6.75, 6.28, 4.51
top-k token IDs:  2, 7, 3
```

The values show how strongly the model scores the candidates. The indices tell us which vocabulary entries those scores belong to.

### 6.2 Filtering logits

This helper accepts a two-dimensional logits tensor with shape `(batch_size, vocabulary_size)` and keeps exactly K indices in each row.

```python
import torch


def filter_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Keep exactly top_k logits per row and mask the rest with -infinity."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape (batch_size, vocabulary_size)")

    vocab_size = logits.size(-1)

    if not 1 <= top_k <= vocab_size:
        raise ValueError("top_k must be between 1 and the vocabulary size")

    # Find the K largest values and their vocabulary indices.
    top_values, top_indices = torch.topk(
        logits,
        k=top_k,
        dim=-1,
    )

    # Start with every candidate excluded.
    filtered_logits = torch.full_like(logits, float("-inf"))

    # Restore only the selected K values at their original positions.
    filtered_logits.scatter_(
        dim=-1,
        index=top_indices,
        src=top_values,
    )

    return filtered_logits


example_logits = torch.tensor([
    [2.10, 1.25, 6.75, 4.51, 0.80, 2.70, 1.90, 6.28]
])

filtered_logits = filter_top_k(example_logits, top_k=3)
probabilities = torch.softmax(filtered_logits, dim=-1)

print("Filtered logits:", filtered_logits)
print("Probabilities:", probabilities)
print("Probability sum:", probabilities.sum(dim=-1))
```

Expected behavior:

- The logits at token IDs `2`, `3`, and `7` remain finite.
- Every other logit becomes negative infinity.
- Only three probabilities are nonzero.
- The probability sum for each row is approximately `1.0`.

### 6.3 Generating tokens with top-k and temperature

This function demonstrates the complete decoding method for one prompt. It assumes that `model(input_ids)` returns logits shaped `(1, sequence_length, vocabulary_size)`.

```python
import torch


def generate_top_k(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    top_k: int | None = 25,
    temperature: float | None = 1.0,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    """Generate tokens from one prompt using top-k and temperature sampling.

    Set temperature=None to use greedy decoding instead of sampling.
    """

    if input_ids.ndim != 2 or input_ids.size(0) != 1:
        raise ValueError("input_ids must have shape (1, sequence_length)")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")

    if context_size <= 0:
        raise ValueError("context_size must be positive")

    if temperature is not None and temperature <= 0:
        raise ValueError("temperature must be positive, or None for greedy decoding")

    if temperature is not None and top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")

    # Keep the model's current mode so it can be restored afterward.
    was_training = model.training
    model.eval()

    try:
        # Generation does not need gradient computation.
        with torch.inference_mode():
            generated_ids = input_ids

            for _ in range(max_new_tokens):
                # The model can only receive the most recent context_size tokens.
                model_input = generated_ids[:, -context_size:]

                # Expected shape: (1, current_sequence_length, vocabulary_size).
                logits = model(model_input)

                # Only the final position predicts the next token.
                next_token_logits = logits[:, -1, :]

                if temperature is None:
                    # Greedy decoding: select the largest logit.
                    next_token = torch.argmax(
                        next_token_logits,
                        dim=-1,
                        keepdim=True,
                    )
                else:
                    # Optionally restrict the candidate set to the top K tokens.
                    if top_k is not None:
                        vocab_size = next_token_logits.size(-1)
                        k = min(top_k, vocab_size)
                        next_token_logits = filter_top_k(
                            next_token_logits,
                            top_k=k,
                        )

                    # Temperature changes the distribution over the candidates.
                    scaled_logits = next_token_logits / temperature

                    # Convert the remaining logits into probabilities.
                    probabilities = torch.softmax(
                        scaled_logits,
                        dim=-1,
                    )

                    # Draw one token ID from each probability row.
                    next_token = torch.multinomial(
                        probabilities,
                        num_samples=1,
                    )

                # Append the selected token to the generated sequence.
                generated_ids = torch.cat(
                    (generated_ids, next_token),
                    dim=1,
                )

                # Stop after appending the end-of-sequence token.
                if eos_token_id is not None and next_token.item() == eos_token_id:
                    break

            return generated_ids

    finally:
        # Restore the model's original training/evaluation mode.
        model.train(was_training)
```

Example call:

```python
# input_ids is the tokenized prompt with shape (1, prompt_length).
# model is the GPT model whose forward method returns logits.

output_ids = generate_top_k(
    model=model,
    input_ids=input_ids,
    max_new_tokens=15,
    context_size=256,
    top_k=25,
    temperature=1.4,
    eos_token_id=None,
)

# Decode output_ids with the tokenizer used by the model.
```

The example uses `top_k=25` and `temperature=1.4`, matching the demonstration values in the transcript. These are example settings, not universal best values.

## 7. Understanding the Generation Loop

Autoregressive generation repeats the same prediction process:

1. Start with the prompt token IDs.
2. Crop the sequence to the model's supported context window.
3. Run the model to obtain logits.
4. Select the logits at the final sequence position.
5. Apply top-k filtering, if enabled.
6. Divide by temperature, apply softmax, and sample—or use `argmax` for greedy decoding.
7. Append the selected token ID to the sequence.
8. Repeat until the token limit or an end-of-sequence token is reached.

### Important tensor shapes

Let:

- $B$ = batch size (the implementation above uses $B=1$).
- $T$ = number of input tokens in the current context.
- $V$ = vocabulary size.
- $K$ = number of retained candidates.

| Stage | Shape | Explanation |
|---|---|---|
| Input token IDs | `(B, T)` | Token IDs supplied to the model |
| Model logits | `(B, T, V)` | One vocabulary-sized score vector per input position |
| Final-position logits | `(B, V)` | Scores used to predict the next token |
| Top-k values and indices | `(B, K)` | The retained scores and their vocabulary positions |
| Filtered logits | `(B, V)` | K finite logits and the rest negative infinity |
| Softmax probabilities | `(B, V)` | Probability distribution over the retained candidates |
| Sampled token ID | `(B, 1)` | One selected token per sequence |
| Updated sequence | `(B, T + 1)` | Original sequence plus the new token |

The generation function uses only the final position's logits because the model is choosing one next token at a time. Earlier positions were already used to construct the current context.

## 8. Choosing K and Temperature

K and temperature should be considered together because they control different parts of the sampling process.

| Setting | Candidate set | Distribution among candidates |
|---|---|---|
| Small K, low temperature | Very restricted | Strongly favors the highest-scoring candidate |
| Small K, high temperature | Very restricted | Spreads probability across the few retained candidates |
| Large K, low temperature | Broad candidate set | Still strongly favors the highest-scoring candidates |
| Large K, high temperature | Broad candidate set | More probability can reach lower-ranked candidates |

Practical interpretation:

- Decreasing K removes more alternatives.
- Increasing K allows more alternatives to remain eligible.
- Decreasing temperature concentrates probability on the strongest remaining candidates.
- Increasing temperature flattens the distribution among the remaining candidates.

The transcript's demonstration uses:

- `top_k = 25`
- `temperature = 1.4`
- `max_new_tokens = 15`
- A vocabulary size of `50,257`

Treat these as demonstration settings. The appropriate values depend on the model, prompt, task, and desired output behavior.

## 9. Common Mistakes and Important Clarifications

### 9.1 Applying softmax before top-k filtering

The described workflow filters logits before softmax. If softmax is applied first and the excluded probabilities are not masked and renormalized correctly, excluded tokens can still be sampled. Masking logits with negative infinity before softmax is a direct and stable way to make their probabilities zero.

### 9.2 Confusing logits with token IDs

`torch.topk()` returns values and indices. The values are model scores; the indices identify vocabulary entries. The token ID is the index, not the logit value.

### 9.3 Forgetting to use the final sequence position

For logits shaped `(B, T, V)`, next-token generation uses:

```python
next_token_logits = logits[:, -1, :]
```

This selects the vocabulary scores at the last input position.

### 9.4 Setting K larger than the vocabulary

K cannot exceed the number of vocabulary entries. A robust implementation can clamp K to the vocabulary size or raise a clear validation error.

### 9.5 Using zero or negative temperature

Temperature must be strictly greater than zero when scaling logits. A value of zero would require division by zero. Use a separate greedy-decoding branch when deterministic selection is desired.

### 9.6 Thinking top-k prevents overfitting

Top-k sampling changes the decoding distribution. It does not change the trained model parameters, its training data, or what it has memorized.

A sampled continuation that does not appear verbatim in a small training book is not proof that overfitting has been solved. A model can still be overfit and generate novel combinations of memorized patterns. Overfitting must be assessed with evidence such as training-versus-validation performance and behavior on genuinely held-out data.

### 9.7 Assuming more randomness means better text

Sampling can increase diversity, but it can also select a less suitable continuation. Top-k limits the candidate set; it does not guarantee grammatical, factual, or coherent output.

### 9.8 Assuming K=1 is meaningfully stochastic

When only one candidate remains, its probability is 1 after softmax. Multinomial sampling therefore always selects that candidate. Top-k sampling with `K=1` is equivalent to greedy selection, regardless of positive temperature.

### 9.9 Ignoring ties at the top-k cutoff

A cutoff-based mask such as `logits < kth_largest_value` can retain more than K entries when multiple tokens tie at the cutoff. Using the indices returned by `torch.topk()` with `scatter_()` keeps exactly K entries.

## 10. Key Takeaways

- Greedy decoding always selects the highest-logit token.
- Multinomial sampling selects tokens probabilistically according to their probabilities.
- Temperature rescales logits before softmax and changes the sharpness of the distribution.
- Temperature alone leaves the full vocabulary eligible for selection.
- Top-k sampling retains only the K highest-scoring token candidates.
- Replacing excluded logits with negative infinity makes their softmax probabilities zero.
- The combined decoding sequence is: **logits → top-k filtering → temperature scaling → softmax → multinomial sampling**.
- Top-k and temperature control token selection; they do not retrain the model or remove model overfitting.

## 11. Glossary

| Term | Meaning |
|---|---|
| Logit | An unnormalized score produced by the model for a vocabulary token |
| Vocabulary | The collection of token IDs available to the tokenizer/model |
| Greedy decoding | Selecting the token with the highest logit or probability |
| Sampling | Randomly selecting an outcome according to a probability distribution |
| Multinomial sampling | Sampling one or more categorical outcomes using supplied probabilities |
| Temperature | A positive scaling value applied to logits before softmax |
| Top-k sampling | Restricting the eligible next tokens to the K highest-scoring candidates |
| Softmax | A function that converts a vector of logits into probabilities that sum to one |
| Negative infinity | A value whose exponential is zero, so softmax assigns it zero probability when other logits are finite |
| EOS token | A special end-of-sequence token that can stop generation |
| Decoding | The process of selecting token IDs from model output scores to generate text |

## References

- **Source:** “Top-k sampling in Large Language Models” — https://2outube.com/watch?v=EhU32O7DkA4
