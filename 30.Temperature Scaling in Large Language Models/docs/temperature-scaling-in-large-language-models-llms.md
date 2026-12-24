# Temperature Scaling in Large Language Models (LLMs)

Temperature scaling is a decoding technique that controls how concentrated or spread out an LLM's next-token probability distribution is. It is applied to the model's logits **before softmax** and is commonly combined with probabilistic token sampling.

## Table of Contents

- [1. From Greedy Decoding to Sampling](#1-from-greedy-decoding-to-sampling)
  - [1.1 The next-token prediction pipeline](#11-the-next-token-prediction-pipeline)
  - [1.2 Greedy decoding](#12-greedy-decoding)
  - [1.3 Probabilistic sampling](#13-probabilistic-sampling)
- [2. Sampling from a Token Distribution](#2-sampling-from-a-token-distribution)
  - [2.1 What sampling means](#21-what-sampling-means)
  - [2.2 Sampling with PyTorch](#22-sampling-with-pytorch)
- [3. Temperature Scaling](#3-temperature-scaling)
  - [3.1 Definition and equation](#31-definition-and-equation)
  - [3.2 Temperature below one](#32-temperature-below-one)
  - [3.3 Temperature equal to one](#33-temperature-equal-to-one)
  - [3.4 Temperature above one](#34-temperature-above-one)
  - [3.5 Extreme temperatures](#35-extreme-temperatures)
- [4. Why Temperature Changes the Distribution](#4-why-temperature-changes-the-distribution)
- [5. Implementing Temperature Sampling in PyTorch](#5-implementing-temperature-sampling-in-pytorch)
  - [5.1 Sampling one next token](#51-sampling-one-next-token)
  - [5.2 Integrating sampling into autoregressive generation](#52-integrating-sampling-into-autoregressive-generation)
  - [5.3 Greedy decoding versus temperature sampling](#53-greedy-decoding-versus-temperature-sampling)
- [6. Choosing a Temperature](#6-choosing-a-temperature)
- [7. Common Mistakes and Important Clarifications](#7-common-mistakes-and-important-clarifications)
- [8. Key Takeaways](#8-key-takeaways)
- [9. Glossary](#9-glossary)
- [References](#references)

---

## 1. From Greedy Decoding to Sampling

An autoregressive language model predicts a probability distribution over the vocabulary for the next token. A vocabulary may contain tens of thousands of token IDs, and each ID receives a score from the model.

The model's output does not directly tell the generation procedure that one token must always be selected. A decoding strategy decides how to choose a token from the model's scores.

### 1.1 The next-token prediction pipeline

For a prompt such as:

```text
Every effort moves you
```

The model processes the token IDs and produces a logit vector for the next-token position. The vector has one value per vocabulary item.

The usual sequence is:

1. Pass the prompt through the model.
2. Extract the logits at the final sequence position.
3. Convert those logits into probabilities with softmax.
4. Select or sample the next token according to a decoding strategy.
5. Append the selected token to the prompt and repeat.

The logit vector for the final position has shape `(batch_size, vocab_size)` after selecting the last sequence position. For one prompt, the shape is `(1, vocab_size)`.

### 1.2 Greedy decoding

Greedy decoding always selects the token with the largest logit or, equivalently, the largest softmax probability.

For logits \(z\), the selected token ID is:

$$
\hat{i} = \operatorname{argmax}_i z_i
$$

Because softmax preserves the ordering of logits, using `argmax` on logits gives the same token as using `argmax` on softmax probabilities.

PyTorch example:

```python
import torch

# Example logits for four possible next tokens.
logits = torch.tensor([[2.0, 5.0, 1.0, 3.0]])

# Select the index with the largest score.
next_token_id = torch.argmax(logits, dim=-1, keepdim=True)

print(next_token_id)  # tensor([[1]])
```

**Meaning:** the token with the highest score is always selected.

**Real example:** if `forward` has the largest probability after the prompt `Every effort moves you`, greedy decoding always chooses `forward` at that step.

**Limitation:** greedy decoding is deterministic for fixed model outputs. It does not explore other plausible tokens, even when those tokens also have meaningful probability.

### 1.3 Probabilistic sampling

Instead of always selecting the most likely token, sampling chooses a token randomly according to the probability distribution.

Suppose the next-token probabilities are:

| Candidate token | Probability |
|---|---:|
| `forward` | 0.58 |
| `towards` | 0.34 |
| `closer` | 0.07 |
| `inches` | 0.01 |

The model is more likely to select `forward`, but it can also select `towards`, `closer`, or `inches`. A token with a higher probability is more likely to be selected; it is not guaranteed to be selected.

Sampling can introduce variation between generations from the same prompt. Whether that variation is useful depends on the probability distribution and the decoding settings.

---

## 2. Sampling from a Token Distribution

### 2.1 What sampling means

A probability distribution assigns a probability to every possible next token. The probabilities are non-negative and sum to one:

$$
\sum_{i=1}^{V} p_i = 1
$$

where \(V\) is the vocabulary size and \(p_i\) is the probability assigned to token \(i\).

A sampling operation draws a token ID according to these probabilities. A token with probability 0.58 should be selected more frequently than a token with probability 0.01 over many repeated draws, although the exact observed counts vary randomly.

For one next-token draw, this is commonly described as categorical sampling. Repeated categorical draws produce counts that follow a multinomial distribution. PyTorch exposes this sampling operation through `torch.multinomial`.

### 2.2 Sampling with PyTorch

```python
import torch

# Each row represents a probability distribution over four tokens.
probabilities = torch.tensor([[0.58, 0.34, 0.07, 0.01]])

# Draw one token ID according to the probabilities.
next_token_id = torch.multinomial(probabilities, num_samples=1)

print(next_token_id)
```

The result can be any of the token IDs `0`, `1`, `2`, or `3`. Token ID `0` is more likely than token ID `3` because its probability is larger.

To observe the frequency over many independent draws:

```python
# Draw 1,000 samples from the same distribution.
samples = torch.multinomial(
    probabilities,
    num_samples=1000,
    replacement=True,
)

# Count how often each token ID was selected.
counts = torch.bincount(samples.reshape(-1), minlength=4)

print(counts)
```

The counts will not necessarily equal the expected counts exactly. With the example probabilities, the expected counts are approximately 580, 340, 70, and 10, but a real run will normally differ.

`replacement=True` allows the same token ID to be drawn repeatedly. This is appropriate when simulating repeated next-token choices from the same fixed distribution.

---

## 3. Temperature Scaling

Temperature scaling modifies the shape of the next-token probability distribution. It is applied to the logits before softmax.

### 3.1 Definition and equation

Let:

- \(z_i\) be the logit for token \(i\).
- \(T\) be the temperature, where \(T > 0\).
- \(V\) be the vocabulary size.

First divide every logit by the same temperature:

$$
z_i' = \frac{z_i}{T}
$$

Then apply softmax:

$$
p_i = \frac{\exp(z_i/T)}{\sum_{j=1}^{V}\exp(z_j/T)}
$$

The resulting probabilities are used by the sampling operation.

The complete sequence is:

<escape>Logits → divide by temperature → softmax → sample a token ID → append the token</escape>

Temperature does not change the model's learned parameters. It changes the probability distribution used during decoding.

### 3.2 Temperature below one

When \(0 < T < 1\), dividing logits by a number smaller than one increases the magnitude of their differences. Softmax therefore produces a more concentrated, sharper distribution.

For example, a token that already has the highest logit becomes more dominant relative to lower-logit alternatives.

**Effects:**

- The highest-scoring token becomes more likely.
- Lower-probability alternatives become less likely.
- Sampling becomes less varied and more similar to greedy decoding.
- The output is often more predictable, but may become repetitive or overly rigid.

The transcript illustrates this with a temperature of `0.1`, which makes the highest-probability candidate dominate the distribution.

### 3.3 Temperature equal to one

When \(T = 1\):

$$
p_i = \frac{\exp(z_i)}{\sum_{j=1}^{V}\exp(z_j)}
$$

This is the ordinary softmax distribution. No temperature-based rescaling occurs.

### 3.4 Temperature above one

When \(T > 1\), dividing logits by a number larger than one reduces the differences between them. Softmax produces a flatter distribution.

**Effects:**

- The highest-probability token becomes less dominant.
- More alternative tokens receive meaningful probability.
- Generations become more varied and less predictable.
- Very high temperatures can increase the chance of implausible or incoherent tokens.

The transcript demonstrates this with a temperature of `5`, which makes the distribution noticeably flatter and gives less likely candidates more opportunity to be sampled.

### 3.5 Extreme temperatures

| Temperature | Distribution behavior | Sampling behavior |
|---|---|---|
| \(T \to 0^+\) | Concentrates on the highest-logit token (assuming a unique maximum). | Approaches greedy selection. |
| \(0 < T < 1\) | Sharper than ordinary softmax. | More conservative and predictable. |
| \(T = 1\) | Original softmax distribution. | Uses the model's unscaled probabilities. |
| \(T > 1\) | Flatter than ordinary softmax. | More variety and more risk of weak choices. |
| \(T \to \infty\) | Approaches a uniform distribution over the finite vocabulary. | Tokens become nearly equally likely. |

Temperature must be strictly positive in the formula. A value of zero would require division by zero. When deterministic greedy decoding is desired, use `argmax` rather than setting temperature to zero.

---

## 4. Why Temperature Changes the Distribution

Softmax converts relative logit differences into relative probabilities. Temperature changes those differences before softmax.

For any two tokens \(i\) and \(j\), the ratio of their probabilities is:

$$
\frac{p_i}{p_j} = \exp\left(\frac{z_i-z_j}{T}\right)
$$

This equation explains the effect of temperature:

- When \(T\) decreases, the logit difference is divided by a smaller number. The probability ratio moves farther away from one, making the stronger token more dominant.
- When \(T\) increases, the logit difference is divided by a larger number. The probability ratio moves closer to one, making the two tokens more similar in probability.

### Example with two candidate tokens

Suppose token A has logit `4` and token B has logit `2`.

The logit difference is `2`.

- At \(T=1\), the probability ratio is \(e^2\).
- At \(T=0.5\), the probability ratio is \(e^4\), so token A is much more dominant.
- At \(T=2\), the probability ratio is \(e^1\), so the two probabilities are closer together.

This is why temperature changes the sharpness of the distribution without changing the original ordering of logits. For any positive temperature, the highest logit remains the highest-probability token after softmax.

### Temperature and entropy

Entropy measures how spread out or uncertain a probability distribution is:

$$
H(P) = -\sum_{i=1}^{V} p_i \log p_i
$$

For a fixed logit vector, increasing temperature makes the softmax distribution more diffuse and increases its entropy; decreasing temperature concentrates probability mass and lowers entropy. At the limiting extremes, a unique maximum logit gives a concentrated distribution as \(T \to 0^+\), while \(T \to \infty\) approaches the uniform distribution.

The word *temperature* is an analogy: higher temperature corresponds to a more dispersed distribution, while lower temperature corresponds to a more concentrated distribution. It is not a physical temperature inside the model.

---

## 5. Implementing Temperature Sampling in PyTorch

### 5.1 Sampling one next token

A common decoding step receives logits for the next token, scales them, converts them to probabilities, and samples one token ID.

```python
import torch
import torch.nn.functional as F


def sample_next_token(logits: torch.Tensor, temperature: float = 1.0):
    """Sample one token ID from a batch of next-token logits.

    Args:
        logits: Tensor with shape (batch_size, vocab_size).
        temperature: Positive temperature used to scale logits.

    Returns:
        Tensor with shape (batch_size, 1) containing sampled token IDs.
    """
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")

    # Scale logits before applying softmax.
    scaled_logits = logits / temperature

    # Convert each row into a probability distribution.
    probabilities = F.softmax(scaled_logits, dim=-1)

    # Draw one token ID from each row's distribution.
    next_token_ids = torch.multinomial(probabilities, num_samples=1)

    return next_token_ids


# A batch containing one distribution over four vocabulary tokens.
example_logits = torch.tensor([[2.0, 5.0, 1.0, 3.0]])

sampled_id = sample_next_token(example_logits, temperature=0.8)
print(sampled_id)
```

**How it works:**

1. `logits / temperature` adjusts the differences between token scores.
2. `F.softmax(..., dim=-1)` converts scores into probabilities whose rows sum to one.
3. `torch.multinomial(..., num_samples=1)` samples one token ID from each row.

The sampled ID can vary between runs because sampling is stochastic. For repeatable experiments, set and control the random seed.

### 5.2 Integrating sampling into autoregressive generation

The following function shows the temperature-sampling portion of a GPT-style generation loop. It assumes that the model accepts token IDs with shape `(batch_size, sequence_length)` and returns logits with shape `(batch_size, sequence_length, vocab_size)`.

```python
import torch
import torch.nn.functional as F


def generate_with_temperature(
    model,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 1.0,
):
    """Generate tokens by sampling from temperature-scaled logits."""
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    if context_size <= 0:
        raise ValueError("context_size must be positive")

    model.eval()

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Keep only the most recent tokens the model can process.
            idx_cond = idx[:, -context_size:]

            # Forward pass: (B, T, V).
            logits = model(idx_cond)

            # Keep logits for the final position: (B, V).
            next_token_logits = logits[:, -1, :]

            # Apply temperature before softmax.
            scaled_logits = next_token_logits / temperature
            probabilities = F.softmax(scaled_logits, dim=-1)

            # Sample one next token for each sequence: (B, 1).
            next_token = torch.multinomial(probabilities, num_samples=1)

            # Append the sampled token to the running sequence.
            idx = torch.cat((idx, next_token), dim=1)

    return idx
```

**Shape walkthrough:**

| Tensor | Shape | Meaning |
|---|---|---|
| `idx` | `(B, current_length)` | Tokens generated so far. |
| `idx_cond` | `(B, context_length)` or shorter | Context passed into the model. |
| `logits` | `(B, T, V)` | Scores for every vocabulary token at every sequence position. |
| `next_token_logits` | `(B, V)` | Scores at the final sequence position. |
| `probabilities` | `(B, V)` | Temperature-scaled next-token probabilities. |
| `next_token` | `(B, 1)` | One sampled token per sequence. |
| updated `idx` | `(B, current_length + 1)` | Previous tokens plus the new token. |

This is a focused generation example. A complete GPT implementation may also handle device placement, cache-based decoding, special tokens, stopping conditions, and other decoding controls.

### 5.3 Greedy decoding versus temperature sampling

The central difference is the token-selection operation.

```python
# Greedy decoding: always choose the maximum-scoring token.
greedy_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

# Temperature sampling: sample according to scaled probabilities.
scaled_logits = next_token_logits / temperature
probabilities = F.softmax(scaled_logits, dim=-1)
sampled_token = torch.multinomial(probabilities, num_samples=1)
```

Greedy decoding always selects the most likely next token. Temperature sampling can select a lower-probability token, with the likelihood of that choice controlled by the temperature.

---

## 6. Choosing a Temperature

There is no universally correct temperature for every model, prompt, or task. The suitable value depends on how much variation is useful and how much unpredictability is acceptable.

| Goal | General temperature direction | Reason |
|---|---|---|
| More predictable, conservative text | Lower than 1 | Concentrates probability around the strongest candidates. |
| Use the model's unscaled distribution | 1 | Leaves logits unchanged before softmax. |
| More diverse, exploratory text | Higher than 1 | Gives alternative tokens more probability mass. |

A practical way to choose a value is to generate several samples from the same prompt at a few temperatures and compare their relevance, coherence, repetition, and diversity. Keep the prompt and model fixed during the comparison so that the temperature is the main variable.

Avoid assuming that a higher temperature automatically means a better or more creative answer. It increases variation, but can also make weak or nonsensical continuations more likely. Similarly, a very low temperature can make outputs repetitive or overly predictable.

Temperature is often combined with other decoding controls, including top-k sampling. Temperature reshapes the probability distribution; top-k restricts the set of candidate tokens. These techniques solve related but different problems.

---

## 7. Common Mistakes and Important Clarifications

### Applying temperature after softmax

Incorrect:

```python
probabilities = F.softmax(logits, dim=-1)
scaled_probabilities = probabilities / temperature
```

Correct:

```python
scaled_logits = logits / temperature
probabilities = F.softmax(scaled_logits, dim=-1)
```

Temperature is applied to logits before softmax. Dividing probabilities by temperature does not implement the same operation and generally will not produce a valid probability distribution.

### Confusing sampling with argmax

`torch.argmax` always returns the index of the largest value. `torch.multinomial` samples according to the probability values. Replacing `argmax` with `multinomial` is what changes deterministic selection into probabilistic selection.

### Thinking temperature changes model weights

Temperature scaling does not train the model, update its parameters, or add knowledge. It only changes how the existing logits are converted into probabilities during generation.

### Assuming the highest-probability token changes

For positive temperature, dividing every logit by the same positive number preserves their ordering. The most likely token remains the token with the highest original logit. What changes is how dominant its probability is compared with the alternatives.

### Using zero or negative temperature

The formula requires \(T > 0\). Zero causes division by zero, and negative values reverse logit ordering, which is not the intended temperature-scaling behavior described here. Use greedy decoding explicitly when deterministic maximum-score selection is required.

### Assuming sampling guarantees a different token

Sampling does not guarantee that a lower-probability token will be chosen. The highest-probability token may still be sampled repeatedly, especially when the distribution is sharply concentrated.

### Treating temperature as a quality setting

Temperature controls randomness and diversity, not factual accuracy. A more varied answer is not automatically more correct, and a more predictable answer is not automatically more accurate.

### Confusing temperature scaling with top-k sampling

Temperature changes probabilities across the vocabulary. Top-k sampling removes all but a selected number of highest-scoring candidates before sampling. The methods can be combined, but they are not interchangeable.

---

## 8. Key Takeaways

1. An LLM produces logits for the next token; a decoding strategy determines how the next token is selected.
2. Greedy decoding uses `argmax` and always selects the highest-scoring token.
3. Probabilistic sampling draws a token according to the probability distribution instead of always selecting the maximum.
4. Temperature is applied to logits before softmax:

   $$
   p_i = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}
   $$

5. A temperature below one sharpens the distribution and makes the strongest candidates more dominant.
6. A temperature of one leaves the ordinary softmax distribution unchanged.
7. A temperature above one flattens the distribution and increases the chance of alternative tokens.
8. Very high temperatures can make incoherent candidates more likely; very low temperatures can make generation repetitive or nearly deterministic.
9. `torch.multinomial` can sample token IDs from the probability distribution.
10. Temperature affects decoding behavior, not the model's learned parameters or underlying knowledge.

---

## 9. Glossary

| Term | Meaning |
|---|---|
| **Logit** | An unnormalized score produced by the model for a vocabulary token. |
| **Vocabulary** | The set of token IDs the model can predict. |
| **Softmax** | A function that converts a vector of scores into probabilities that sum to one. |
| **Greedy decoding** | A decoding strategy that always selects the token with the largest score. |
| **Sampling** | Randomly selecting a token according to a probability distribution. |
| **Categorical distribution** | A probability distribution over mutually exclusive outcomes, such as one next-token choice. |
| **Multinomial distribution** | The distribution of category counts across repeated categorical trials. |
| **Temperature** | A positive scalar that controls the sharpness of the softmax distribution. |
| **Entropy** | A measure of uncertainty or spread in a probability distribution. |
| **Autoregressive generation** | Generating one token at a time, appending each token before predicting the next. |
| **Top-k sampling** | A decoding method that restricts sampling to the k highest-scoring candidate tokens. |

---

## References

- **Source:** “Temperature Scaling in Large Language Models (LLMs)” — transcript-based notes.
- **Video:** https://2outube.com/watch?v=oG1FPVnY0pI
- **PyTorch documentation:** https://pytorch.org/docs/stable/generated/torch.multinomial.html
- **PyTorch softmax documentation:** https://pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html
