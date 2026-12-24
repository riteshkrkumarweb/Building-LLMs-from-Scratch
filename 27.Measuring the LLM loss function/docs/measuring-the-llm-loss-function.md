# Measuring the LLM Loss Function

## Table of Contents

- [1. Why an LLM Needs a Loss Function](#1-why-an-llm-needs-a-loss-function)
- [2. Where Loss Fits in the GPT Training Pipeline](#2-where-loss-fits-in-the-gpt-training-pipeline)
- [3. GPT-2 Configuration Used in the Example](#3-gpt-2-configuration-used-in-the-example)
- [4. Inputs and Targets for Next-Token Prediction](#4-inputs-and-targets-for-next-token-prediction)
  - [4.1 Input–target shifting](#41-inputtarget-shifting)
  - [4.2 Why there are multiple prediction tasks](#42-why-there-are-multiple-prediction-tasks)
- [5. From Input Token IDs to Logits](#5-from-input-token-ids-to-logits)
- [6. Reading the Logits and Probability Tensor](#6-reading-the-logits-and-probability-tensor)
- [7. Selecting the Correct-Token Probabilities](#7-selecting-the-correct-token-probabilities)
- [8. Negative Log-Likelihood and Cross-Entropy](#8-negative-log-likelihood-and-cross-entropy)
  - [8.1 Deriving the loss](#81-deriving-the-loss)
  - [8.2 Why the logarithm is negative](#82-why-the-logarithm-is-negative)
  - [8.3 Why low loss is desirable](#83-why-low-loss-is-desirable)
- [9. Implementing Cross-Entropy Loss in PyTorch](#9-implementing-cross-entropy-loss-in-pytorch)
  - [9.1 Flattening logits and targets](#91-flattening-logits-and-targets)
  - [9.2 The one-line PyTorch implementation](#92-the-one-line-pytorch-implementation)
  - [9.3 Manual implementation for understanding](#93-manual-implementation-for-understanding)
- [10. Why Argmax Is Not Used to Calculate Training Loss](#10-why-argmax-is-not-used-to-calculate-training-loss)
- [11. Perplexity](#11-perplexity)
- [12. End-to-End Loss Calculation Example](#12-end-to-end-loss-calculation-example)
- [13. Common Mistakes](#13-common-mistakes)
- [14. Key Takeaways](#14-key-takeaways)
- [15. Glossary](#15-glossary)
- [References](#references)

---

## 1. Why an LLM Needs a Loss Function

A language model produces a probability distribution over possible next tokens. During training, the model must learn to assign a high probability to the token that actually follows the current input.

A loss function turns prediction quality into a numerical value that can be optimized.

**Meaning:** Loss measures how poorly a model's predictions match the expected targets. A lower loss generally indicates that the model assigns more probability to the correct next tokens.

**Real example:** Given the input tokens `every effort moves`, suppose the correct next token is `you`. The model may assign:

| Candidate next token | Model probability |
|---|---:|
| `you` | 0.10 |
| `forward` | 0.60 |
| `quickly` | 0.20 |
| Other vocabulary tokens | 0.10 combined |

The model has assigned only 0.10 probability to the correct token. Training should adjust the model so that the probability assigned to `you` increases.

**How it works:** The model produces logits, the loss function evaluates the score assigned to the correct target token, and backpropagation calculates gradients that can update the model's trainable parameters.

**Why it matters:** Without a numerical objective, an optimizer has no direct signal telling it how to improve the model's predictions.

For next-token prediction, the standard objective is categorical cross-entropy, commonly expressed as the negative log-likelihood of the correct target token.

---

## 2. Where Loss Fits in the GPT Training Pipeline

The loss calculation is part of the training pipeline, after the model has produced predictions and the expected targets are known.

```mermaid
flowchart TD
    A[Training text] --> B[Tokenize into token IDs]
    B --> C[Create input and shifted target sequences]
    C --> D[GPT model forward pass]
    D --> E[Logits: batch × tokens × vocabulary]
    E --> F[Cross-entropy loss against targets]
    F --> G[Backpropagation]
    G --> H[Optimizer updates parameters]
    H --> D
```

The model's forward pass produces a score for every vocabulary token at every input position. The loss compares those scores with the correct next-token IDs.

A typical training iteration follows this order:

1. Take a batch of tokenized text.
2. Build input token IDs and their one-position-shifted targets.
3. Pass the inputs through the GPT model to obtain logits.
4. Calculate cross-entropy loss between the logits and targets.
5. Run backpropagation with `loss.backward()`.
6. Let the optimizer update the model parameters.

The loss is calculated before the parameter update. The optimizer then uses the gradients to make the next model state better at the training objective.

---

## 3. GPT-2 Configuration Used in the Example

The example follows the GPT-2 Small model dimensions but uses a shorter context length to make local experimentation less demanding.

| Configuration | Value | Meaning |
|---|---:|---|
| Vocabulary size | `50,257` | Number of token IDs the tokenizer can produce |
| Context length in the example | `256` | Maximum input tokens processed in one context window |
| GPT-2's original context length | `1,024` | Context length used by the GPT-2 configuration described in the source |
| Embedding dimension | `768` | Number of features representing each token |
| Attention heads | `12` | Number of attention heads in each Transformer block |
| Transformer blocks | `12` | Number of stacked Transformer blocks |
| Dropout rate | `0.1` | Dropout probability used in the example configuration |
| QKV bias | `False` | Query, key, and value projections are configured without bias terms |

The vocabulary size determines the final dimension of the logits tensor. The context length determines how many token positions can be processed in one pass; it does not determine the vocabulary dimension.

The source uses a context length of `256` for its lightweight demonstration. That is a resource-conscious configuration choice, not a change to the vocabulary size or embedding dimension.

---

## 4. Inputs and Targets for Next-Token Prediction

To calculate loss, two things are needed:

- **Inputs:** The tokens provided to the model.
- **Targets:** The correct next token for each input position.

Consider two sequences:

```text
Input 1:  every effort moves
Input 2:  I really like
```

For next-token prediction, the targets are shifted one position to the left relative to the original text:

```text
Input 1:   every   effort   moves
Target 1:  effort  moves    you

Input 2:   I       really   like
Target 2:  really  like     chocolate
```

Using the token IDs shown in the source example:

```python
inputs = torch.tensor([
    [16833, 3626, 610],
    [   40, 1107, 588],
])

targets = torch.tensor([
    [3626, 610, 345],
    [1107, 588, 11311],
])
```

Both tensors have the shape:

```text
(batch_size, sequence_length) = (2, 3)
```

The numerical IDs are tokenizer-specific. Their numeric size or distance does not express how similar two tokens are.

### 4.1 Input–target shifting

For a token sequence:

```text
[A, B, C, D]
```

The training pair is:

```text
Input:   [A, B, C]
Target:  [B, C, D]
```

The model learns these associations:

| Input available at a position | Correct target |
|---|---|
| `A` | `B` |
| `A, B` | `C` |
| `A, B, C` | `D` |

This is often called teacher-forced next-token training: each position receives the actual preceding tokens from the training sequence, rather than tokens generated by the model itself.

### 4.2 Why there are multiple prediction tasks

A sequence containing three input tokens creates three next-token prediction targets, not just one.

For the first sequence:

| Position | Available context | Target token |
|---:|---|---|
| 1 | `every` | `effort` |
| 2 | `every effort` | `moves` |
| 3 | `every effort moves` | `you` |

The model therefore produces a vocabulary-sized prediction at every position. The loss evaluates all valid positions in the batch.

This is why the target tensor has shape `(batch_size, sequence_length)`, rather than containing only one target token per sequence.

---

## 5. From Input Token IDs to Logits

The input token IDs pass through the GPT architecture:

1. Token embedding lookup.
2. Positional embedding addition.
3. Embedding dropout.
4. The stacked Transformer blocks.
5. Final layer normalization.
6. Output projection to vocabulary-sized scores.

For a batch of inputs, let:

- $B$ = batch size
- $T$ = number of input tokens
- $V$ = vocabulary size

The model returns a logits tensor with shape:

$$
(B, T, V)
$$

For the example:

$$
(2, 3, 50257)
$$

Each position has one score for every token ID in the vocabulary.

A **logit** is a raw, unnormalized score. Logits are not probabilities: they can be negative or positive, and they do not have to sum to one.

---

## 6. Reading the Logits and Probability Tensor

A softmax operation converts logits into a probability distribution over the vocabulary at each position.

For logits $z_1, z_2, \ldots, z_V$, softmax is:

$$
P(y=i) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}
$$

For each batch item and token position, the probabilities across the vocabulary sum to one:

$$
\sum_{i=1}^{V} P(y=i) = 1
$$

The probability tensor has the same shape as the logits tensor:

$$
(B, T, V) = (2, 3, 50257)
$$

The source uses a small vocabulary example to make the idea visible. Each row contains the model's probability distribution for the next token at one input position.

**Important distinction:** Softmax is useful for inspecting or sampling from model probabilities. PyTorch's `cross_entropy` function accepts raw logits directly and performs the numerically stable log-softmax calculation internally.

---

## 7. Selecting the Correct-Token Probabilities

For each position, the target token ID identifies the vocabulary column that contains the probability assigned to the correct answer.

Suppose a simplified vocabulary contains seven token IDs. If the target IDs for three positions are:

```text
[1, 4, 5]
```

then the loss calculation selects:

- The probability in column `1` from the first position's distribution.
- The probability in column `4` from the second position's distribution.
- The probability in column `5` from the third position's distribution.

For the complete example, there are two batches and three positions per batch, so six correct-token probabilities are selected:

$$
P_{11}, P_{12}, P_{13}, P_{21}, P_{22}, P_{23}
$$

Here, the first index identifies the batch item and the second index identifies the token position.

Training should increase the probabilities assigned to these target tokens. It does not need to make every vocabulary probability large; it should make the correct target probability large relative to the alternatives.

---

## 8. Negative Log-Likelihood and Cross-Entropy

Suppose the model assigns probability $p$ to the correct target token. The negative log-likelihood for that prediction is:

$$
\mathcal{L} = -\log(p)
$$

For a batch containing $N$ prediction positions, the mean loss is:

$$
\mathcal{L}_{\text{mean}} = -\frac{1}{N}\sum_{i=1}^{N}\log(p_i)
$$

For the two-batch, three-token example, there are six target probabilities:

$$
\mathcal{L} = -\frac{1}{6}\left(
\log P_{11} + \log P_{12} + \log P_{13} +
\log P_{21} + \log P_{22} + \log P_{23}
\right)
$$

This is the categorical cross-entropy objective for the target token at each position.

### 8.1 Deriving the loss

For one target token, cross-entropy against a one-hot target distribution reduces to the negative logarithm of the probability assigned to the correct class.

If the target class is $y$, and the model predicts probability $p_y$, then:

$$
\mathcal{L} = -\log(p_y)
$$

Across all positions, the mean is:

$$
\mathcal{L}_{\text{CE}} = -\frac{1}{N}\sum_{i=1}^{N}\log(p_{i,y_i})
$$

The probability $p_{i,y_i}$ means the probability assigned to the correct target token for position $i$.

### 8.2 Why the logarithm is negative

For probabilities in the interval $(0, 1]$, their logarithms are zero or negative. Negating the logarithm makes the loss non-negative and gives the desired direction:

| Probability of correct token | Negative log-likelihood |
|---:|---:|
| `1.00` | `0.000` |
| `0.90` | `0.105` |
| `0.50` | `0.693` |
| `0.10` | `2.303` |
| `0.01` | `4.605` |

When the model assigns probability close to one to the correct token, the loss approaches zero. When it assigns a very small probability to the correct token, the loss becomes large.

### 8.3 Why low loss is desirable

The training objective is to minimize the average negative log-probability of the correct next tokens.

A lower loss means that, on average, the model is assigning higher probability to the observed next tokens. It does not mean every prediction is correct, nor does it by itself prove that generated text is useful or factually correct.

The loss is a differentiable training signal. It allows gradients to flow backward through the output layer and the Transformer so that model parameters can be updated.

---

## 9. Implementing Cross-Entropy Loss in PyTorch

The model returns logits and the training batch provides target token IDs. PyTorch can calculate the categorical cross-entropy directly from these two tensors.

### 9.1 Flattening logits and targets

The original logits shape is:

$$
(B, T, V)
$$

The target shape is:

$$
(B, T)
$$

For the example:

```text
logits:  (2, 3, 50257)
targets: (2, 3)
```

`torch.nn.functional.cross_entropy` expects the class dimension in the second position for batched class scores. For language-model logits, flatten the batch and sequence dimensions together:

```text
logits:  (B * T, V) = (6, 50257)
targets: (B * T)    = (6,)
```

This treats every batch-position pair as one next-token classification example.

### 9.2 The one-line PyTorch implementation

```python
import torch
import torch.nn.functional as F

# Example dimensions:
# batch_size = 2
# sequence_length = 3
# vocabulary_size = 50_257

# logits is returned by the GPT model.
# Shape: (batch_size, sequence_length, vocabulary_size)
logits = model(inputs)

# targets contains the next-token ID for every input position.
# Shape: (batch_size, sequence_length)

# Merge batch and sequence dimensions.
logits_flat = logits.flatten(0, 1)
targets_flat = targets.reshape(-1)

# Cross-entropy expects raw logits and integer class targets.
loss = F.cross_entropy(logits_flat, targets_flat)

print("Loss:", loss.item())
```

**What `flatten(0, 1)` does:** It merges dimensions `0` and `1` while preserving the vocabulary dimension. For example, `(2, 3, 50257)` becomes `(6, 50257)`.

**What `reshape(-1)` does:** It turns the target matrix `(2, 3)` into a one-dimensional tensor of six target IDs.

**What `F.cross_entropy` does:** It internally applies a log-softmax operation to the raw logits, selects the log-probability for each target class, negates those values, and averages them by default.

The target tensor must contain integer class IDs, normally with dtype `torch.long`. The IDs must be in the range `0` through `vocabulary_size - 1`.

### 9.3 Manual implementation for understanding

The following code expresses the same calculation in separate steps. It is useful for learning how the target probabilities are selected.

```python
import torch
import torch.nn.functional as F

# logits:  (B, T, V)
# targets: (B, T)

# Convert raw scores into log-probabilities.
log_probs = F.log_softmax(logits, dim=-1)

# Add a final dimension so gather can select one class per position.
target_indices = targets.unsqueeze(-1)

# Select the log-probability assigned to each correct target token.
target_log_probs = log_probs.gather(
    dim=-1,
    index=target_indices,
).squeeze(-1)

# Negative mean log-likelihood across all batch and token positions.
manual_loss = -target_log_probs.mean()

# Compare with PyTorch's built-in implementation.
logits_flat = logits.flatten(0, 1)
targets_flat = targets.reshape(-1)
builtin_loss = F.cross_entropy(logits_flat, targets_flat)

print("Manual loss:", manual_loss.item())
print("Built-in loss:", builtin_loss.item())

assert torch.allclose(manual_loss, builtin_loss, atol=1e-6)
```

The two calculations should agree up to small floating-point differences.

**Why use `log_softmax` instead of `softmax` followed by `log`?** `log_softmax` is implemented in a numerically stable way. It avoids unnecessary numerical problems that can occur when very small softmax probabilities are rounded toward zero before taking their logarithms.

---

## 10. Why Argmax Is Not Used to Calculate Training Loss

`argmax` returns the index of the largest score. It is useful for obtaining a greedy next-token prediction:

```python
# logits shape: (B, T, V)
predicted_token_ids = logits.argmax(dim=-1)

# Result shape: (B, T)
```

However, `argmax` is not used to calculate cross-entropy training loss.

The distinction is important:

| Operation | What it uses | Purpose |
|---|---|---|
| `argmax` | Relative ordering of vocabulary scores | Select one predicted token ID |
| Cross-entropy | Full logits vector and correct target ID | Measure how much probability the model assigns to the correct token |

Two models can predict the same token using `argmax` but have very different confidence levels. For example, a correct token probability of `0.51` and a correct token probability of `0.99` can both produce the same selected token, but their losses are very different.

`argmax` is also non-differentiable at the selection step, so it would discard the graded information needed for ordinary gradient-based training. Cross-entropy uses the full score distribution and provides a useful gradient signal.

Softmax is also unnecessary when using `F.cross_entropy`, because the function computes the required log-softmax internally. Apply softmax separately only when probabilities are needed for inspection, reporting, or sampling.

---

## 11. Perplexity

Perplexity is an interpretable metric derived from the average cross-entropy loss.

Its definition is:

$$
\text{Perplexity} = e^{\mathcal{L}}
$$

where $\mathcal{L}$ is the mean negative log-likelihood measured using the natural logarithm.

For example, if:

$$
\mathcal{L} = 10.79
$$

then:

$$
\text{Perplexity} = e^{10.79} \approx 48{,}725
$$

A lower perplexity generally indicates that the model assigns higher probability to the observed next tokens.

### Interpreting perplexity

Perplexity can be understood as an effective number of choices the model is uncertain among. For a perfectly uniform distribution over $K$ possible tokens, its perplexity is exactly $K$.

For a general, non-uniform distribution, perplexity is an effective uncertainty measure; it does not literally mean that exactly that many tokens have equal probability.

For the GPT-2 vocabulary of `50,257` tokens, a perplexity around `48,725` is close to the uniform-vocabulary baseline and indicates very high uncertainty. This is consistent with a randomly initialized model that has not yet learned the language distribution.

A perplexity near `2` indicates much lower uncertainty under this metric, but whether a score is good depends on the dataset, tokenizer, evaluation setup, and task. Perplexity values should be compared under consistent conditions.

### PyTorch calculation

```python
import torch

# loss is the scalar mean cross-entropy loss.
perplexity = torch.exp(loss)

print("Perplexity:", perplexity.item())
```

The exponential must use the same natural-log convention as the cross-entropy loss. PyTorch's standard cross-entropy uses natural logarithms.

---

## 12. End-to-End Loss Calculation Example

This compact example demonstrates the tensor shapes and loss calculation without requiring a full GPT implementation.

```python
import torch
import torch.nn.functional as F

# Reproducible example scores.
torch.manual_seed(7)

batch_size = 2
sequence_length = 3
vocabulary_size = 7

# One vocabulary score vector for each token position.
logits = torch.randn(
    batch_size,
    sequence_length,
    vocabulary_size,
)

# Correct next-token IDs, already shifted relative to the inputs.
targets = torch.tensor(
    [
        [1, 4, 5],
        [2, 3, 6],
    ],
    dtype=torch.long,
)

# Convert (B, T, V) into (B*T, V).
logits_flat = logits.flatten(0, 1)

# Convert (B, T) into (B*T,).
targets_flat = targets.reshape(-1)

# Calculate mean categorical cross-entropy.
loss = F.cross_entropy(logits_flat, targets_flat)

# Perplexity is the exponential of mean cross-entropy.
perplexity = torch.exp(loss)

# Greedy predictions are useful for inspecting model output,
# but are not used to calculate the loss.
predictions = logits.argmax(dim=-1)

print("Original logits shape:", tuple(logits.shape))
print("Flattened logits shape:", tuple(logits_flat.shape))
print("Original targets shape:", tuple(targets.shape))
print("Flattened targets shape:", tuple(targets_flat.shape))
print("Predictions shape:", tuple(predictions.shape))
print("Cross-entropy loss:", loss.item())
print("Perplexity:", perplexity.item())
```

Expected shapes:

| Tensor | Shape |
|---|---|
| `logits` | `(2, 3, 7)` |
| `logits_flat` | `(6, 7)` |
| `targets` | `(2, 3)` |
| `targets_flat` | `(6,)` |
| `predictions` | `(2, 3)` |

The random logits are only used to demonstrate the mechanics. They are not trained language-model predictions.

---

## 13. Common Mistakes

### Mistake 1: Using only one target per sequence

For an input sequence of length $T$, next-token training usually has one target for every input position. The target tensor therefore has shape `(B, T)`.

### Mistake 2: Forgetting to shift the target sequence

The targets must represent the next token, not a copy of the inputs. For example:

```text
Input:   [A, B, C]
Target:  [B, C, D]
```

### Mistake 3: Passing probabilities instead of logits to `F.cross_entropy`

The expected input is raw, unnormalized logits. Do not apply softmax first:

```python
# Correct
loss = F.cross_entropy(logits_flat, targets_flat)

# Avoid this: cross_entropy applies log-softmax internally.
loss = F.cross_entropy(
    torch.softmax(logits_flat, dim=-1),
    targets_flat,
)
```

The second expression is not the intended cross-entropy calculation from raw model scores.

### Mistake 4: Passing floating-point targets

The target tensor represents class IDs, not probability values. Use integer token IDs, normally `torch.long`.

### Mistake 5: Flattening the vocabulary dimension

Only merge the batch and sequence dimensions. Keep the vocabulary dimension as the class dimension:

```text
(B, T, V) -> (B*T, V)
```

Do not flatten the entire logits tensor into a single vector.

### Mistake 6: Comparing token IDs by numerical distance

Token IDs are labels assigned by a tokenizer. A predicted ID of `100` is not necessarily closer in meaning to target ID `101` than to target ID `9000`. Cross-entropy treats the IDs as categorical class labels.

### Mistake 7: Using argmax predictions as the loss input

`argmax` discards the probability information across the vocabulary. Calculate loss from the raw logits and target IDs.

### Mistake 8: Treating perplexity as an exact count of equally likely tokens

That interpretation is exact for a uniform distribution. For a general model distribution, perplexity is an effective uncertainty measure.

### Mistake 9: Assuming low training loss guarantees good generated text

A low training loss indicates that the model fits the training next-token targets well. Validation loss and other evaluations are needed to assess generalization and broader model quality.

---

## 14. Key Takeaways

1. A language model is trained to assign high probability to the correct next token.
2. Inputs and targets are aligned by shifting the token sequence one position.
3. For logits with shape `(B, T, V)`, the target tensor has shape `(B, T)`.
4. Every token position contributes a next-token prediction task.
5. Categorical cross-entropy is the mean negative log-probability assigned to the correct target tokens.
6. `F.cross_entropy` expects raw logits and integer target IDs; it performs log-softmax internally.
7. Flatten `(B, T, V)` to `(B*T, V)` and `(B, T)` to `(B*T,)` for the standard PyTorch call.
8. `argmax` is useful for greedy prediction, not for computing differentiable training loss.
9. Perplexity is calculated as the exponential of mean cross-entropy and provides an interpretable uncertainty measure.
10. The loss becomes the training signal that backpropagation uses to update the model parameters.

---

## 15. Glossary

| Term | Meaning |
|---|---|
| **Input token IDs** | Integer IDs representing the tokens supplied to the model |
| **Target token IDs** | Correct next-token IDs aligned with each input position |
| **Logits** | Raw, unnormalized scores over the vocabulary |
| **Softmax** | Function that converts scores into a probability distribution |
| **Cross-entropy** | Loss measuring the negative log-probability assigned to correct classes |
| **Negative log-likelihood (NLL)** | Negative logarithm of the probability assigned to the observed target |
| **Batch size (`B`)** | Number of sequences processed together |
| **Sequence length (`T`)** | Number of token positions in each sequence |
| **Vocabulary size (`V`)** | Number of possible token IDs |
| **`argmax`** | Operation returning the index of the largest value |
| **Perplexity** | Exponential of mean next-token negative log-likelihood |
| **Backpropagation** | Computation of gradients of the loss with respect to model parameters |
| **Teacher forcing** | Training with the actual preceding tokens from the data as context |

---

## References

- Source: *Measuring the LLM Loss Function* — https://2outube.com/watch?v=7TKCrt--bWI
- PyTorch API: [`torch.nn.functional.cross_entropy`](https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html)
- PyTorch API: [`torch.nn.functional.log_softmax`](https://pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html)
