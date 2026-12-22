# Layer Normalization in the LLM Architecture

> A practical, from-scratch guide to the purpose, mathematics, tensor dimensions, and PyTorch implementation of Layer Normalization in a GPT-style Transformer.

## Table of Contents

- [1. Where Layer Normalization Fits in GPT](#1-where-layer-normalization-fits-in-gpt)
  - [1.1 GPT architecture at a glance](#11-gpt-architecture-at-a-glance)
  - [1.2 Why Layer Normalization is a separate module](#12-why-layer-normalization-is-a-separate-module)
- [2. The Problem Layer Normalization Addresses](#2-the-problem-layer-normalization-addresses)
  - [2.1 Activation scale and training stability](#21-activation-scale-and-training-stability)
  - [2.2 Vanishing and exploding gradients](#22-vanishing-and-exploding-gradients)
  - [2.3 Changing activation distributions](#23-changing-activation-distributions)
- [3. What Layer Normalization Does](#3-what-layer-normalization-does)
  - [3.1 Mean and variance](#31-mean-and-variance)
  - [3.2 Normalize one feature vector](#32-normalize-one-feature-vector)
  - [3.3 Why epsilon is added](#33-why-epsilon-is-added)
- [4. Layer Normalization on Batches and Transformer Tensors](#4-layer-normalization-on-batches-and-transformer-tensors)
  - [4.1 A simple two-batch example](#41-a-simple-two-batch-example)
  - [4.2 Understanding `dim=-1` and `keepdim=True`](#42-understanding-dim-1-and-keepdimtrue)
  - [4.3 Applying it to GPT token embeddings](#43-applying-it-to-gpt-token-embeddings)
- [5. Learnable Scale and Shift](#5-learnable-scale-and-shift)
  - [5.1 The normalized value](#51-the-normalized-value)
  - [5.2 Scale and shift parameters](#52-scale-and-shift-parameters)
- [6. Layer Normalization vs Batch Normalization](#6-layer-normalization-vs-batch-normalization)
- [7. Implement Layer Normalization in PyTorch](#7-implement-layer-normalization-in-pytorch)
  - [7.1 Normalize the output of a simple layer](#71-normalize-the-output-of-a-simple-layer)
  - [7.2 Build a reusable `LayerNorm` class](#72-build-a-reusable-layernorm-class)
  - [7.3 Use the module with GPT-shaped input](#73-use-the-module-with-gpt-shaped-input)
  - [7.4 Compare with `torch.nn.LayerNorm`](#74-compare-with-torchnnlayernorm)
- [8. Biased and Unbiased Variance](#8-biased-and-unbiased-variance)
- [9. Common Mistakes and Debugging](#9-common-mistakes-and-debugging)
- [10. Key Takeaways](#10-key-takeaways)
- [11. Glossary](#11-glossary)
- [References](#references)

---

## 1. Where Layer Normalization Fits in GPT

A GPT-style language model turns token IDs into vectors, processes those vectors through a stack of Transformer blocks, and projects the final representations into vocabulary-sized logits for next-token prediction.

A simplified data flow is:

```mermaid
flowchart TD
    A[Input text] --> B[Tokenizer]
    B --> C[Token IDs]
    C --> D[Token embeddings]
    D --> E[Add positional embeddings]
    E --> F[Embedding dropout]
    F --> G[Stack of Transformer blocks]
    G --> H[Final Layer Normalization]
    H --> I[Output projection]
    I --> J[Logits over vocabulary]
```

Layer Normalization is used at multiple points in the GPT architecture. In the GPT-style structure discussed here, normalization is applied before the attention sublayer, before the feed-forward sublayer, and again after the stack of Transformer blocks (the final normalization layer).

### 1.1 GPT architecture at a glance

A Transformer block contains several components that work together:

1. Layer Normalization prepares the representation for a sublayer.
2. Masked multi-head self-attention lets each token use information from permitted earlier tokens.
3. A dropout operation regularizes the attention output.
4. A shortcut (residual) connection adds the sublayer input back to its output.
5. A second Layer Normalization prepares the representation for the feed-forward network.
6. The feed-forward network applies learned linear transformations and a non-linear activation.
7. Another dropout operation and shortcut connection complete the block.

The block is repeated multiple times. The transcript's GPT-2 Small configuration uses 12 Transformer blocks and an embedding dimension of 768.

### 1.2 Why Layer Normalization is a separate module

Layer Normalization is not used only inside one Transformer block. It is also used after the full stack of blocks. Defining it as a reusable module avoids duplicating the same normalization logic in different parts of the GPT model.

Its input and output have the same shape. It changes the values of the features, not the number of tokens or the embedding dimension.

---

## 2. The Problem Layer Normalization Addresses

Deep neural networks contain many stacked operations. During training, the model performs a forward pass, calculates a loss, backpropagates gradients, and updates trainable parameters. This can become difficult when intermediate activations or gradients have unsuitable magnitudes.

### 2.1 Activation scale and training stability

A layer produces activations that are passed to the next operation. If activation magnitudes vary greatly, the following computations can become harder to optimize. Normalization controls the scale of a feature vector by centering it and scaling its variance.

**Meaning:** Layer Normalization standardizes the features within an individual input vector before applying learned adjustments.

**Real example:** Imagine a token representation with 768 features. Some feature values may be much larger than others. Layer Normalization standardizes those 768 values for that token so that their mean is approximately zero and their variance is approximately one before the learned scale and shift are applied.

**How it works:** It calculates a mean and variance across the feature dimension, subtracts the mean, and divides by the square root of the variance plus a small constant.

**Why it matters:** This gives the network a more controlled activation scale and can make optimization more stable.

### 2.2 Vanishing and exploding gradients

During backpropagation, gradients are propagated through multiple operations. Repeated multiplication by derivatives and weight matrices can cause gradient magnitudes to shrink or grow substantially.

- **Vanishing gradients:** Gradients become very small. Parameter updates can then become tiny, slowing or stalling learning in earlier parts of the network.
- **Exploding gradients:** Gradients become very large. Parameter updates can become unstable and may cause training to diverge.

Layer Normalization helps control activation magnitudes, which can contribute to more stable optimization. However, it is important to be precise: **Layer Normalization does not guarantee that vanishing or exploding gradients cannot occur.** Gradient behavior also depends on the architecture, initialization, activation functions, optimizer, learning rate, and other design choices.

### 2.3 Changing activation distributions

As parameters change during training, the activations received by later layers can also change. The transcript describes this using the term *internal covariate shift*: changes in the distribution of a layer's inputs during training.

Normalizing each feature vector helps keep its mean and variance on a controlled scale. This is one motivation traditionally given for normalization layers. It should not be interpreted as a guarantee that every aspect of the activation distribution is fixed or that convergence is always faster.

---

## 3. What Layer Normalization Does

Layer Normalization operates on the features of one sample (or, in a Transformer, one token position) at a time. For a feature vector, it computes the mean and variance of the features and standardizes them.

### 3.1 Mean and variance

Suppose one feature vector contains $D$ values:

$$
x_1, x_2, \ldots, x_D
$$

The mean is:

$$
\mu = \frac{1}{D}\sum_{i=1}^{D}x_i
$$

The population variance is:

$$
\sigma^2 = \frac{1}{D}\sum_{i=1}^{D}(x_i-\mu)^2
$$

The standard deviation is the square root of the variance:

$$
\sigma = \sqrt{\sigma^2}
$$

### 3.2 Normalize one feature vector

Each feature is centered and scaled:

$$
\hat{x}_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

After this standardization, the feature vector has approximately zero mean and unit variance. The small epsilon value, $\epsilon$, improves numerical stability.

For example, consider the values:

$$
[1.1,\ 0.8,\ 2.3,\ 4.4]
$$

Their mean is:

$$
\mu = \frac{1.1+0.8+2.3+4.4}{4}=2.15
$$

The variance is calculated by taking each value's squared distance from the mean and averaging those squared distances:

$$
\sigma^2 = \frac{(1.1-2.15)^2+(0.8-2.15)^2+(2.3-2.15)^2+(4.4-2.15)^2}{4}
$$

The normalized values are obtained by subtracting $2.15$ from each value and dividing by the standard deviation (with epsilon included in an implementation).

### 3.3 Why epsilon is added

If all features in a vector have the same value, the variance is zero. Dividing by the standard deviation would then require division by zero.

To avoid this, a small positive constant is added inside the square root:

$$
\hat{x}_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

A commonly used epsilon is $10^{-5}$, though the exact value is a model implementation choice.

---

## 4. Layer Normalization on Batches and Transformer Tensors

### 4.1 A simple two-batch example

The transcript uses a simple neural-network example:

- There are 2 input samples (batch size = 2).
- Each input sample has 5 features.
- A linear layer maps 5 input features to 6 output features.
- ReLU is applied to those 6 outputs.
- Layer Normalization is then applied to the 6 output features of each sample independently.

The input shape is:

$$
(2,5)
$$

After a linear layer with 6 output features, the output shape is:

$$
(2,6)
$$

Each row contains the 6 features produced for one sample. Layer Normalization computes one mean and one variance for each row, then normalizes the 6 values in that row.

### 4.2 Understanding `dim=-1` and `keepdim=True`

For a two-dimensional tensor shaped `(batch_size, features)`, `dim=-1` means the last dimension: the feature columns.

```python
mean = output.mean(dim=-1, keepdim=True)
variance = output.var(dim=-1, keepdim=True, unbiased=False)
```

For an output shaped `(2, 6)`:

| Tensor | Shape | Meaning |
|---|---:|---|
| `output` | `(2, 6)` | 2 samples, 6 features per sample |
| `mean` | `(2, 1)` | One mean for each sample |
| `variance` | `(2, 1)` | One variance for each sample |

`keepdim=True` keeps the reduced dimension as a size-one dimension. This is useful because the mean and variance can then be broadcast across the six features when subtracting and dividing.

Without `keepdim=True`, the mean and variance would have shape `(2,)`. Broadcasting can sometimes still work for particular shapes, but retaining the dimension makes the intended per-row operation explicit and avoids shape-related mistakes in more complex tensors.

The normalization step is:

```python
normalized = (output - mean) / torch.sqrt(variance + eps)
```

### 4.3 Applying it to GPT token embeddings

GPT hidden representations commonly have three dimensions:

$$
(B,T,D)
$$

where:

- $B$ = batch size (number of sequences in the batch)
- $T$ = sequence length (number of token positions per sequence)
- $D$ = embedding or hidden dimension

For the GPT-2 Small configuration discussed in the transcript, $D=768$. If a batch contains 2 sequences, each with 4 tokens, the hidden-state shape is:

$$
(2,4,768)
$$

Layer Normalization uses `dim=-1`, so it normalizes the 768 features separately at every token position. The computed mean and variance have shape `(2, 4, 1)` when `keepdim=True` is used.

<escape>
For one input shaped (2, 4, 768):

- 2 sequences are in the batch.
- Each sequence has 4 token positions.
- Each token has 768 features.
- LayerNorm performs 2 × 4 = 8 independent feature normalizations, each across 768 values.
</escape>

It does **not** combine the features of different tokens or different batch samples when calculating the statistics.

---

## 5. Learnable Scale and Shift

### 5.1 The normalized value

The standardized feature is:

$$
\hat{x}_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

Standardization is followed by a learned affine transformation.

### 5.2 Scale and shift parameters

Layer Normalization has two trainable vectors:

- **Scale** (often called $\gamma$): controls the multiplication applied to each normalized feature.
- **Shift** (often called $\beta$): controls the addition applied to each normalized feature.

The final output is:

$$
y_i = \gamma_i\hat{x}_i+\beta_i
$$

For an embedding dimension of 768, both vectors have 768 trainable values. Each feature has its own scale and shift parameter.

In a typical implementation:

- Scale is initialized to ones.
- Shift is initialized to zeros.
- Both are updated by backpropagation during training.

**Why add them?** Standardization provides a controlled starting scale, while the learned scale and shift let the model adjust the normalized representation when a different feature scale or offset is useful for the task.

The operation changes feature values but preserves the input shape.

---

## 6. Layer Normalization vs Batch Normalization

These two normalization methods are not interchangeable.

| Property | Layer Normalization | Batch Normalization |
|---|---|---|
| Statistics are computed over | Features within each sample/token | Batch-related statistics for each feature |
| Depends on batch size | No | Yes, during training |
| Transformer use | Common | Not the standard normalization used in GPT blocks |
| Behavior for a single sample | Can normalize its features | Batch statistics may be unreliable or require special handling |

For an input shaped `(B, T, D)`, Layer Normalization with `normalized_shape=D` computes statistics over the final `D` dimension for every `(B, T)` position independently.

Batch Normalization generally computes statistics across the batch dimension (and, depending on tensor layout, possibly additional spatial dimensions) for each feature/channel. Its statistics therefore depend on the batch data and training/evaluation mode.

**Practical point:** In language-model training, batch sizes can vary because of memory limits, sequence packing, or distributed training. Layer Normalization's per-token feature statistics do not depend on how many sequences happen to be in the batch.

---

## 7. Implement Layer Normalization in PyTorch

### 7.1 Normalize the output of a simple layer

This example follows the two-sample setup: 5 input features become 6 output features, then Layer Normalization standardizes the 6 features in each row.

```python
import torch
import torch.nn as nn

# Two samples, each containing five input features.
x = torch.randn(2, 5)

# Map five input features to six output features.
linear = nn.Linear(in_features=5, out_features=6)

# Apply a non-linear activation after the linear transformation.
relu = nn.ReLU()

# Forward pass through the simple network.
output = relu(linear(x))

# Compute one mean and variance per row (per sample).
mean = output.mean(dim=-1, keepdim=True)
variance = output.var(dim=-1, keepdim=True, unbiased=False)

# Standardize each row.
eps = 1e-5
normalized = (output - mean) / torch.sqrt(variance + eps)

print("Input shape:      ", x.shape)           # torch.Size([2, 5])
print("Layer output:     ", output.shape)      # torch.Size([2, 6])
print("Mean shape:       ", mean.shape)        # torch.Size([2, 1])
print("Variance shape:   ", variance.shape)    # torch.Size([2, 1])
print("Normalized shape: ", normalized.shape) # torch.Size([2, 6])
print("Row means:        ", normalized.mean(dim=-1))
print("Row variances:    ", normalized.var(dim=-1, unbiased=False))
```

The normalized row means should be close to zero, and the row variances should be close to one. Small floating-point differences are normal.

### 7.2 Build a reusable `LayerNorm` class

The following class implements the same operations as the mathematical definition. It accepts a tensor with any number of leading dimensions, provided its final dimension equals `emb_dim`.

```python
import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()

        self.eps = eps

        # Trainable scale (gamma), initialized to one.
        self.scale = nn.Parameter(torch.ones(emb_dim))

        # Trainable shift (beta), initialized to zero.
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Calculate statistics across the final (feature) dimension.
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)

        # Standardize the features.
        x_hat = (x - mean) / torch.sqrt(variance + self.eps)

        # Apply the learnable affine transformation.
        return self.scale * x_hat + self.shift
```

**How the class works:**

1. `emb_dim` sets the number of features in the final dimension.
2. `self.scale` and `self.shift` are trainable parameters, not fixed constants.
3. `dim=-1` ensures that each feature vector is normalized independently.
4. `keepdim=True` preserves a broadcast-compatible shape for the statistics.
5. `unbiased=False` computes population variance, dividing by $D$ rather than $D-1$.
6. The final affine operation preserves the original tensor shape.

### 7.3 Use the module with GPT-shaped input

For GPT-style hidden states, the input has shape `(batch_size, sequence_length, embedding_dimension)`.

```python
import torch

batch_size = 2
sequence_length = 4
embedding_dim = 768

# Example hidden states entering a LayerNorm module.
x = torch.randn(batch_size, sequence_length, embedding_dim)

layer_norm = LayerNorm(emb_dim=embedding_dim)
y = layer_norm(x)

print("Input shape: ", x.shape)
print("Output shape:", y.shape)

# Statistics are computed independently for every token position.
print("Mean shape:", x.mean(dim=-1, keepdim=True).shape)
print("Variance shape:", x.var(dim=-1, keepdim=True, unbiased=False).shape)
```

Expected shapes:

| Tensor | Shape |
|---|---|
| Input `x` | `(2, 4, 768)` |
| Mean | `(2, 4, 1)` |
| Variance | `(2, 4, 1)` |
| Output `y` | `(2, 4, 768)` |

Layer Normalization does not reduce the number of tokens and does not change the embedding dimension.

### 7.4 Compare with `torch.nn.LayerNorm`

PyTorch already provides a built-in implementation. The custom class above can be compared against it using identical scale and shift parameters.

```python
import torch
import torch.nn as nn

embedding_dim = 768
x = torch.randn(2, 4, embedding_dim)

custom_norm = LayerNorm(emb_dim=embedding_dim, eps=1e-5)
pytorch_norm = nn.LayerNorm(embedding_dim, eps=1e-5)

# Copy the same trainable parameters into PyTorch's built-in layer.
with torch.no_grad():
    pytorch_norm.weight.copy_(custom_norm.scale)
    pytorch_norm.bias.copy_(custom_norm.shift)

custom_output = custom_norm(x)
pytorch_output = pytorch_norm(x)

# Both implementations should produce numerically equivalent outputs.
torch.testing.assert_close(custom_output, pytorch_output)
print("Custom LayerNorm matches torch.nn.LayerNorm.")
```

Use `nn.LayerNorm` in normal projects unless there is a reason to implement the operation manually. A custom implementation is valuable for understanding the mathematics and debugging tensor dimensions.

---

## 8. Biased and Unbiased Variance

There are two common variance estimators.

**Population variance** divides by $D$:

$$
\sigma^2_{\text{population}} = \frac{1}{D}\sum_{i=1}^{D}(x_i-\mu)^2
$$

**Sample variance with Bessel's correction** divides by $D-1$:

$$
s^2_{\text{sample}} = \frac{1}{D-1}\sum_{i=1}^{D}(x_i-\bar{x})^2
$$

In PyTorch:

```python
# Population variance: divides by N.
variance = x.var(dim=-1, keepdim=True, unbiased=False)

# Sample variance: applies Bessel's correction and divides by N - 1.
sample_variance = x.var(dim=-1, keepdim=True, unbiased=True)
```

The Layer Normalization implementation here uses `unbiased=False`, matching the variance convention used by PyTorch's `nn.LayerNorm` and the GPT-2-style implementation discussed in the source material.

This setting is important for matching implementations. Do not change it casually when trying to reproduce a model's normalization behavior.

---

## 9. Common Mistakes and Debugging

| Mistake | Why it is a problem | Correct approach |
|---|---|---|
| Using `dim=0` for `(B, T, D)` | Computes statistics across batch entries rather than each token's features | Use `dim=-1` |
| Leaving out `keepdim=True` | The reduced statistics may not broadcast as intended for more complex shapes | Use `keepdim=True` |
| Normalizing over the sequence dimension | Mixes information from different token positions | Normalize over the final embedding dimension |
| Using `unbiased=True` when matching GPT-2-style LayerNorm | Uses a different variance estimator | Use `unbiased=False` |
| Forgetting epsilon | A zero or extremely small variance can cause unstable division | Add a small `eps` inside the square root |
| Treating scale and shift as constants | The model cannot learn the affine adjustment | Store them as `nn.Parameter` values |
| Assuming normalization changes the tensor shape | Confuses value transformation with dimension transformation | Remember that LayerNorm preserves shape |
| Assuming LayerNorm guarantees no gradient problems | It is only one part of stable training | Also consider initialization, residual paths, optimizer, learning rate, and other factors |

### Shape debugging checklist

For an input tensor shaped `(B, T, D)`:

- `x.mean(dim=-1, keepdim=True)` should have shape `(B, T, 1)`.
- `x.var(dim=-1, keepdim=True, unbiased=False)` should have shape `(B, T, 1)`.
- The scale and shift vectors should each have shape `(D,)`.
- The LayerNorm output should have shape `(B, T, D)`.

---

## 10. Key Takeaways

1. Layer Normalization standardizes the features within each input vector.
2. In GPT, the feature dimension is the final embedding dimension, such as 768 for the GPT-2 Small configuration described in the source.
3. For a tensor shaped `(B, T, D)`, normalization is performed independently for every batch item and token position across `D` features.
4. The mean and variance are computed with `dim=-1` and typically `keepdim=True`.
5. Epsilon is added to the variance before taking the square root to improve numerical stability.
6. Learnable scale and shift parameters let the network adjust normalized features.
7. Layer Normalization does not depend on batch size, unlike Batch Normalization.
8. The implementation uses population variance (`unbiased=False`) to match the GPT-2-style behavior discussed here.
9. Layer Normalization can support stable optimization, but it does not by itself eliminate every vanishing- or exploding-gradient problem.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| Activation | The value produced by a neuron or layer and passed to a later operation. |
| Batch size (`B`) | Number of sequences or samples processed together. |
| Embedding dimension (`D`) | Number of features in a token's hidden representation. |
| Epsilon (`eps`) | Small positive constant added for numerical stability. |
| Feature dimension | The dimension containing the values that represent one sample or token. |
| Gradient | The derivative used by an optimizer to update model parameters. |
| Layer Normalization | Normalization over the feature dimension of each individual input vector. |
| Mean (`μ`) | Average of the feature values in one vector. |
| Scale (`γ`) | Learnable multiplicative parameter in Layer Normalization. |
| Shift (`β`) | Learnable additive parameter in Layer Normalization. |
| Standard deviation (`σ`) | Square root of variance. |
| Variance (`σ²`) | Average squared distance from the mean when using population variance. |

---

## References

- Source transcript: **Layer Normalization in the LLM Architecture**.
- Source URL: https://2outube.com/watch?v=G3W-LT79LSI
- Related implementation documentation: [PyTorch `torch.nn.LayerNorm`](https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)
