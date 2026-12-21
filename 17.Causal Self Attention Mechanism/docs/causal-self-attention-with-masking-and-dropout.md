# Causal Self-Attention: Masking, Dropout, and Batching

A practical explanation and PyTorch implementation of causal self-attention for autoregressive language models.

## Table of Contents

- [1. Overview](#1-overview)
- [2. From Self-Attention to Causal Self-Attention](#2-from-self-attention-to-causal-self-attention)
- [3. Why Future-Token Masking Is Necessary](#3-why-future-token-masking-is-necessary)
- [4. Query, Key, and Value Recap](#4-query-key-and-value-recap)
- [5. The Causal Attention Mask](#5-the-causal-attention-mask)
- [6. Lower-Triangular and Upper-Triangular Matrices](#6-lower-triangular-and-upper-triangular-matrices)
- [7. Why Masking Must Happen Before Softmax](#7-why-masking-must-happen-before-softmax)
- [8. Scaled Dot-Product Attention](#8-scaled-dot-product-attention)
- [9. Dropout in Attention](#9-dropout-in-attention)
- [10. Add a Batch Dimension](#10-add-a-batch-dimension)
- [11. Tensor Dimensions and Transposition](#11-tensor-dimensions-and-transposition)
- [12. Registering the Causal Mask as a Buffer](#12-registering-the-causal-mask-as-a-buffer)
- [13. Build a Causal Self-Attention Module](#13-build-a-causal-self-attention-module)
- [14. Run the Module with a Batch of Inputs](#14-run-the-module-with-a-batch-of-inputs)
- [15. Training Mode and Evaluation Mode](#15-training-mode-and-evaluation-mode)
- [16. Common Errors and Important Checks](#16-common-errors-and-important-checks)
- [17. Complete Data Flow](#17-complete-data-flow)
- [18. Limitations and Connection to Multi-Head Attention](#18-limitations-and-connection-to-multi-head-attention)
- [19. Key Takeaways](#19-key-takeaways)
- [20. Glossary](#20-glossary)
- [References](#references)

---

## 1. Overview

**Causal self-attention** is a form of self-attention that prevents a token from using information from future positions in a sequence. Each position can attend to itself and earlier positions, but not later ones.

This restriction is essential for autoregressive language modelling, where a model learns to predict the next token using only the tokens that have already appeared.

A causal self-attention layer performs the following operations:

1. Project input embeddings into Query, Key, and Value representations.
2. Calculate Query–Key similarity scores.
3. Scale the scores by the square root of the key dimension.
4. Replace future-position scores with negative infinity.
5. Apply softmax to obtain attention weights.
6. Apply dropout to the attention weights during training.
7. Multiply the attention weights by the Value matrix to obtain context vectors.

The key difference from ordinary, unmasked self-attention is the causal mask. The mask makes future positions unavailable to each query.

## 2. From Self-Attention to Causal Self-Attention

In ordinary self-attention, every token can use information from every other token in the input sequence. For a sequence of six tokens:

```text
your  journey  starts  with  one  step
```

The query for `journey` can attend to all six positions, including `starts`, `with`, `one`, and `step`.

That unrestricted behaviour is useful in some tasks, such as representations where the entire input is available. However, it is not appropriate for autoregressive next-token prediction. When predicting what comes after `journey`, the model must not use words that occur later in the target sequence.

Causal self-attention changes the permitted connections:

- `your` can attend only to `your`.
- `journey` can attend to `your` and `journey`.
- `starts` can attend to `your`, `journey`, and `starts`.
- `with` can attend to the first four tokens.
- `one` can attend to the first five tokens.
- `step` can attend to all six tokens.

The current token is included. Causal masking does **not** mean that a token can only look backward while excluding itself.

## 3. Why Future-Token Masking Is Necessary

Autoregressive language models generate a sequence one token at a time. During training, the model may receive a complete training sequence, but the prediction at position $t$ must depend only on positions at or before $t$.

For example, consider:

```text
The cat sat on the mat
```

When the model processes the position containing `sat`, it may use `The`, `cat`, and `sat`. It must not use `on`, `the`, or `mat` to construct the representation used for that position's next-token prediction.

Without a causal mask, future tokens could influence the attention output. The model would then receive information that would not be available when generating text one token at a time. This is a form of information leakage and creates a mismatch between training and autoregressive generation.

Causal masking ensures that the representation at position $t$ is computed without access to positions greater than $t$.

## 4. Query, Key, and Value Recap

Let the input embedding matrix be $X$, containing $n$ tokens and an input dimension $d_{in}$.

Trainable projection matrices transform the embeddings into Queries, Keys, and Values:

$$
Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V
$$

Where:

- $Q$ contains query vectors. A query represents the information a token is looking for.
- $K$ contains key vectors. A key represents the information a token makes available for matching.
- $V$ contains value vectors. A value contains the information that can be combined to form the output context representation.
- $W_Q$, $W_K$, and $W_V$ are trainable projection matrices.

The raw attention scores are calculated by multiplying Queries by the transposed Keys:

$$
S = QK^T
$$

Each row represents one query's scores against all key positions.

The scaled scores are:

$$
S_{scaled} = \frac{QK^T}{\sqrt{d_k}}
$$

Here, $d_k$ is the dimensionality of each key vector.

After masking and softmax, the attention weights are multiplied by the Value matrix to produce context vectors.

## 5. The Causal Attention Mask

A causal mask identifies positions that must not be visible to a query. For a sequence of six tokens, the allowed attention pattern is lower triangular:

$$
M_{allowed} =
\begin{bmatrix}
1 & 0 & 0 & 0 & 0 & 0 \\
1 & 1 & 0 & 0 & 0 & 0 \\
1 & 1 & 1 & 0 & 0 & 0 \\
1 & 1 & 1 & 1 & 0 & 0 \\
1 & 1 & 1 & 1 & 1 & 0 \\
1 & 1 & 1 & 1 & 1 & 1
\end{bmatrix}
$$

A value of `1` means the key position is allowed. A value of `0` means that position is blocked.

The same pattern can be read row by row:

| Query position | Allowed key positions | Blocked future positions |
|---|---|---|
| 1 (`your`) | 1 | 2–6 |
| 2 (`journey`) | 1–2 | 3–6 |
| 3 (`starts`) | 1–3 | 4–6 |
| 4 (`with`) | 1–4 | 5–6 |
| 5 (`one`) | 1–5 | 6 |
| 6 (`step`) | 1–6 | None |

The positions above the main diagonal represent future tokens. Those positions are masked.

## 6. Lower-Triangular and Upper-Triangular Matrices

Two triangular matrix operations are useful when building a causal mask.

### Lower-triangular matrix: `torch.tril`

`torch.tril()` keeps the main diagonal and the elements below it. It sets elements above the diagonal to zero.

```python
import torch

context_length = 6
ones = torch.ones(context_length, context_length)

allowed_mask = torch.tril(ones)
print(allowed_mask)
```

Result:

```text
tensor([[1., 0., 0., 0., 0., 0.],
        [1., 1., 0., 0., 0., 0.],
        [1., 1., 1., 0., 0., 0.],
        [1., 1., 1., 1., 0., 0.],
        [1., 1., 1., 1., 1., 0.],
        [1., 1., 1., 1., 1., 1.]])
```

This form is useful when multiplying an already-normalized attention matrix by a zero-one mask, although that is not the preferred masking procedure for a standard attention implementation.

### Upper-triangular matrix: `torch.triu`

`torch.triu()` keeps the main diagonal and the elements above it. For causal masking, use `diagonal=1` so that the main diagonal is excluded and only future positions are marked:

```python
future_mask = torch.triu(
    torch.ones(context_length, context_length),
    diagonal=1
)

print(future_mask)
```

Result:

```text
tensor([[0., 1., 1., 1., 1., 1.],
        [0., 0., 1., 1., 1., 1.],
        [0., 0., 0., 1., 1., 1.],
        [0., 0., 0., 0., 1., 1.],
        [0., 0., 0., 0., 0., 1.],
        [0., 0., 0., 0., 0., 0.]])
```

This upper-triangular boolean pattern identifies exactly the future positions that must be replaced with negative infinity in the attention-score matrix.

**Remember:**

- `torch.tril()` is useful for keeping allowed positions.
- `torch.triu(..., diagonal=1)` is useful for identifying future positions to mask.

## 7. Why Masking Must Happen Before Softmax

A common but flawed approach is:

1. Apply softmax to all attention scores, including future positions.
2. Set future attention weights to zero.
3. Renormalize the remaining weights.

The clearer and standard approach is to mask the **scores before softmax**. This ensures that future positions receive no probability mass during the softmax calculation.

For a score matrix $S$, replace every future-position score with negative infinity:

$$
S_{masked,ij} =
\begin{cases}
S_{ij}, & j \leq i \\
-\infty, & j > i
\end{cases}
$$

Then apply softmax:

$$
A = \operatorname{softmax}(S_{masked},\, \text{dim}=-1)
$$

Because the exponential of negative infinity is zero, masked positions receive zero attention weight:

$$
\exp(-\infty) = 0
$$

Softmax then normalizes the remaining allowed positions so that each row sums to one.

### Technical clarification about post-softmax masking

If future softmax weights are set to zero and the remaining weights are then divided by their exact row sum, the original full-row softmax denominator cancels algebraically. That exact two-step operation can produce the same distribution as masking the scores before softmax. However, simply zeroing weights without renormalizing is incorrect, and masking the scores before softmax is the direct, standard, and less error-prone implementation.

### PyTorch implementation with `masked_fill`

```python
# `attention_scores` has shape (batch_size, num_tokens, num_tokens).
# `future_mask` is True at positions above the main diagonal.

attention_scores = attention_scores.masked_fill(
    future_mask,
    float("-inf")
)

attention_weights = torch.softmax(attention_scores, dim=-1)
```

`masked_fill()` replaces values wherever the boolean mask is `True`. Here, future-token scores become negative infinity before softmax.

## 8. Scaled Dot-Product Attention

The dot products between queries and keys can become large as the key dimension increases. Large score magnitudes can make softmax distributions very sharp, which can lead to small gradients in regions where softmax saturates.

To control the scale, divide the scores by the square root of the key dimension:

$$
S_{scaled} = \frac{QK^T}{\sqrt{d_k}}
$$

The complete causal attention-weight calculation is:

$$
A = \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M,\, \text{dim}=-1\right)
$$

In this expression, $M$ contains zero for allowed positions and negative infinity for future positions. Adding this mask leaves allowed scores unchanged and blocks future scores.

The scaling factor is based on the **key dimension** $d_k$, not the number of tokens and not the batch size.

## 9. Dropout in Attention

Dropout is a regularization technique that randomly sets selected tensor elements to zero during training. It helps reduce over-reliance on particular units or connections and can improve generalization.

In causal self-attention, dropout is commonly applied to the attention-weight matrix after softmax:

```python
self.dropout = torch.nn.Dropout(p=dropout)

attention_weights = self.dropout(attention_weights)
```

### How attention dropout works

Suppose an attention row contains:

$$
[0.2,\ 0.3,\ 0.5]
$$

With dropout probability $p=0.5$, some elements may be set to zero during training. PyTorch uses inverted dropout: the remaining elements are scaled by:

$$
\frac{1}{1-p}
$$

For $p=0.5$, the scale factor is $2$. One possible dropout result is:

$$
[0.4,\ 0,\ 1.0]
$$

The exact pattern is random. A dropout probability of $0.5$ means each element has a 50% probability of being dropped; it does **not** guarantee that exactly half the entries in every row will be zero.

### Important distinction: weights after dropout may not sum to one

The attention weights produced directly by softmax sum to one in each row. After dropout, some weights are zeroed and the remaining weights are rescaled. Therefore, an individual row after dropout is not guaranteed to sum to one.

This is expected behaviour. During evaluation, dropout is disabled and the original softmax attention weights are used.

## 10. Add a Batch Dimension

A model should process more than one sequence in a single forward pass. A batch groups multiple input sequences together.

Without batching, an input matrix has shape:

$$
(T, d_{in})
$$

Where:

- $T$ is the number of tokens in one sequence.
- $d_{in}$ is the input embedding dimension.

With batching, the input tensor has shape:

$$
(B, T, d_{in})
$$

Where $B$ is the batch size.

For example, a batch containing two sequences, each with six tokens and three embedding dimensions, has shape:

$$
(2, 6, 3)
$$

Interpretation:

- Dimension 0: two separate sequences.
- Dimension 1: six token positions per sequence.
- Dimension 2: three values in each token embedding.

The same model parameters are applied to every sequence in the batch. However, attention is calculated independently within each sequence. One sequence must not attend to tokens from another sequence in the batch.

## 11. Tensor Dimensions and Transposition

Assume the batched input has shape:

$$
X \in \mathbb{R}^{B \times T \times d_{in}}
$$

The Query, Key, and Value projections have shape:

$$
Q, K, V \in \mathbb{R}^{B \times T \times d_{out}}
$$

The attention-score calculation is:

$$
S = QK^T
$$

For a batched tensor, we must transpose only the token and feature dimensions of the Key tensor. In PyTorch:

```python
keys.transpose(1, 2)
```

This changes the shape from:

$$
(B, T, d_{out}) \rightarrow (B, d_{out}, T)
$$

Then batched matrix multiplication gives:

$$
(B, T, d_{out})(B, d_{out}, T) = (B, T, T)
$$

The resulting attention-score tensor contains one $T \times T$ score matrix for each batch item.

Using `keys.transpose(1, 2)` is important. A plain `keys.T` reverses all dimensions of a tensor and is not the correct operation for this batched three-dimensional case.

After masking, scaling, and softmax, the attention-weight tensor also has shape:

$$
(B, T, T)
$$

Multiplying it by the Value tensor gives:

$$
(B, T, T)(B, T, d_{out}) = (B, T, d_{out})
$$

The output contains one context vector for each token in each input sequence.

## 12. Registering the Causal Mask as a Buffer

The causal mask is a fixed tensor. It is not a parameter that should be learned through backpropagation.

PyTorch provides `register_buffer()` for tensors that belong to a module but are not trainable parameters.

```python
self.register_buffer("mask", future_mask)
```

A registered buffer:

- Is stored as part of the module.
- Moves with the module when calling `.to(device)`.
- Is included in the module's state by default.
- Is not returned as a trainable parameter by `model.parameters()`.

This is useful for a causal mask because the mask must be on the same device as the model's activations. Registering it as a buffer avoids manually moving it whenever the module is moved between CPU and GPU.

When a batch contains fewer tokens than the configured maximum context length, slice the mask to the actual sequence length:

```python
mask = self.mask[:num_tokens, :num_tokens]
```

This produces a square mask of shape `(num_tokens, num_tokens)`.

## 13. Build a Causal Self-Attention Module

The following module combines trainable Query, Key, and Value projections with causal masking, scaled dot-product attention, dropout, and batched computation.

```python
import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float = 0.0,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()

        if d_in <= 0 or d_out <= 0:
            raise ValueError("d_in and d_out must be positive integers.")
        if context_length <= 0:
            raise ValueError("context_length must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        # Trainable projections: input embeddings -> Q, K, and V.
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Dropout is applied to the softmax attention weights.
        self.dropout = nn.Dropout(p=dropout)

        # True values identify future positions that must be masked.
        future_mask = torch.triu(
            torch.ones(context_length, context_length),
            diagonal=1,
        ).bool()

        # The mask is fixed, so register it as a buffer, not a parameter.
        self.register_buffer("mask", future_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expected input shape: (batch_size, num_tokens, d_in).
        if x.ndim != 3:
            raise ValueError(
                "Input must have shape (batch_size, num_tokens, d_in)."
            )

        batch_size, num_tokens, _ = x.shape

        if num_tokens > self.mask.size(0):
            raise ValueError(
                "Input sequence is longer than the configured context_length."
            )

        # 1. Project the input embeddings into queries, keys, and values.
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # 2. Compute all query-key dot products for each batch item.
        #    Shape: (B, T, d_out) @ (B, d_out, T) -> (B, T, T).
        attention_scores = queries @ keys.transpose(1, 2)

        # 3. Scale by the square root of the key dimension.
        key_dim = keys.shape[-1]
        attention_scores = attention_scores / (key_dim ** 0.5)

        # 4. Select the mask for the actual sequence length.
        future_mask = self.mask[:num_tokens, :num_tokens]

        # 5. Block future positions before applying softmax.
        attention_scores = attention_scores.masked_fill(
            future_mask,
            float("-inf"),
        )

        # 6. Normalize each query row into attention weights.
        attention_weights = torch.softmax(attention_scores, dim=-1)

        # 7. Apply dropout to the attention weights during training.
        attention_weights = self.dropout(attention_weights)

        # 8. Combine the value vectors to create context vectors.
        context_vectors = attention_weights @ values

        return context_vectors
```

### Explanation of the important parts

**`nn.Linear(d_in, d_out)`** creates a trainable linear projection. It applies the same learned transformation to each token in the input tensor while preserving the batch and token dimensions.

**`queries @ keys.transpose(1, 2)`** calculates a score for every query position against every key position, independently for every sequence in the batch.

**`self.mask[:num_tokens, :num_tokens]`** supports sequences shorter than the maximum configured context length.

**`masked_fill(..., float("-inf"))`** removes future positions from the softmax distribution. It is applied to scores before softmax.

**`self.dropout(attention_weights)`** randomly drops attention-weight elements during training. It does not change the causal mask or create connections to future positions.

**`attention_weights @ values`** computes the weighted sum of Value vectors for every query position.

## 14. Run the Module with a Batch of Inputs

The following example creates two sequences. Each sequence contains six tokens, and each token has a three-dimensional embedding.

```python
import torch

# Two sequences, six tokens per sequence, three embedding dimensions.
inputs = torch.tensor(
    [
        [
            [0.10, 0.20, 0.30],
            [0.20, 0.30, 0.40],
            [0.30, 0.40, 0.50],
            [0.40, 0.50, 0.60],
            [0.50, 0.60, 0.70],
            [0.60, 0.70, 0.80],
        ],
        [
            [0.15, 0.25, 0.35],
            [0.25, 0.35, 0.45],
            [0.35, 0.45, 0.55],
            [0.45, 0.55, 0.65],
            [0.55, 0.65, 0.75],
            [0.65, 0.75, 0.85],
        ],
    ],
    dtype=torch.float32,
)

print("Input shape:", inputs.shape)

attention = CausalSelfAttention(
    d_in=3,
    d_out=2,
    context_length=6,
    dropout=0.0,
    qkv_bias=False,
)

context_vectors = attention(inputs)

print("Output shape:", context_vectors.shape)
print(context_vectors)
```

Expected shapes:

| Tensor | Shape | Explanation |
|---|---:|---|
| `inputs` | `(2, 6, 3)` | Two sequences, six tokens, three input features |
| `queries` | `(2, 6, 2)` | Two-dimensional query per token |
| `keys` | `(2, 6, 2)` | Two-dimensional key per token |
| `values` | `(2, 6, 2)` | Two-dimensional value per token |
| `attention_scores` | `(2, 6, 6)` | One score matrix per sequence |
| `attention_weights` | `(2, 6, 6)` | One causal attention matrix per sequence |
| `context_vectors` | `(2, 6, 2)` | One two-dimensional context vector per token |

The output shape is `(2, 6, 2)` because the module returns six context vectors for each of the two input sequences, with each context vector having two dimensions.

## 15. Training Mode and Evaluation Mode

Dropout behaves differently depending on the module's mode.

### Training mode

```python
attention.train()
context_vectors = attention(inputs)
```

In training mode, dropout randomly zeroes selected attention-weight elements and scales the remaining elements by $1/(1-p)$.

### Evaluation mode

```python
attention.eval()
with torch.no_grad():
    context_vectors = attention(inputs)
```

In evaluation mode, dropout is disabled. The causal mask remains active, and softmax attention weights are used without dropout.

`torch.no_grad()` disables gradient tracking for the evaluation computation. It is commonly used to reduce memory consumption when gradients are not needed.

## 16. Common Errors and Important Checks

### 1. Using `torch.tril` when the code expects a future-position mask

`torch.tril()` keeps the lower triangle. If the goal is to identify future positions to replace with negative infinity, use:

```python
future_mask = torch.triu(
    torch.ones(context_length, context_length),
    diagonal=1,
).bool()
```

### 2. Forgetting `diagonal=1`

The default `torch.triu()` includes the main diagonal. That would incorrectly mask each token from attending to itself. `diagonal=1` leaves the diagonal unmasked.

### 3. Applying the mask after softmax without renormalization

If future weights are zeroed after softmax, each row generally no longer sums to one. The recommended method is to mask the scores with negative infinity before softmax.

### 4. Using `keys.T` for a batched tensor

For a three-dimensional tensor, `.T` reverses all dimensions. Use:

```python
keys.transpose(1, 2)
```

This transposes only the final two dimensions and preserves the batch dimension.

### 5. Forgetting the scaling factor

Use the key dimension, not the number of input tokens:

```python
attention_scores = attention_scores / (keys.shape[-1] ** 0.5)
```

### 6. Expecting post-dropout rows to sum to one

Rows sum to one immediately after softmax. After dropout, individual rows are not guaranteed to sum to one. This is normal.

### 7. Creating a mask on the wrong device

Registering the mask with `register_buffer()` allows it to move with the module when calling `.to(device)`.

### 8. Passing a sequence longer than the configured context length

The causal mask is created for `context_length`. The input sequence must not exceed that supported length unless the mask is expanded.

### Useful checks

```python
# Input and output retain batch and token dimensions.
assert context_vectors.shape[:2] == inputs.shape[:2]

# The mask is square and has the configured maximum context length.
assert attention.mask.shape == (6, 6)

# The diagonal is allowed: the first position can attend to itself.
assert attention.mask[0, 0].item() is False

# A future position is blocked.
assert attention.mask[0, 1].item() is True
```

## 17. Complete Data Flow

The complete causal self-attention computation can be represented as:

```mermaid
flowchart TD
    A[Input embeddings X: B × T × d_in] --> B[Linear Query projection]
    A --> C[Linear Key projection]
    A --> D[Linear Value projection]
    B --> E[Queries Q]
    C --> F[Keys K]
    D --> G[Values V]
    E --> H[Q multiplied by K transpose]
    F --> H
    H --> I[Scale by square root of d_k]
    I --> J[Apply future-token mask with negative infinity]
    J --> K[Softmax across key positions]
    K --> L[Attention dropout during training]
    L --> M[Attention weights multiplied by V]
    G --> M
    M --> N[Context vectors: B × T × d_out]
```

The mathematical form is:

$$
\boxed{\operatorname{CausalAttention}(Q,K,V) = \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V}
$$

Here, $M$ is the additive causal mask. Dropout is applied to the attention weights during training, after the softmax operation and before multiplication by $V$.

## 18. Limitations and Connection to Multi-Head Attention

The module implemented here is a **single causal attention head**. It demonstrates the essential causal masking, projections, scaling, softmax, dropout, and batching operations.

It does not yet include:

- Multiple attention heads operating in parallel.
- Concatenation of multiple head outputs.
- The output projection used after combining heads.
- Padding masks for batches containing sequences of different valid lengths.
- A complete Transformer block with residual connections, layer normalization, and feed-forward layers.

Multi-head attention extends this computation by running multiple attention heads in parallel. Each head has its own learned Query, Key, and Value projections. Their outputs are combined and projected to form the layer output.

Causal masking is retained in each head so that no head can use future positions during autoregressive prediction.

## 19. Key Takeaways

- Causal self-attention allows each token to attend to itself and earlier tokens, but not future tokens.
- The causal mask blocks future positions above the main diagonal of the attention matrix.
- `torch.triu(..., diagonal=1)` creates a mask that identifies future positions.
- Future attention scores should be replaced with negative infinity before softmax.
- Softmax converts the unmasked scores into attention weights that sum to one for each query.
- The attention scores are scaled by the square root of the key dimension, $\sqrt{d_k}$.
- Dropout is applied to attention weights during training. After dropout, individual rows are not guaranteed to sum to one.
- Batched input has shape $(B, T, d_{in})$.
- `keys.transpose(1, 2)` transposes the key tensor's token and feature dimensions while preserving the batch dimension.
- `register_buffer()` stores the fixed causal mask as part of the module and moves it with the model.
- The resulting context tensor has shape $(B, T, d_{out})$.

## 20. Glossary

| Term | Meaning |
|---|---|
| Causal self-attention | Self-attention that blocks access to future token positions |
| Causal mask | A mask that identifies future positions that must not be attended to |
| Query | A learned representation used to request relevant information |
| Key | A learned representation used to determine how relevant a position is to a query |
| Value | A learned representation combined according to attention weights |
| Attention score | A raw Query–Key compatibility value |
| Attention weight | A normalized score produced by softmax |
| Scaled dot-product attention | Query–Key dot products divided by $\sqrt{d_k}$ before softmax |
| Context vector | A weighted combination of Value vectors for a query position |
| Dropout | A regularization operation that randomly zeros tensor elements during training |
| Batch | A group of input sequences processed together |
| Context length | The maximum number of token positions supported by the attention mask |
| Lower-triangular matrix | A matrix with zeros above the main diagonal |
| Upper-triangular matrix | A matrix with zeros below the main diagonal; with `diagonal=1`, it marks future positions |
| Buffer | A tensor stored in a module but not optimized as a trainable parameter |
| Data leakage | Unavailable information influencing a prediction or representation |
