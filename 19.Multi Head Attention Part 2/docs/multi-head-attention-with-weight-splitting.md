# Multi-Head Attention with Weight Splitting

An implementation-focused guide to parallel multi-head self-attention, including the mathematics, tensor transformations, and a complete PyTorch implementation.

## Table of Contents

- [1. Overview](#1-overview)
- [2. Why Weight Splitting Is Useful](#2-why-weight-splitting-is-useful)
- [3. Independent Heads vs. Weight Splitting](#3-independent-heads-vs-weight-splitting)
- [4. Notation and Dimensions](#4-notation-and-dimensions)
- [5. Step 1 — Define the Input Tensor](#5-step-1--define-the-input-tensor)
- [6. Step 2 — Choose the Output Dimension and Number of Heads](#6-step-2--choose-the-output-dimension-and-number-of-heads)
- [7. Step 3 — Create the Combined Query, Key, and Value Projections](#7-step-3--create-the-combined-query-key-and-value-projections)
- [8. Step 4 — Project the Input into Q, K, and V](#8-step-4--project-the-input-into-q-k-and-v)
- [9. Step 5 — Split the Projection Dimensions into Heads](#9-step-5--split-the-projection-dimensions-into-heads)
- [10. Step 6 — Reorder the Tensor Dimensions](#10-step-6--reorder-the-tensor-dimensions)
- [11. Step 7 — Calculate Attention Scores for Every Head](#11-step-7--calculate-attention-scores-for-every-head)
- [12. Step 8 — Apply Causal Masking and Scaled Softmax](#12-step-8--apply-causal-masking-and-scaled-softmax)
- [13. Step 9 — Apply Dropout](#13-step-9--apply-dropout)
- [14. Step 10 — Calculate Each Head's Context Vectors](#14-step-10--calculate-each-heads-context-vectors)
- [15. Step 11 — Reorder and Merge the Heads](#15-step-11--reorder-and-merge-the-heads)
- [16. Complete PyTorch Implementation](#16-complete-pytorch-implementation)
- [17. Verify the Output Shapes and Causal Behaviour](#17-verify-the-output-shapes-and-causal-behaviour)
- [18. Understanding `view`, `transpose`, and `contiguous`](#18-understanding-view-transpose-and-contiguous)
- [19. Optional Output Projection](#19-optional-output-projection)
- [20. Common Mistakes and Debugging Checks](#20-common-mistakes-and-debugging-checks)
- [21. Key Takeaways](#21-key-takeaways)
- [22. Glossary](#22-glossary)
- [References](#references)

---

## 1. Overview

**Multi-head attention** runs several attention heads over the same input sequence. Each head has its own learned Query, Key, and Value projections. The heads calculate contextual representations independently, and their outputs are combined to create one representation per token.

A straightforward implementation can create a separate attention module for every head and concatenate the results. A more efficient implementation uses one larger projection for each of Query, Key, and Value, then reshapes and splits each projected tensor into its heads. This is called **multi-head attention with weight splitting**.

The main computation is:

1. Project the input into Query, Key, and Value tensors.
2. Split each projected tensor into multiple heads.
3. Rearrange the dimensions so each head can be processed in parallel.
4. Calculate scaled dot-product attention independently for each head.
5. Combine each head's context vectors into one output tensor.

The implementation below uses causal masking, so a token can attend only to itself and earlier tokens. This is the form required for autoregressive next-token prediction.

## 2. Why Weight Splitting Is Useful

Suppose there are several attention heads. In an independent-head implementation, each head has its own Query, Key, and Value projection layers. The input is passed through each head's projection layers separately, and the output from each head is concatenated afterwards.

With weight splitting, each of the three projections is performed once using a larger weight matrix. The output dimension of that projection already contains the dimensions for all heads. The result is then divided into head-sized pieces using tensor reshaping.

This has two practical benefits:

- The code uses a single batched tensor representation instead of iterating over separate attention modules.
- Matrix operations can process all heads together, allowing optimized tensor libraries and hardware to execute the work efficiently.

**Important nuance:** For the same total projection dimensions, weight splitting does not remove the underlying arithmetic needed for the projections. It combines separate projection operations into larger, vectorized operations. The performance benefit comes from efficient batching and fewer separate operations, not from making the mathematical work disappear.

## 3. Independent Heads vs. Weight Splitting

Both implementations represent the same multi-head attention idea. The difference is how the projections and head computations are organized in code.

| Independent-head implementation | Weight-splitting implementation |
|---|---|
| Creates a separate attention module for each head | Creates one combined multi-head attention module |
| Each head has its own Q, K, and V projection layers | Each combined projection produces the dimensions for every head |
| Runs each head and collects its output | Reshapes and reorders tensors to expose the head dimension |
| Concatenates head outputs | Merges the head dimension into the output feature dimension |
| Often uses a Python loop over heads | Uses batched matrix multiplication across the head dimension |

The combined projection is mathematically equivalent to placing the individual head projection matrices side by side. For Query, for example:

$$
W_Q = [W_Q^{(1)} \; W_Q^{(2)} \; \cdots \; W_Q^{(H)}]
$$

Multiplying the input by this combined matrix produces the concatenated queries for all heads. Splitting the final dimension recovers the query tensor for each head.

## 4. Notation and Dimensions

Use the following symbols throughout the implementation.

| Symbol | Meaning |
|---|---|
| $B$ | Batch size |
| $T$ | Number of tokens in each input sequence |
| $D_{in}$ | Input embedding dimension |
| $D_{out}$ | Total output dimension after combining all heads |
| $H$ | Number of attention heads |
| $D_h$ | Dimension of one attention head |
| $X$ | Input tensor |
| $W_Q$, $W_K$, $W_V$ | Trainable Query, Key, and Value projection weights |
| $Q$, $K$, $V$ | Projected Query, Key, and Value tensors |
| $A$ | Attention-weight tensor |
| $C$ | Context tensor produced by the heads |

The total output dimension is divided among the heads:

$$
D_{out} = H \times D_h
$$

Therefore:

$$
D_h = \frac{D_{out}}{H}
$$

For equal-sized heads, $D_{out}$ must be divisible by $H$.

### Worked dimensions

Use a small example with:

- Batch size: $B=1$
- Number of tokens: $T=3$
- Input dimension: $D_{in}=6$
- Output dimension: $D_{out}=6$
- Number of heads: $H=2$

The dimension of each head is:

$$
D_h = \frac{6}{2} = 3
$$

The input tensor has shape $(1, 3, 6)$. Each of the three tokens is represented by a six-dimensional vector.

## 5. Step 1 — Define the Input Tensor

A batched sequence is represented by a three-dimensional tensor:

$$
X \in \mathbb{R}^{B \times T \times D_{in}}
$$

The dimensions mean:

- Dimension 0: different sequences in the batch.
- Dimension 1: token positions within each sequence.
- Dimension 2: features of each token embedding.

For the worked example:

$$
X \in \mathbb{R}^{1 \times 3 \times 6}
$$

Think of the three tokens as `the`, `cat`, and `sleeps`. Each token has six embedding features. The batch dimension is one because only one sequence is being illustrated.

## 6. Step 2 — Choose the Output Dimension and Number of Heads

The output dimension controls the total number of features in the final context representation for each token. The number of heads determines how many separate attention computations are performed.

For this example:

$$
D_{out}=6, \qquad H=2
$$

So each head receives:

$$
D_h = D_{out}/H = 3
$$

The choice of $D_{out}$ and $H$ determines how the final feature dimension is divided. If $D_{out}=12$ and $H=3$, each head would have four features.

## 7. Step 3 — Create the Combined Query, Key, and Value Projections

Create three trainable projection matrices: one for Query, one for Key, and one for Value.

Using the mathematical convention where input vectors are row vectors, their shapes are:

$$
W_Q, W_K, W_V \in \mathbb{R}^{D_{in} \times D_{out}}
$$

For the worked example, each projection matrix has shape:

$$
6 \times 6
$$

Each matrix maps a token from the input feature space into a combined output space containing all attention heads.

The projections are trainable parameters. Their values are updated during model training through backpropagation and the optimizer.

### PyTorch's `nn.Linear` weight orientation

PyTorch stores an `nn.Linear(in_features, out_features)` weight tensor with shape:

$$
(out\_features,\; in\_features)
$$

Its operation is equivalent to multiplying the input by the transpose of the stored weight matrix. Therefore, the mathematical matrix above is the transpose of the weight tensor stored inside the PyTorch layer.

## 8. Step 4 — Project the Input into Q, K, and V

Apply the three learned linear projections to the input:

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

Each projection changes the last dimension from $D_{in}$ to $D_{out}$ while preserving the batch and token dimensions.

Therefore:

$$
Q,K,V \in \mathbb{R}^{B \times T \times D_{out}}
$$

For the example:

$$
Q,K,V \in \mathbb{R}^{1 \times 3 \times 6}
$$

At this point, the head dimension has not yet been separated. The final dimension of size six contains the features for both heads.

## 9. Step 5 — Split the Projection Dimensions into Heads

The final projection dimension is made of all head dimensions placed next to one another:

$$
D_{out}=H \times D_h
$$

Reshape each of $Q$, $K$, and $V$ from:

$$
(B,T,D_{out})
$$

to:

$$
(B,T,H,D_h)
$$

For the example:

$$
(1,3,6) \rightarrow (1,3,2,3)
$$

Interpret the new shape from left to right:

1. $1$: one sequence in the batch.
2. $3$: three token positions.
3. $2$: two attention heads for each token.
4. $3$: three features in each head vector.

The reshape does not calculate new attention values. It reorganizes the already projected features into explicit head groups.

### PyTorch code

```python
# Each projection currently has shape (B, T, D_out).
# Separate D_out into the number of heads and features per head.
queries = queries.view(batch_size, num_tokens, num_heads, head_dim)
keys = keys.view(batch_size, num_tokens, num_heads, head_dim)
values = values.view(batch_size, num_tokens, num_heads, head_dim)
```

## 10. Step 6 — Reorder the Tensor Dimensions

After reshaping, the tensors have shape:

$$
(B,T,H,D_h)
$$

For attention calculation, it is useful to group the data by head. Move the head dimension before the token dimension:

$$
(B,T,H,D_h) \rightarrow (B,H,T,D_h)
$$

In PyTorch:

```python
queries = queries.transpose(1, 2)
keys = keys.transpose(1, 2)
values = values.transpose(1, 2)
```

For the example:

$$
(1,3,2,3) \rightarrow (1,2,3,3)
$$

Now each head has its own sequence of three query vectors, three key vectors, and three value vectors. The batch and head dimensions remain available for batched matrix multiplication.

## 11. Step 7 — Calculate Attention Scores for Every Head

For each head, compare every query with every key using a dot product.

The attention score calculation is:

$$
S = QK^T
$$

Because the tensors are batched and include a head dimension, transpose the final two dimensions of the Key tensor:

$$
K^T: (B,H,T,D_h) \rightarrow (B,H,D_h,T)
$$

In PyTorch:

```python
keys_transposed = keys.transpose(2, 3)
attention_scores = queries @ keys_transposed
```

The multiplication is:

$$
(B,H,T,D_h) \times (B,H,D_h,T)
$$

The result has shape:

$$
S \in \mathbb{R}^{B \times H \times T \times T}
$$

For the example:

$$
(1,2,3,3) \times (1,2,3,3)
\rightarrow (1,2,3,3)
$$

The score tensor contains one $T \times T$ attention matrix for every head in every sequence in the batch.

### Interpreting one attention matrix

For one head:

- Each row represents one query token.
- Each column represents one key token.
- Entry $(i,j)$ is the score between query position $i$ and key position $j$.

Every head has a separate attention-score matrix because its Query and Key projections are different.

## 12. Step 8 — Apply Causal Masking and Scaled Softmax

Causal attention prevents a token from using information from future token positions. This is necessary for autoregressive language modelling, where the model predicts the next token using only the tokens already available.

### 12.1 Build the causal mask

The upper-triangular positions above the main diagonal represent future tokens. These positions must not contribute to attention.

For three tokens, the Boolean mask is:

$$
M =
\begin{bmatrix}
0 & 1 & 1 \\
0 & 0 & 1 \\
0 & 0 & 0
\end{bmatrix}
$$

A value of one indicates a future position that must be masked.

In PyTorch:

```python
causal_mask = torch.triu(
    torch.ones(context_length, context_length),
    diagonal=1
).bool()
```

### 12.2 Replace future scores with negative infinity

Before applying softmax, replace masked attention scores with negative infinity:

$$
S_{masked}[i,j] =
\begin{cases}
-\infty, & j > i \\
S[i,j], & j \leq i
\end{cases}
$$

In PyTorch:

```python
attention_scores = attention_scores.masked_fill(
    causal_mask[:num_tokens, :num_tokens],
    float("-inf")
)
```

The mask has shape $(T,T)$ and broadcasts across the batch and head dimensions of the score tensor.

### 12.3 Scale the scores

Divide the masked scores by the square root of the head dimension:

$$
S_{scaled} = \frac{S_{masked}}{\sqrt{D_h}}
$$

Scaling is important because the magnitude and variance of dot products can increase as the head dimension grows. Very large score magnitudes can make softmax overly concentrated and produce small gradients. Scaling helps keep the score magnitudes in a more manageable range.

### 12.4 Apply softmax

Normalize the last dimension so each query row assigns weights across the available key positions:

$$
A = \operatorname{softmax}\left(\frac{QK^T}{\sqrt{D_h}}\right)
$$

The causal mask is applied to the scores before softmax. Masked positions have a softmax weight of zero, while the unmasked positions in each row are normalized to sum to one.

In code:

```python
attention_weights = torch.softmax(
    attention_scores / math.sqrt(head_dim),
    dim=-1
)
```

The resulting shape remains:

$$
A \in \mathbb{R}^{B \times H \times T \times T}
$$

`dim=-1` means softmax is applied across the final dimension, which is the key-token dimension.

## 13. Step 9 — Apply Dropout

Dropout is a regularization technique used during training. It randomly sets a proportion of values to zero so the model does not become overly dependent on particular connections.

Attention dropout is commonly applied to the attention weights:

```python
attention_weights = self.dropout(attention_weights)
```

During training, some attention weights are randomly zeroed. PyTorch's dropout uses inverted scaling: surviving values are scaled by $1/(1-p)$, where $p$ is the dropout probability. During evaluation, dropout is disabled.

**Important:** Softmax attention rows sum to one before dropout. After dropout, the remaining values are rescaled, so a row is not guaranteed to sum to one during training. This is expected behaviour.

## 14. Step 10 — Calculate Each Head's Context Vectors

The Value tensor contains the information that each head will combine. Multiply the attention weights by the Value tensor:

$$
C = AV
$$

The dimensions are:

$$
(B,H,T,T) \times (B,H,T,D_h)
\rightarrow (B,H,T,D_h)
$$

Each query position receives a weighted combination of the Value vectors from the positions it is allowed to attend to.

In PyTorch:

```python
context = attention_weights @ values
```

For the example, the context tensor has shape:

$$
(1,2,3,3)
$$

This means:

- One sequence in the batch.
- Two attention heads.
- Three output token positions per head.
- Three features in each head's context vector.

At this point, each head has produced its own context vectors. The heads still occupy a separate dimension.

## 15. Step 11 — Reorder and Merge the Heads

The context tensor currently has shape:

$$
(B,H,T,D_h)
$$

To combine the head features for each token, move the token dimension before the head dimension:

$$
(B,H,T,D_h) \rightarrow (B,T,H,D_h)
$$

In PyTorch:

```python
context = context.transpose(1, 2)
```

For the example:

$$
(1,2,3,3) \rightarrow (1,3,2,3)
$$

Now the two head vectors for each token are next to each other. Merge the head count and head dimension into the final output dimension:

$$
H \times D_h = D_{out}
$$

Therefore:

$$
(B,T,H,D_h) \rightarrow (B,T,D_{out})
$$

For the example:

$$
(1,3,2,3) \rightarrow (1,3,6)
$$

In PyTorch:

```python
context = context.contiguous().view(
    batch_size,
    num_tokens,
    d_out
)
```

The final output has the same batch and token dimensions as the input, but its feature dimension is $D_{out}$.

## 16. Complete PyTorch Implementation

The following module combines the Query, Key, and Value projections, head splitting, causal masking, scaled softmax, dropout, context calculation, and head merging in one class.

```python
import math
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention using combined Q/K/V projections."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()

        if d_in <= 0 or d_out <= 0:
            raise ValueError("d_in and d_out must be positive integers.")
        if num_heads <= 0:
            raise ValueError("num_heads must be a positive integer.")
        if d_out % num_heads != 0:
            raise ValueError("d_out must be divisible by num_heads.")
        if context_length <= 0:
            raise ValueError("context_length must be a positive integer.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.d_in = d_in
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.context_length = context_length

        # Each layer projects the input into all heads at once.
        self.W_query = nn.Linear(d_in, d_out, bias=bias)
        self.W_key = nn.Linear(d_in, d_out, bias=bias)
        self.W_value = nn.Linear(d_in, d_out, bias=bias)

        # Optional learned projection after the head outputs are merged.
        self.out_proj = nn.Linear(d_out, d_out, bias=bias)

        self.dropout = nn.Dropout(dropout)

        # True values identify future-token positions that must be masked.
        causal_mask = torch.triu(
            torch.ones(context_length, context_length),
            diagonal=1,
        ).bool()

        # A buffer is saved with the module and follows it across devices.
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "Expected input shape (batch_size, num_tokens, d_in)."
            )

        batch_size, num_tokens, input_dim = x.shape

        if input_dim != self.d_in:
            raise ValueError(
                f"Expected input dimension {self.d_in}, got {input_dim}."
            )
        if num_tokens > self.context_length:
            raise ValueError(
                f"Received {num_tokens} tokens, but context_length is "
                f"{self.context_length}."
            )

        # 1. Project the input into all queries, keys, and values.
        # Each result has shape (B, T, D_out).
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # 2. Split D_out into (num_heads, head_dim).
        # Shape: (B, T, H, D_h).
        queries = queries.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        )
        keys = keys.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        )
        values = values.view(
            batch_size, num_tokens, self.num_heads, self.head_dim
        )

        # 3. Put the head dimension before the token dimension.
        # Shape: (B, H, T, D_h).
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # 4. Compute independent attention scores for every head.
        # keys.transpose(2, 3) has shape (B, H, D_h, T).
        attention_scores = queries @ keys.transpose(2, 3)

        # 5. Prevent each token from attending to future tokens.
        mask = self.causal_mask[:num_tokens, :num_tokens]
        attention_scores = attention_scores.masked_fill(
            mask,
            float("-inf"),
        )

        # 6. Scale scores and normalize over the key-token dimension.
        attention_weights = torch.softmax(
            attention_scores / math.sqrt(self.head_dim),
            dim=-1,
        )

        # 7. Apply dropout to attention weights during training.
        attention_weights = self.dropout(attention_weights)

        # 8. Combine the value vectors using the attention weights.
        # Shape: (B, H, T, D_h).
        context = attention_weights @ values

        # 9. Put tokens before heads, then merge H and D_h into D_out.
        # Shape: (B, T, H, D_h) -> (B, T, D_out).
        context = context.transpose(1, 2).contiguous().view(
            batch_size,
            num_tokens,
            self.d_out,
        )

        # 10. Mix information across the concatenated head features.
        context = self.out_proj(context)

        return context
```

### Example usage

```python
if __name__ == "__main__":
    torch.manual_seed(42)

    # Two sequences, three tokens per sequence, six features per token.
    batch = torch.randn(2, 3, 6)

    model = MultiHeadAttention(
        d_in=6,
        d_out=6,
        context_length=6,
        num_heads=2,
        dropout=0.1,
        bias=False,
    )

    # Evaluation mode disables dropout.
    model.eval()

    with torch.no_grad():
        context_vectors = model(batch)

    print("Input shape:", batch.shape)
    print("Output shape:", context_vectors.shape)
```

Expected shapes:

```text
Input shape:  torch.Size([2, 3, 6])
Output shape: torch.Size([2, 3, 6])
```

## 17. Verify the Output Shapes and Causal Behaviour

### Shape verification

For the example with $B=2$, $T=3$, $D_{in}=6$, $D_{out}=6$, and $H=2$:

| Stage | Shape | Explanation |
|---|---|---|
| Input | `(2, 3, 6)` | Batch, tokens, input features |
| Projected Q/K/V | `(2, 3, 6)` | All head features are still combined |
| After splitting | `(2, 3, 2, 3)` | Batch, tokens, heads, head features |
| After transposing | `(2, 2, 3, 3)` | Batch, heads, tokens, head features |
| Key transpose | `(2, 2, 3, 3)` | Batch, heads, head features, tokens |
| Attention scores | `(2, 2, 3, 3)` | One token-to-token matrix per head |
| Attention weights | `(2, 2, 3, 3)` | Normalized causal attention per head |
| Context per head | `(2, 2, 3, 3)` | Context features remain separated by head |
| Reordered context | `(2, 3, 2, 3)` | Batch, tokens, heads, head features |
| Merged context | `(2, 3, 6)` | Batch, tokens, combined output features |

### Causal behaviour check

Changing a future token must not change the context vectors of earlier positions. This property can be checked with dropout disabled and the module in evaluation mode.

```python
model.eval()

original = batch.clone()
modified = batch.clone()

# Change the third token. Positions 0 and 1 must not be affected.
modified[:, 2, :] += 100.0

with torch.no_grad():
    original_output = model(original)
    modified_output = model(modified)

assert torch.allclose(
    original_output[:, :2, :],
    modified_output[:, :2, :],
    atol=1e-6,
), "A future token changed an earlier output. Check the causal mask."

print("Causal masking check passed.")
```

The check works because positions zero and one are not allowed to attend to position two. The output for position two may change, which is expected.

### Gradient-flow check

The projection weights are trainable parameters. A backward pass should calculate gradients for them.

```python
model.train()
model.zero_grad(set_to_none=True)

output = model(batch)
loss = output.square().mean()
loss.backward()

assert model.W_query.weight.grad is not None
assert model.W_key.weight.grad is not None
assert model.W_value.weight.grad is not None

print("Gradient-flow check passed.")
```

## 18. Understanding `view`, `transpose`, and `contiguous`

These operations are central to the implementation because multi-head attention changes how tensor dimensions are organized.

### `view()`

`view()` changes the shape of a tensor without changing the order of its elements. The requested shape must be compatible with the tensor's current memory layout.

Example:

```python
x = torch.randn(2, 3, 6)
x = x.view(2, 3, 2, 3)
```

The data is now interpreted as two heads of three features for each token.

### `transpose()`

`transpose(dim1, dim2)` swaps two dimensions. It changes the tensor's dimension order without performing the attention calculation itself.

Example:

```python
x = x.transpose(1, 2)
```

This changes a tensor from `(B, T, H, D_h)` to `(B, H, T, D_h)`.

### `contiguous()`

A transpose often produces a tensor whose elements are not stored in the contiguous memory order expected by a later `view()` call. `contiguous()` creates a memory-contiguous representation when needed.

Example:

```python
context = context.transpose(1, 2).contiguous()
context = context.view(batch_size, num_tokens, d_out)
```

The sequence matters: first arrange the dimensions, then make the memory layout contiguous, then merge the head dimensions.

## 19. Optional Output Projection

After the head outputs have been concatenated, a linear output projection can be applied:

$$
Y = CW_O
$$

Here, $C$ is the concatenated context representation and $W_O$ is a learned output projection. In PyTorch, this is commonly implemented as:

```python
self.out_proj = nn.Linear(d_out, d_out, bias=bias)
```

The projection allows the model to learn how to combine information across the concatenated head features. It is distinct from the Query, Key, and Value projections: Q/K/V produce the individual head representations, while the output projection operates after the heads have been merged.

## 20. Common Mistakes and Debugging Checks

### 1. Choosing an incompatible number of heads

The output dimension must divide evenly into the number of heads.

$$
D_h = D_{out}/H
$$

For example, $D_{out}=10$ and $H=3$ is invalid for equal-sized heads because the result is not an integer.

### 2. Splitting the wrong dimension

Split the final feature dimension of the projected Q/K/V tensors. Do not split the batch dimension or token dimension.

### 3. Forgetting to transpose the head dimension

After splitting, the shape is `(B, T, H, D_h)`. Reorder it to `(B, H, T, D_h)` before computing batched attention scores.

### 4. Transposing the wrong Key dimensions

For the attention calculation, transpose the final two Key dimensions:

```python
keys.transpose(2, 3)
```

This changes `(B, H, T, D_h)` to `(B, H, D_h, T)`.

### 5. Applying softmax over the wrong dimension

Use `dim=-1` so the attention weights for each query are normalized over key positions.

### 6. Applying the causal mask after softmax

Mask the attention scores before softmax. Replacing future weights with zero after softmax is not sufficient if those future scores already participated in the softmax denominator.

### 7. Forgetting the scaling factor

Scaled dot-product attention divides scores by the square root of the head dimension, not the total output dimension:

$$
\text{scale factor} = \sqrt{D_h}
$$

### 8. Merging the wrong dimensions

After context calculation, reorder to `(B, T, H, D_h)` and merge only the last two dimensions into `D_out`.

### 9. Calling `view()` immediately after `transpose()`

Use `.contiguous()` before `.view()` when the transposed tensor is not contiguous in memory.

### 10. Assuming dropout weights still sum to one

Softmax weights sum to one before dropout. During training, dropout zeros and rescales elements, so the post-dropout row sums are not guaranteed to equal one.

### 11. Forgetting evaluation mode

Call `model.eval()` for inference or deterministic checks. This disables dropout. Call `model.train()` during training so dropout is active.

### 12. Confusing mathematical weights with PyTorch storage

In matrix equations, weights are often written in the orientation used for right multiplication. `nn.Linear` stores its parameter in the transposed orientation. The operation is equivalent, but the displayed parameter shape may look reversed.

## 21. Key Takeaways

- Multi-head attention runs multiple attention heads over the same sequence.
- Each head learns its own Query, Key, and Value projections.
- Weight splitting combines the head projection dimensions into one larger Q, K, and V projection, then reshapes the result into heads.
- The head dimension is $D_h = D_{out}/H$.
- Reordering from `(B, T, H, D_h)` to `(B, H, T, D_h)` makes per-head batched attention computation possible.
- Attention scores have shape `(B, H, T, T)`.
- Causal masking must be applied before softmax to prevent access to future tokens.
- Scaled attention divides by $\sqrt{D_h}$.
- Attention weights combine the Value vectors to create context vectors for each head.
- The head and head-feature dimensions are merged to recover the final `(B, T, D_out)` representation.
- `contiguous()` is useful before `view()` after a transpose.
- An optional output projection can learn how to mix information across the concatenated head features.

The complete calculation can be summarized as:

$$
Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V
$$

$$
A = \operatorname{softmax}\left(\frac{QK^T + M}{\sqrt{D_h}}\right)
$$

Here, $M$ represents the causal mask with zero at permitted positions and negative infinity at masked positions. The tensors are reshaped and reordered so these operations are applied independently to every head.

$$
C = AV
$$

The per-head context vectors are then reordered and merged into the final output:

$$
Y \in \mathbb{R}^{B \times T \times D_{out}}
$$

## 22. Glossary

| Term | Meaning |
|---|---|
| Attention head | One independently parameterized Query-Key-Value attention computation |
| Weight splitting | Producing all head features with combined projections, then reshaping them into heads |
| Query | A learned representation used to compare a token position with keys |
| Key | A learned representation compared with queries to calculate attention scores |
| Value | A learned representation combined using attention weights |
| Head dimension | Number of features assigned to each attention head |
| Attention scores | Raw query-key compatibility values |
| Attention weights | Normalized scores used to combine value vectors |
| Causal mask | A mask that prevents a token from attending to future positions |
| Batched matrix multiplication | Matrix multiplication applied across batch and head dimensions |
| Context vector | A token representation formed from weighted Value vectors |
| Output projection | A learned linear transformation applied after the heads are merged |
| Contiguous tensor | A tensor stored in a memory layout compatible with operations such as `view()` |
