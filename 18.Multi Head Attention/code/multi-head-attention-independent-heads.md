# Multi-Head Attention: Independent Heads and Output Concatenation

A conceptual and PyTorch guide to building multi-head attention by running multiple independent causal self-attention heads and concatenating their context vectors.

## Table of Contents

- [1. Overview](#1-overview)
- [2. Why Use Multiple Attention Heads?](#2-why-use-multiple-attention-heads)
- [3. Review: A Single Causal Self-Attention Head](#3-review-a-single-causal-self-attention-head)
- [4. From One Head to Multiple Heads](#4-from-one-head-to-multiple-heads)
- [5. Mathematical Formulation](#5-mathematical-formulation)
- [6. Understanding the Dimensions](#6-understanding-the-dimensions)
- [7. Why Concatenate Along the Last Dimension?](#7-why-concatenate-along-the-last-dimension)
- [8. Architecture Flow](#8-architecture-flow)
- [9. PyTorch Implementation: One Causal Attention Head](#9-pytorch-implementation-one-causal-attention-head)
- [10. PyTorch Implementation: Multi-Head Wrapper](#10-pytorch-implementation-multi-head-wrapper)
- [11. Run the Model with a Batch](#11-run-the-model-with-a-batch)
- [12. Verify the Output Dimensions](#12-verify-the-output-dimensions)
- [13. How the Heads Are Independent](#13-how-the-heads-are-independent)
- [14. Why Use `nn.ModuleList`?](#14-why-use-nnmodulelist)
- [15. Sequential Heads and the Efficient Weight-Splitting Approach](#15-sequential-heads-and-the-efficient-weight-splitting-approach)
- [16. What This Implementation Includes and Omits](#16-what-this-implementation-includes-and-omits)
- [17. Common Implementation Mistakes](#17-common-implementation-mistakes)
- [18. Key Takeaways](#18-key-takeaways)
- [19. Glossary](#19-glossary)
- [References](#references)

---

## 1. Overview

**Multi-head attention** runs several attention heads on the same input. Each head has its own trainable query, key, and value projections. The heads independently calculate context vectors, and their outputs are concatenated to form a wider representation.

The implementation in this guide uses a simple wrapper around multiple causal self-attention modules:

1. Pass the same input tensor to every attention head.
2. Each head applies its own query, key, and value projections.
3. Each head calculates scaled dot-product attention with a causal mask.
4. Each head returns a context-vector tensor.
5. Concatenate the head outputs along the final feature dimension.

The important idea is that multi-head attention does not merely repeat an identical calculation with shared parameters. Each head has its own trainable parameters and can learn a different way to represent relationships between tokens.

> **Scope:** This is the independent-head wrapper implementation. It is designed to make the structure of multi-head attention easy to understand. A more efficient implementation can combine the head projections into larger weight matrices and compute the heads together.

## 2. Why Use Multiple Attention Heads?

A single attention head has one set of query, key, and value projections. It produces one context-vector representation for each token.

With multiple heads, the same input is processed through multiple independently parameterized attention mechanisms. Because the projection matrices differ, the heads can learn different patterns of relationships between tokens.

For example, in the sentence:

> Your journey starts with one step.

Different heads may learn to emphasize different relationships in the sequence. One head may give useful weight to relationships involving `journey` and `starts`, while another may learn a different pattern involving `journey` and `step`. These are illustrative possibilities, not fixed roles assigned to particular heads.

The outputs of the heads are combined so that the resulting representation can contain information from all of them.

### Single-head versus multi-head attention

| Property | Single-head attention | Multi-head attention |
|---|---|---|
| Query projections | One set | One set per head |
| Key projections | One set | One set per head |
| Value projections | One set | One set per head |
| Context outputs | One context matrix | One context matrix per head |
| Final operation | Return the context matrix | Concatenate head outputs |

## 3. Review: A Single Causal Self-Attention Head

A multi-head wrapper is built from single causal attention heads. Each head performs the same general operations as a causal self-attention module.

Let the input tensor be:

$$
X \in \mathbb{R}^{B \times T \times D_{in}}
$$

where:

- $B$ is the batch size.
- $T$ is the number of tokens in each sequence.
- $D_{in}$ is the input embedding dimension.

A single head has three trainable projection matrices:

$$
W_Q, W_K, W_V \in \mathbb{R}^{D_{in} \times D_{out}}
$$

The input is projected into query, key, and value tensors:

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

For each batch item, the attention scores are calculated by multiplying queries by the transposed keys:

$$
S = QK^T
$$

The scores are scaled by the square root of the key dimension, future positions are masked, and softmax converts the remaining scores into attention weights:

$$
A = \operatorname{softmax}\left(\frac{S + M}{\sqrt{D_K}},\; \text{dim}=-1\right)
$$

Here, $M$ is a causal mask: entries that correspond to future tokens are set to $-\infty$. In code, this is commonly done with `masked_fill` before softmax.

The head produces its context vectors by combining the values according to the attention weights:

$$
Z = AV
$$

The output shape of one head is:

$$
Z \in \mathbb{R}^{B \times T \times D_{out}}
$$

Each head returns one context vector per token and per sequence in the batch.

## 4. From One Head to Multiple Heads

Suppose we use $H$ independent attention heads. Each head has its own projection matrices:

$$
W_Q^{(h)},\quad W_K^{(h)},\quad W_V^{(h)}
$$

where $h$ identifies the head.

Every head receives the same input $X$, but its trainable matrices are different. Therefore, the query, key, and value representations and the resulting attention weights can differ from head to head.

For every head, we obtain a context matrix:

$$
Z^{(1)}, Z^{(2)}, \ldots, Z^{(H)}
$$

The matrices are concatenated along their final dimension:

$$
Z_{multi} = \operatorname{Concat}\left(Z^{(1)}, Z^{(2)}, \ldots, Z^{(H)}\right)
$$

If each head returns a feature dimension of $D_{out}$, then the concatenated feature dimension is:

$$
D_{multi} = H \times D_{out}
$$

The final shape is therefore:

$$
Z_{multi} \in \mathbb{R}^{B \times T \times (H D_{out})}
$$

## 5. Mathematical Formulation

For head $h$, calculate its projections:

$$
Q^{(h)} = XW_Q^{(h)}
$$

$$
K^{(h)} = XW_K^{(h)}
$$

$$
V^{(h)} = XW_V^{(h)}
$$

Then calculate scaled, causally masked attention weights:

$$
A^{(h)} = \operatorname{softmax}\left(\frac{Q^{(h)}(K^{(h)})^T + M}{\sqrt{D_K}},\; \text{dim}=-1\right)
$$

The context matrix from head $h$ is:

$$
Z^{(h)} = A^{(h)}V^{(h)}
$$

Finally, concatenate all head outputs:

$$
Z_{multi} = \operatorname{Concat}\left(Z^{(1)}, Z^{(2)}, \ldots, Z^{(H)}\right)
$$

For the independent-head wrapper, this concatenation is performed in PyTorch using:

```python
torch.cat(head_outputs, dim=-1)
```

The `dim=-1` argument means that the tensors are joined along their last dimension: the feature dimension.

## 6. Understanding the Dimensions

Use the same small illustrative setup:

- Batch size: $B=2$
- Number of tokens: $T=6$
- Input embedding dimension: $D_{in}=3$
- Output dimension per head: $D_{out}=2$
- Number of attention heads: $H=2$

The input tensor has shape:

$$
X \in \mathbb{R}^{2 \times 6 \times 3}
$$

Each head transforms the input into a context matrix with shape:

$$
Z^{(h)} \in \mathbb{R}^{2 \times 6 \times 2}
$$

There are two such outputs:

$$
Z^{(1)}, Z^{(2)} \in \mathbb{R}^{2 \times 6 \times 2}
$$

Concatenating them along the final dimension gives:

$$
Z_{multi} \in \mathbb{R}^{2 \times 6 \times 4}
$$

because:

$$
H \times D_{out} = 2 \times 2 = 4
$$

### Shape summary

| Tensor | Shape | Explanation |
|---|---:|---|
| `inputs` | `(2, 6, 3)` | 2 sequences, 6 tokens per sequence, 3 features per token |
| Output from head 1 | `(2, 6, 2)` | 2 features per token from the first head |
| Output from head 2 | `(2, 6, 2)` | 2 features per token from the second head |
| Concatenated output | `(2, 6, 4)` | The two 2-feature outputs joined along the feature dimension |

The three dimensions of the final output mean:

1. `2`: there are two sequences in the batch.
2. `6`: each sequence has six token positions.
3. `4`: each token has four combined context features, two from each head.

## 7. Why Concatenate Along the Last Dimension?

Each head output has the same batch and sequence dimensions:

$$
Z^{(1)} \in \mathbb{R}^{B \times T \times D_{out}}
$$

$$
Z^{(2)} \in \mathbb{R}^{B \times T \times D_{out}}
$$

The batch dimension and token dimension should remain unchanged. We want to combine the features produced by the heads for the same token, not add more tokens or more batch items.

Therefore, concatenate along the final dimension:

```python
combined = torch.cat([head_1_output, head_2_output], dim=-1)
```

The output shape becomes:

$$
(B, T, D_{out}) + (B, T, D_{out})
\;\xrightarrow{\text{concatenate on last dimension}}\;
(B, T, 2D_{out})
$$

Here, the plus sign in the shape explanation means that the feature widths are joined; it is not element-wise addition.

### `torch.cat()` versus `torch.stack()`

- `torch.cat()` joins existing tensors along an existing dimension. It is appropriate here because the feature dimension becomes wider.
- `torch.stack()` creates a new dimension. That would keep the head outputs in a separate head axis rather than directly producing the concatenated feature representation used by this wrapper.

## 8. Architecture Flow

```mermaid
flowchart TD
    X[Input tensor X] --> H1[Attention head 1]
    X --> H2[Attention head 2]
    X --> HN[Attention head H]
    H1 --> C[Concatenate along final feature dimension]
    H2 --> C
    HN --> C
    C --> O[Multi-head context output]
```

Each head independently performs:

```mermaid
flowchart TD
    I[Input embeddings] --> Q[Query projection]
    I --> K[Key projection]
    I --> V[Value projection]
    Q --> S[Query-Key scores]
    K --> S
    S --> M[Scale and apply causal mask]
    M --> A[Softmax attention weights]
    A --> D[Attention dropout]
    D --> Z[Weighted sum with values]
    V --> Z
    Z --> O[Context vectors for this head]
```

## 9. PyTorch Implementation: One Causal Attention Head

The following class provides the causal attention operation used by each independent head. It accepts a batch of token embeddings and returns context vectors for every token.

```python
import math
import torch
import torch.nn as nn


class CausalSelfAttentionHead(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float = 0.0,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()

        self.d_out = d_out
        self.context_length = context_length

        # Each layer learns a separate projection for Q, K, and V.
        self.query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.value = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.attention_dropout = nn.Dropout(dropout)

        # True entries identify future positions that must be masked.
        causal_mask = torch.triu(
            torch.ones(context_length, context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, number_of_tokens, d_in)
        batch_size, num_tokens, _ = x.shape

        if num_tokens > self.context_length:
            raise ValueError(
                f"Input has {num_tokens} tokens, but context_length is "
                f"{self.context_length}."
            )

        # Project the input into queries, keys, and values.
        queries = self.query(x)
        keys = self.key(x)
        values = self.value(x)

        # Calculate scaled dot-product attention scores.
        scores = queries @ keys.transpose(1, 2)
        scores = scores / math.sqrt(keys.shape[-1])

        # Block future positions before applying softmax.
        mask = self.causal_mask[:num_tokens, :num_tokens]
        scores = scores.masked_fill(mask, float("-inf"))

        # Each row now assigns weights only to current and earlier tokens.
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)

        # Combine the value vectors using the attention weights.
        context_vectors = attention_weights @ values

        return context_vectors
```

### Important operations

| Code | Purpose |
|---|---|
| `nn.Linear(d_in, d_out)` | Learns a projection from input features to a head's feature space |
| `keys.transpose(1, 2)` | Swaps the token and feature dimensions of the batched key tensor |
| `scores.masked_fill(mask, -inf)` | Prevents a token from attending to future positions |
| `torch.softmax(scores, dim=-1)` | Normalizes scores across the key positions for each query |
| `attention_weights @ values` | Produces the context vectors |
| `register_buffer()` | Stores a fixed mask as part of the module so it follows the module across devices |

The causal mask is applied to the scores before softmax. This prevents future-token scores from contributing to the softmax normalization.

## 10. PyTorch Implementation: Multi-Head Wrapper

The wrapper creates one independent causal attention module for every head. The same input tensor is passed to each module. Their output tensors are then concatenated along the final dimension.

```python
class MultiHeadAttentionWrapper(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()

        if num_heads <= 0:
            raise ValueError("num_heads must be a positive integer.")

        # Create an independent attention module for each head.
        self.heads = nn.ModuleList(
            [
                CausalSelfAttentionHead(
                    d_in=d_in,
                    d_out=d_out,
                    context_length=context_length,
                    dropout=dropout,
                    qkv_bias=qkv_bias,
                )
                for _ in range(num_heads)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run every head on the same input tensor.
        head_outputs = [head(x) for head in self.heads]

        # Join head features while preserving batch and token dimensions.
        return torch.cat(head_outputs, dim=-1)
```

### What happens inside `forward()`?

```python
head_outputs = [head(x) for head in self.heads]
```

This calls each attention head with the same input tensor. Since each head has its own parameters, each head can produce a different context representation.

```python
return torch.cat(head_outputs, dim=-1)
```

This joins the context features from all heads. If there are two heads and each returns two features per token, the combined result has four features per token.

## 11. Run the Model with a Batch

The example uses six tokens, each represented by a three-dimensional embedding. Two sequences are stacked into a batch.

The values below are illustrative input embeddings. They are not claimed to be pretrained embeddings.

```python
import torch

# Six tokens, each with three embedding features.
inputs = torch.tensor(
    [
        [0.10, 0.30, 0.20],  # your
        [0.40, 0.80, 0.60],  # journey
        [0.50, 0.70, 0.40],  # starts
        [0.20, 0.10, 0.30],  # with
        [0.10, 0.05, 0.20],  # one
        [0.30, 0.60, 0.50],  # step
    ],
    dtype=torch.float32,
)

# Build a batch containing two sequences.
# Both sequences are identical here to keep the example simple.
batch = torch.stack([inputs, inputs], dim=0)

print("Batch shape:", batch.shape)

# Model dimensions.
d_in = 3
d_out = 2
context_length = batch.shape[1]
dropout = 0.0
num_heads = 2

# Create the multi-head attention wrapper.
mha = MultiHeadAttentionWrapper(
    d_in=d_in,
    d_out=d_out,
    context_length=context_length,
    dropout=dropout,
    num_heads=num_heads,
    qkv_bias=False,
)

# Calculate the combined context vectors.
context_vectors = mha(batch)

print("Multi-head output shape:", context_vectors.shape)
```

Expected shapes:

```text
Batch shape: torch.Size([2, 6, 3])
Multi-head output shape: torch.Size([2, 6, 4])
```

The two sequences are deliberately identical so the batch construction is easy to inspect. In normal training, each batch item can contain a different sequence.

## 12. Verify the Output Dimensions

Each head returns a tensor with shape `(batch_size, number_of_tokens, d_out)`.

With the example settings:

```python
for index, head in enumerate(mha.heads, start=1):
    head_output = head(batch)
    print(f"Head {index} output shape:", head_output.shape)
```

Expected output:

```text
Head 1 output shape: torch.Size([2, 6, 2])
Head 2 output shape: torch.Size([2, 6, 2])
```

The wrapper concatenates these along the last dimension:

```python
head_outputs = [head(batch) for head in mha.heads]
combined = torch.cat(head_outputs, dim=-1)

print(combined.shape)
```

Expected output:

```text
torch.Size([2, 6, 4])
```

### Programmatic shape checks

```python
assert batch.shape == (2, 6, 3)
assert len(mha.heads) == 2
assert head_outputs[0].shape == (2, 6, 2)
assert head_outputs[1].shape == (2, 6, 2)
assert combined.shape == (2, 6, 4)
assert context_vectors.shape == (2, 6, 4)
```

These assertions check that the batch, token, and feature dimensions match the intended design.

## 13. How the Heads Are Independent

Each head is a separate instance of `CausalSelfAttentionHead`. Every instance owns its own query, key, and value layers.

For two heads, the model contains two sets of projections:

$$
\left(W_Q^{(1)}, W_K^{(1)}, W_V^{(1)}\right)
$$

$$
\left(W_Q^{(2)}, W_K^{(2)}, W_V^{(2)}\right)
$$

The input is shared, but the projection parameters are not shared. During training, gradients update each head's parameters through the loss function.

The heads are not manually assigned roles. Their different representations emerge from their independent trainable parameters and the optimization process.

## 14. Why Use `nn.ModuleList`?

`nn.ModuleList` stores a list of PyTorch modules while ensuring that PyTorch registers them as submodules of the parent model.

In this implementation:

```python
self.heads = nn.ModuleList(
    [CausalSelfAttentionHead(...) for _ in range(num_heads)]
)
```

This matters because the attention heads contain trainable parameters. Registering the modules allows those parameters to be included in operations such as:

- `model.parameters()`
- `model.state_dict()`
- `model.to(device)`
- Optimizer construction

A plain Python list does not register its contained modules in the same way. `nn.ModuleList` is the appropriate container when a model needs a variable number of child modules.

## 15. Sequential Heads and the Efficient Weight-Splitting Approach

The wrapper in this guide calculates the heads using a Python list comprehension:

```python
head_outputs = [head(x) for head in self.heads]
```

Conceptually, this is straightforward:

1. Calculate the output from head 1.
2. Calculate the output from head 2.
3. Continue for the remaining heads.
4. Concatenate all outputs.

This implementation is helpful for understanding that each head has its own parameters and returns its own context matrix. However, explicitly invoking each head in a Python loop adds overhead and does not present all head projections as one combined operation.

A more efficient implementation can combine the query, key, and value projection weights for all heads and compute the head representations together using larger tensor operations. This is commonly described as a weight-splitting or combined-projection implementation.

| Independent-head wrapper | Combined-projection implementation |
|---|---|
| Creates one attention module per head | Stores projections for multiple heads in combined tensors or layers |
| Each module calculates its output separately | Projects and processes head dimensions together |
| Concatenates the resulting context tensors | Reshapes or transposes head dimensions as part of the combined computation |
| Easier to understand conceptually | More efficient for practical model implementations |

The two approaches express the same central idea: multiple attention heads process the same input using distinct learned projections. Their implementation and tensor organization differ.

## 16. What This Implementation Includes and Omits

| Component | Included? | Details |
|---|---|---|
| Input embeddings | Yes | A batched tensor of token embeddings |
| Trainable query projections | Yes | Separate query projection in each head |
| Trainable key projections | Yes | Separate key projection in each head |
| Trainable value projections | Yes | Separate value projection in each head |
| Scaled dot-product attention | Yes | Scores are divided by the square root of the key dimension |
| Causal masking | Yes | Future positions are blocked before softmax |
| Attention dropout | Yes | Applied to the attention weights during training |
| Multiple independent heads | Yes | One causal attention module per head |
| Output concatenation | Yes | Concatenates along the final feature dimension |
| Combined weight-splitting implementation | No | Heads are separate modules in this version |
| Final output projection after concatenation | No | This wrapper returns the concatenated head features directly |
| Full Transformer block | No | Feed-forward layers, residual connections, and normalization are outside this wrapper |

The final output dimension of this wrapper is $H \times D_{out}$. This implementation does not add a separate output projection after concatenation.

## 17. Common Implementation Mistakes

### 1. Concatenating along the wrong dimension

Use:

```python
torch.cat(head_outputs, dim=-1)
```

The last dimension is the feature dimension. Concatenating along the token dimension would change the sequence length instead of combining head features.

### 2. Sharing one attention module across every head

Each head should have its own parameters. Creating one module and calling it repeatedly would reuse the same Q/K/V projections rather than create independent heads.

### 3. Forgetting the batch dimension

The input to the head is three-dimensional:

$$
(B, T, D_{in})
$$

The output of one head is also three-dimensional:

$$
(B, T, D_{out})
$$

### 4. Confusing `d_out` with the final multi-head dimension

`d_out` is the output feature dimension of one head. The wrapper's final dimension is:

$$
D_{final} = H \times D_{out}
$$

### 5. Applying the causal mask after softmax

The causal mask must be applied to attention scores before softmax. Masking after softmax can allow future-token scores to influence the normalization of earlier positions.

### 6. Forgetting that dropout behaves differently in training and evaluation

Use:

```python
mha.train()  # Dropout is active.
mha.eval()   # Dropout is disabled.
```

`torch.no_grad()` disables gradient tracking; it does not switch dropout off. Use `eval()` when evaluating the model.

## 18. Key Takeaways

- Multi-head attention uses multiple attention heads on the same input sequence.
- Each independent head has its own query, key, and value projection parameters.
- Every head performs causal scaled dot-product attention and returns context vectors.
- The wrapper combines head outputs with `torch.cat(..., dim=-1)`.
- Batch size and sequence length remain unchanged after concatenation.
- If each head outputs $D_{out}$ features and there are $H$ heads, the final feature dimension is $H D_{out}$.
- `nn.ModuleList` registers the individual attention heads as submodules of the parent model.
- The independent-head wrapper is easy to understand, while a combined weight-splitting implementation can compute the heads more efficiently.

The central operation is:

$$
Z_{multi} = \operatorname{Concat}\left(Z^{(1)}, Z^{(2)}, \ldots, Z^{(H)}\right)
$$

with final shape:

$$
(B, T, H D_{out})
$$

## 19. Glossary

| Term | Meaning |
|---|---|
| Attention head | One attention operation with its own query, key, and value projections |
| Multi-head attention | An attention mechanism that combines the outputs of multiple heads |
| Query | A projected token representation used to calculate attention scores |
| Key | A projected token representation compared with a query |
| Value | A projected token representation combined using attention weights |
| Context vector | The weighted combination of value vectors for a query position |
| Causal mask | A mask that prevents a token from attending to future positions |
| Concatenation | Joining tensors along an existing dimension |
| `nn.ModuleList` | A PyTorch container that registers a list of child modules |
| Weight splitting | An implementation strategy that organizes projections for multiple heads into combined tensor operations |
| Batch size | Number of sequences processed together |
| Feature dimension | Number of numerical features representing each token at a given model stage |

