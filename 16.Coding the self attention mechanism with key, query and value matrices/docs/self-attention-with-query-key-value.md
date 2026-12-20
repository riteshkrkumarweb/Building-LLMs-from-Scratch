# Self-Attention with Query, Key, and Value

A mathematical and PyTorch guide to trainable self-attention and scaled dot-product attention.

## Table of Contents

- [1. Overview](#1-overview)
- [2. From Token Embeddings to Context Vectors](#2-from-token-embeddings-to-context-vectors)
- [3. Notation and Example Sequence](#3-notation-and-example-sequence)
- [4. Query, Key, and Value Projections](#4-query-key-and-value-projections)
- [5. Understanding Query, Key, and Value](#5-understanding-query-key-and-value)
- [6. Step 1 — Create Queries, Keys, and Values](#6-step-1-create-queries-keys-and-values)
- [7. Step 2 — Calculate Attention Scores](#7-step-2-calculate-attention-scores)
- [8. Step 3 — Scale the Attention Scores](#8-step-3-scale-the-attention-scores)
- [9. Why Divide by the Square Root of the Key Dimension?](#9-why-divide-by-the-square-root-of-the-key-dimension)
- [10. Step 4 — Convert Scores into Attention Weights](#10-step-4-convert-scores-into-attention-weights)
- [11. Step 5 — Calculate Context Vectors](#11-step-5-calculate-context-vectors)
- [12. Complete Mathematical Workflow](#12-complete-mathematical-workflow)
- [13. Understanding Every Tensor Shape](#13-understanding-every-tensor-shape)
- [14. PyTorch Implementation — Trainable Parameters](#14-pytorch-implementation-trainable-parameters)
- [15. PyTorch Implementation — Using `nn.Linear`](#15-pytorch-implementation-using-nn-linear)
- [16. What Happens During Training?](#16-what-happens-during-training)
- [17. Simplified Attention vs. Trainable Self-Attention](#17-simplified-attention-vs-trainable-self-attention)
- [18. Important Limitations](#18-important-limitations)
- [19. Common Mistakes and Sanity Checks](#19-common-mistakes-and-sanity-checks)
- [20. Key Takeaways](#20-key-takeaways)
- [21. Glossary](#21-glossary)
- [References](#references)

---

## 1. Overview

**Self-attention** allows each token in a sequence to gather information from other tokens and build a context-aware representation.

The trainable version introduces three learned projection matrices:

- **Query matrix (`W_query`)** — transforms each token embedding into a query.
- **Key matrix (`W_key`)** — transforms each token embedding into a key.
- **Value matrix (`W_value`)** — transforms each token embedding into a value.

The attention operation then follows five main steps:

1. Project the input embeddings into queries, keys, and values.
2. Compare queries with keys to calculate attention scores.
3. Divide the scores by the square root of the key dimension.
4. Apply softmax to obtain attention weights.
5. Use the attention weights to calculate weighted sums of the value vectors.

The result is a context vector for every token position.

This operation is commonly called **scaled dot-product attention** because it calculates query–key dot products and scales them by the square root of the key dimension before applying softmax.

## 2. From Token Embeddings to Context Vectors

A token embedding is the initial vector representation of a token. It carries information learned about that token, but it does not by itself express how the token should use the other tokens in the current sequence.

Consider the sentence:

> Your journey starts with one step.

The embedding for `journey` is a vector representation of that token. A context-aware representation should also incorporate information from `your`, `starts`, `with`, `one`, and `step`.

Self-attention builds this contextual representation by assigning different weights to the input information and combining the weighted vectors.

| Representation | Meaning |
|---|---|
| Token embedding | Initial vector representation of a token |
| Context vector | A weighted combination of value vectors, based on the token's attention weights |

The context vector is therefore dependent on the surrounding sequence, not only on the original token embedding.

## 3. Notation and Example Sequence

Use the sequence:

```text
Your journey starts with one step
```

For clarity, treat each displayed word as one token in this example. Actual language-model tokenizers may split a word into multiple subword tokens.

Let the input embedding matrix be:

$$
X =
\begin{bmatrix}
\mathbf{x}_1^\top \\
\mathbf{x}_2^\top \\
\mathbf{x}_3^\top \\
\mathbf{x}_4^\top \\
\mathbf{x}_5^\top \\
\mathbf{x}_6^\top
\end{bmatrix}
$$

Each row is one token embedding. For the numerical shape example, each embedding has three dimensions:

$$
X \in \mathbb{R}^{6 \times 3}
$$

The six rows correspond to `your`, `journey`, `starts`, `with`, `one`, and `step`.

### Symbols used

| Symbol | Meaning |
|---|---|
| $X$ | Input embedding matrix |
| $n$ | Number of input tokens |
| $d_{in}$ | Input embedding dimension |
| $d_k$ | Query/key dimension |
| $d_v$ | Value dimension |
| $W_Q$ | Trainable query projection matrix |
| $W_K$ | Trainable key projection matrix |
| $W_V$ | Trainable value projection matrix |
| $Q$ | Query matrix |
| $K$ | Key matrix |
| $V$ | Value matrix |
| $E$ | Raw attention-score matrix |
| $A$ | Normalized attention-weight matrix |
| $Z$ | Context-vector matrix |
| $\mathbf{z}_i$ | Context vector for token position $i$ |

For this example:

$$
n = 6, \qquad d_{in} = 3, \qquad d_k = 2, \qquad d_v = 2
$$

The dimensions are deliberately small so that the matrix operations are easy to inspect. Production models use much larger dimensions.

## 4. Query, Key, and Value Projections

The input embeddings are transformed into three different representations. Each representation is created using its own trainable matrix.

### Query projection

$$
Q = XW_Q
$$

### Key projection

$$
K = XW_K
$$

### Value projection

$$
V = XW_V
$$

For the illustrative dimensions:

$$
X: (6 \times 3)
$$

$$
W_Q, W_K, W_V: (3 \times 2)
$$

Therefore:

$$
Q, K, V: (6 \times 2)
$$

Each row in the query, key, and value matrices still corresponds to the same input-token position. The projection changes the feature representation, not the number or order of tokens.

### Why are the matrices trainable?

The three matrices are model parameters. They are initialized before training and updated through backpropagation so the model can learn useful query, key, and value representations for its objective.

The projections allow the model to learn three different views of the same input token rather than using the original embedding directly for every part of the attention calculation.

## 5. Understanding Query, Key, and Value

A useful way to remember the three roles is to think of a search system:

| Component | Intuition | Role in attention |
|---|---|---|
| Query | What information am I looking for? | Represents the token currently gathering information |
| Key | What information does each token offer for matching? | Compared with the query to calculate relevance scores |
| Value | What information should be passed along? | Combined according to the attention weights |

For example, when `journey` is the token being considered:

- Its query represents what `journey` is looking for in the sequence.
- Each token has a key that is compared with that query.
- Each token also has a value that can contribute to the final context vector.

The analogy is only an intuition. In the model, queries, keys, and values are learned numerical vectors produced by matrix transformations.

**Important distinction:** Queries and keys determine the attention weights. Values are combined using those weights to produce the context vector.

## 6. Step 1 Create Queries, Keys, and Values

For a single input embedding $\mathbf{x}_i$, the projected vectors are:

$$
\mathbf{q}_i = \mathbf{x}_i W_Q
$$

$$
\mathbf{k}_i = \mathbf{x}_i W_K
$$

$$
\mathbf{v}_i = \mathbf{x}_i W_V
$$

For the second token, `journey`, Python's zero-based indexing means the input row is accessed using index `1`:

```python
x_journey = inputs[1]

query_journey = x_journey @ W_query
key_journey = x_journey @ W_key
value_journey = x_journey @ W_value
```

The input row has shape `(3,)`. Each projected vector has shape `(2,)` when `d_in=3` and `d_out=2`.

To project all tokens at once, multiply the full input matrix by each projection matrix:

```python
queries = inputs @ W_query
keys = inputs @ W_key
values = inputs @ W_value
```

The resulting matrices each have shape `(6, 2)`.

## 7. Step 2 Calculate Attention Scores

Attention scores measure how strongly each query matches each key.

For query position $i$ and key position $j$:

$$
e_{ij} = \mathbf{q}_i^\top \mathbf{k}_j
$$

This is a dot product between the query and key vectors.

### Why use a dot product?

For vectors $\mathbf{a}$ and $\mathbf{b}$:

$$
\mathbf{a}^\top \mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos(\theta)
$$

The dot product depends on both vector magnitudes and the angle between them. It provides a compatibility score between a query and a key.

A larger score generally means that the query and key are more strongly aligned under their learned representations. It is not exactly the same as cosine similarity because cosine similarity also divides by the vector magnitudes.

### Score for one query

For the `journey` query, use the second row of `queries` and compare it with every row in `keys`.

Shapes:

$$
Q_2: (1 \times 2), \qquad K^\top: (2 \times 6)
$$

The multiplication produces six scores:

$$
Q_2K^\top: (1 \times 6)
$$

In PyTorch:

```python
query = queries[1]                    # Shape: (2,)
attention_scores = query @ keys.T    # Shape: (6,)
```

### Scores for every query

Instead of calculating one row at a time, matrix multiplication calculates all query–key comparisons together:

$$
E = QK^\top
$$

Shapes:

$$
(6 \times 2)(2 \times 6) = (6 \times 6)
$$

The resulting matrix has one row per query and one column per key:

- Row $i$ contains the scores for query $i$ against every key.
- Column $j$ contains the scores assigned to key $j$ by every query.

In PyTorch:

```python
attention_scores = queries @ keys.T
```

## 8. Step 3 Scale the Attention Scores

Before applying softmax, divide the raw attention scores by the square root of the key dimension.

$$
E_{scaled} = \frac{QK^\top}{\sqrt{d_k}}
$$

For the example, $d_k=2$:

$$
E_{scaled} = \frac{QK^\top}{\sqrt{2}}
$$

The scale factor uses the dimension of the key/query vectors, not the number of tokens and not the original input embedding dimension unless those dimensions happen to be equal.

In PyTorch:

```python
scaled_scores = attention_scores / (keys.shape[-1] ** 0.5)
```

Here, `keys.shape[-1]` returns the size of the last dimension of the key matrix. In this example, that value is `2`.

## 9. Why Divide by the Square Root of the Key Dimension?

There are two connected reasons: controlling the magnitude of the scores before softmax and keeping their variance at a more stable scale as the key dimension grows.

### 9.1 Preventing excessively sharp softmax distributions

Softmax is sensitive to the magnitude of its input values. When the differences between logits become large, softmax tends to assign most of the probability mass to the largest value and very little to the others.

For example, multiplying a score vector by a large constant makes its softmax distribution more concentrated, or **peaky**. In attention, this can make one key receive almost all the weight before the model has learned a balanced representation.

Very sharp attention distributions can lead to small gradients for many positions and make optimization harder. Scaling helps control the scores before softmax is applied.

### 9.2 Controlling the variance as the dimension grows

Consider query and key components that are independent, have mean zero, and have variance one. Their dot product is the sum of $d_k$ products:

$$
\mathbf{q}^\top\mathbf{k} = \sum_{r=1}^{d_k} q_r k_r
$$

Under these assumptions, each product has variance approximately one, and the sum has variance approximately $d_k$:

$$
\operatorname{Var}(\mathbf{q}^\top\mathbf{k}) \approx d_k
$$

Dividing the dot product by $\sqrt{d_k}$ divides its variance by $d_k$:

$$
\operatorname{Var}\left(\frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_k}}\right)
\approx \frac{d_k}{d_k} = 1
$$

This keeps the scale of the attention scores from growing with the key dimension under the stated assumptions.

The scaling operation is therefore not an arbitrary adjustment. It helps keep attention logits in a useful numerical range for softmax and learning.

### Why the square root rather than the full dimension?

Dividing by $d_k$ would reduce the variance by a factor of $d_k^2$, leaving it around $1/d_k$ under the same assumptions. Dividing by $\sqrt{d_k}$ is the factor that brings the variance from approximately $d_k$ back to approximately one.

## 10. Step 4 Convert Scores into Attention Weights

After scaling, apply softmax across the key positions for each query.

$$
A = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}},\;\text{dim}=-1\right)
$$

For each query row, softmax converts the scores into positive weights that sum to one:

$$
\sum_{j=1}^{n} a_{ij} = 1
$$

Each weight indicates the relative contribution of a value vector to the context vector for that query.

### Why use `dim=-1`?

The attention-score matrix has shape `(n, n)`. Its rows correspond to queries and its columns correspond to keys. Applying softmax along `dim=-1` normalizes the last dimension, which is the key dimension across each row.

In PyTorch:

```python
attention_weights = torch.softmax(scaled_scores, dim=-1)
```

Every row of `attention_weights` should sum to approximately `1.0`.

### Attention scores vs. attention weights

| Attention scores | Attention weights |
|---|---|
| Raw query–key compatibility values | Normalized scores |
| May be negative, zero, or positive | Positive after softmax |
| Do not necessarily sum to one | Each query row sums to one |
| Input to scaling and softmax | Used to combine value vectors |

## 11. Step 5 Calculate Context Vectors

The value matrix contributes the information used to build the final context vectors.

For query position $i$, the context vector is:

$$
\mathbf{z}_i = \sum_{j=1}^{n} a_{ij}\mathbf{v}_j
$$

Each value vector is multiplied by its corresponding attention weight, and the weighted vectors are added together.

For the `journey` query:

$$
\mathbf{z}_2 = a_{21}\mathbf{v}_1 + a_{22}\mathbf{v}_2 + \cdots + a_{26}\mathbf{v}_6
$$

A larger attention weight means that the corresponding value vector contributes more to the context vector. A smaller weight means that it contributes less.

### Calculate context vectors for all tokens

The matrix operation is:

$$
Z = AV
$$

For the example:

$$
(6 \times 6)(6 \times 2) = (6 \times 2)
$$

Each row of $Z$ is the context vector for one input token. The second row is the context vector for `journey`.

In PyTorch:

```python
context_vectors = attention_weights @ values
```

## 12. Complete Mathematical Workflow

The complete scaled dot-product self-attention calculation is:

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

$$
E = QK^\top
$$

$$
A = \operatorname{softmax}\left(\frac{E}{\sqrt{d_k}},\;\text{dim}=-1\right)
$$

$$
Z = AV
$$

The complete flow can be summarized as:

```mermaid
flowchart TD
    X[Input embeddings X] --> Q[Query projection: X W_Q]
    X --> K[Key projection: X W_K]
    X --> V[Value projection: X W_V]
    Q --> S[Attention scores: Q K transpose]
    K --> S
    S --> D[Scale by square root of d_k]
    D --> A[Softmax across key positions]
    A --> C[Attention weights]
    C --> O[Weighted sum: A V]
    V --> O
    O --> Z[Context vectors Z]
```

## 13. Understanding Every Tensor Shape

Let:

- $n$ be the number of tokens.
- $d_{in}$ be the input embedding dimension.
- $d_k$ be the query/key dimension.
- $d_v$ be the value dimension.

Then:

| Tensor | Shape | Purpose |
|---|---:|---|
| $X$ | $(n, d_{in})$ | Input token embeddings |
| $W_Q$ | $(d_{in}, d_k)$ | Query projection parameters |
| $W_K$ | $(d_{in}, d_k)$ | Key projection parameters |
| $W_V$ | $(d_{in}, d_v)$ | Value projection parameters |
| $Q$ | $(n, d_k)$ | Query vectors |
| $K$ | $(n, d_k)$ | Key vectors |
| $V$ | $(n, d_v)$ | Value vectors |
| $K^\top$ | $(d_k, n)$ | Transposed key matrix |
| $QK^\top$ | $(n, n)$ | Raw attention scores |
| $A$ | $(n, n)$ | Normalized attention weights |
| $Z=AV$ | $(n, d_v)$ | Context vectors |

For the six-token example with $d_{in}=3$, $d_k=2$, and $d_v=2$:

| Operation | Dimension calculation | Result |
|---|---|---:|
| Query projection | $(6,3) @ (3,2)$ | `(6, 2)` |
| Key projection | $(6,3) @ (3,2)$ | `(6, 2)` |
| Value projection | $(6,3) @ (3,2)$ | `(6, 2)` |
| Score calculation | $(6,2) @ (2,6)$ | `(6, 6)` |
| Context calculation | $(6,6) @ (6,2)$ | `(6, 2)` |

The dimensions in the middle of a matrix multiplication must match. The output keeps the outer dimensions.

## 14. PyTorch Implementation Trainable Parameters

A custom PyTorch module can store the three projection matrices as `nn.Parameter` objects.

`nn.Module` provides the standard structure for defining model components. `nn.Parameter` registers a tensor as a model parameter so it appears in `model.parameters()` and can be updated by an optimizer.

### Implementation

```python
import torch
import torch.nn as nn


class SelfAttentionV1(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()

        # Trainable projection matrices.
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Project input embeddings into queries, keys, and values.
        queries = x @ self.W_query
        keys = x @ self.W_key
        values = x @ self.W_value

        # Calculate raw query-key attention scores.
        attention_scores = queries @ keys.transpose(-2, -1)

        # Scale scores and normalize each query row.
        attention_weights = torch.softmax(
            attention_scores / (keys.shape[-1] ** 0.5),
            dim=-1,
        )

        # Combine value vectors using the attention weights.
        context_vectors = attention_weights @ values

        return context_vectors
```

### Use the module

```python
# Six illustrative token embeddings, each with three dimensions.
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

# Input dimension = 3; output/query/key/value dimension = 2.
self_attention = SelfAttentionV1(d_in=3, d_out=2)

# The module returns one context vector for every token.
context_vectors = self_attention(inputs)

print("Input shape:", inputs.shape)
print("Context-vector shape:", context_vectors.shape)
print(context_vectors)
```

Expected shapes:

```text
Input shape:           torch.Size([6, 3])
Context-vector shape:  torch.Size([6, 2])
```

The exact numerical values depend on the randomly initialized parameters. Each output row corresponds to one input token's context vector.

### Why `super().__init__()` matters

Calling `super().__init__()` initializes the base `nn.Module` functionality. This allows PyTorch to register parameters and submodules correctly and makes the model work with features such as `model.parameters()` and `state_dict()`.

## 15. PyTorch Implementation Using nn Linear

The projection layers can also be created with `nn.Linear`:

```python
self.W_query = nn.Linear(d_in, d_out, bias=False)
self.W_key = nn.Linear(d_in, d_out, bias=False)
self.W_value = nn.Linear(d_in, d_out, bias=False)
```

Setting `bias=False` removes the bias terms, leaving the projection to use learned weights only.

`nn.Linear` is a convenient standard layer. It also provides PyTorch's built-in parameter initialization instead of manually creating raw parameter tensors.

### Implementation

```python
import torch
import torch.nn as nn


class SelfAttentionV2(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()

        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # nn.Linear applies each projection to the last input dimension.
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        attention_scores = queries @ keys.transpose(-2, -1)

        attention_weights = torch.softmax(
            attention_scores / (keys.shape[-1] ** 0.5),
            dim=-1,
        )

        context_vectors = attention_weights @ values

        return context_vectors
```

Usage:

```python
self_attention = SelfAttentionV2(d_in=3, d_out=2)
context_vectors = self_attention(inputs)

print("Input shape:", inputs.shape)
print("Context-vector shape:", context_vectors.shape)
```

The output shape is still `(6, 2)`. The numerical results will generally differ from `SelfAttentionV1` because the two implementations use different parameter initialization methods.

### A note about `nn.Linear` weight orientation

In the manual implementation, each projection matrix is stored with shape `(d_in, d_out)` and used as `x @ W`.

In `nn.Linear`, PyTorch stores its weight tensor with shape `(d_out, d_in)` and internally applies the equivalent linear transformation. This is why the layer can accept the same `d_in` and `d_out` arguments while its internal weight shape appears reversed compared with the manually written matrix.

## 16. What Happens During Training?

The query, key, and value projection parameters are initially initialized and then optimized during model training.

A simplified training sequence is:

1. Input embeddings pass through the query, key, and value projections.
2. The attention operation produces context vectors.
3. The surrounding model uses these representations to produce predictions.
4. A loss function measures the prediction error.
5. Backpropagation computes gradients for the trainable parameters.
6. An optimizer updates the parameters.

The attention module does not need a separate training algorithm. Its parameters receive gradients through the loss of the complete model.

The numerical attention weights from a randomly initialized module should not be interpreted as learned language relationships. They become useful as training adjusts the projection matrices to support the model's objective.

## 17. Simplified Attention vs. Trainable Self-Attention

The simplified method and the trainable method share the same general goal: produce context-aware vectors. The key difference is how they create the representations used in the attention calculation.

| Feature | Simplified self-attention | Trainable self-attention |
|---|---|---|
| Query representation | Original input embedding | Learned query projection |
| Key representation | Original input embedding | Learned key projection |
| Value representation | Original input embedding | Learned value projection |
| Attention score | Dot product of input embeddings | Dot product of query and key vectors |
| Scaling | May be omitted in the simplified demonstration | Divide by $\sqrt{d_k}$ |
| Context calculation | Weighted sum of input embeddings | Weighted sum of value vectors |
| Trainable projection matrices | No | Yes |

Trainable projections let the model learn which information should be used for matching and which information should be passed into the resulting representation.

## 18. Important Limitations

This implementation demonstrates single-head, unmasked self-attention. It does not yet include every component used in a complete Transformer block.

| Component | Included? | Explanation |
|---|---|---|
| Query, key, and value projections | Yes | Three learned linear transformations |
| Scaled dot-product scores | Yes | Query–key products divided by $\sqrt{d_k}$ |
| Softmax attention weights | Yes | Each query row is normalized across keys |
| Weighted value aggregation | Yes | Produces one context vector per token |
| Causal mask | No | Every token can attend to future positions in the sequence |
| Multiple attention heads | No | This is a single attention head |
| Output projection after concatenating heads | No | Multi-head attention is not included |
| Dropout on attention weights | No | Not included in this basic implementation |

### Why a causal mask is needed for autoregressive language models

Without a causal mask, a token can attend to tokens that appear later in the input sequence. That is acceptable for some encoder-style uses, but it would expose future tokens during autoregressive next-token prediction.

A causal attention layer masks future positions before softmax so each token can use only the allowed past and current positions.

### Why multiple heads are useful

Multi-head attention runs several attention operations in parallel, each with its own learned projections. This allows the model to represent different relationships in different subspaces. The single-head implementation here provides the foundation for that extension.

## 19. Common Mistakes and Sanity Checks

### 1. Multiplying matrices in the wrong order

For the score matrix, use:

```python
attention_scores = queries @ keys.T
```

The key matrix must be transposed so the inner dimensions match.

### 2. Scaling by the wrong dimension

Use the final dimension of the key vectors:

```python
scale = keys.shape[-1] ** 0.5
scaled_scores = attention_scores / scale
```

Do not automatically use the number of input tokens or the original input dimension.

### 3. Applying softmax along the wrong dimension

For an attention-score matrix with shape `(n, n)`, use:

```python
attention_weights = torch.softmax(scaled_scores, dim=-1)
```

This normalizes across the keys for each query.

### 4. Using keys instead of values for the context vectors

The correct final operation is:

```python
context_vectors = attention_weights @ values
```

Queries and keys determine the weights. Values provide the vectors that are weighted and combined.

### 5. Forgetting that `nn.Parameter` is registered by `nn.Module`

Create trainable tensors as `nn.Parameter` attributes inside an `nn.Module`. This makes them visible to optimizers through `model.parameters()`.

### 6. Confusing token count with embedding dimension

For an input matrix with shape `(6, 3)`, there are six tokens and each token has three embedding features. The first dimension is the sequence length; the second is the feature dimension.

### Sanity checks

```python
# Every attention-weight row should sum to approximately one.
row_sums = attention_weights.sum(dim=-1)
assert torch.allclose(
    row_sums,
    torch.ones_like(row_sums),
    atol=1e-6,
)

# The number of output rows should equal the number of input tokens.
assert context_vectors.shape[0] == inputs.shape[0]

# The output feature dimension should equal d_v (2 in this example).
assert context_vectors.shape[1] == 2
```

## 20. Key Takeaways

- Self-attention creates a context-aware representation for each token.
- The input embeddings are projected into query, key, and value vectors using three trainable matrices.
- Queries and keys determine the attention scores through dot products.
- The score matrix is calculated as $QK^\top$.
- Dividing by $\sqrt{d_k}$ controls the magnitude and variance of the scores before softmax.
- Softmax converts the scaled scores into positive attention weights that sum to one along each query row.
- The attention weights are multiplied by the value matrix to obtain the context vectors.
- The complete operation is:

$$
Q = XW_Q, \qquad K = XW_K, \qquad V = XW_V
$$

$$
Z = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}},\;\text{dim}=-1\right)V
$$

- `nn.Parameter` and `nn.Linear` are two ways to define the trainable projection parameters in PyTorch.
- The implementation here is single-head and unmasked; causal masking and multiple heads are additional components.

## 21. Glossary

| Term | Meaning |
|---|---|
| Self-attention | A mechanism that lets tokens use information from other positions in the same sequence |
| Query ($Q$) | Learned representation used to find relevant keys |
| Key ($K$) | Learned representation compared against queries |
| Value ($V$) | Learned representation combined to form context vectors |
| Projection matrix | Trainable matrix that transforms an input representation |
| Attention score | Raw dot-product compatibility between a query and a key |
| Scaled dot-product attention | Attention that divides query–key scores by $\sqrt{d_k}$ before softmax |
| Attention weight | Softmax-normalized score for one query-key pair |
| Context vector | Weighted sum of value vectors for a query position |
| `nn.Module` | PyTorch base class for defining model components |
| `nn.Parameter` | Tensor registered as a trainable module parameter |
| `nn.Linear` | PyTorch linear transformation layer |
| Causal mask | A mask that prevents a token from attending to future positions |
| Multi-head attention | Multiple attention heads operating in parallel |

## References

- Original title: *Coding the Self-Attention Mechanism with Key, Query and Value Matrices*
- Source: CampusX — Build Large Language Models from Scratch
- Source URL: https://youtu.be/UjdRN80c6p8
