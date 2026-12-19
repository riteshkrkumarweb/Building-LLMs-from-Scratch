# Simplified Self-Attention: From Embeddings to Context Vectors

A mathematical and PyTorch introduction to self-attention without trainable weights.

## Table of Contents

- [1. Overview](#1-overview)
- [2. Why Token Embeddings Need Context](#2-why-token-embeddings-need-context)
- [3. Notation and Example Sequence](#3-notation-and-example-sequence)
- [4. The Three-Step Attention Workflow](#4-the-three-step-attention-workflow)
- [5. Step 1: Select a Query](#5-step-1-select-a-query)
- [6. Step 2: Calculate Attention Scores](#6-step-2-calculate-attention-scores)
- [7. Convert Scores into Attention Weights](#7-convert-scores-into-attention-weights)
- [8. Why Softmax Is Preferred](#8-why-softmax-is-preferred)
- [9. Step 3: Calculate a Context Vector](#9-step-3-calculate-a-context-vector)
- [10. PyTorch: Context Vector for One Query](#10-pytorch-context-vector-for-one-query)
- [11. Calculate Attention for Every Token](#11-calculate-attention-for-every-token)
- [12. Understand the Matrix Dimensions](#12-understand-the-matrix-dimensions)
- [13. Why Matrix Multiplication Is Useful](#13-why-matrix-multiplication-is-useful)
- [14. Why Trainable Weights Are Needed](#14-why-trainable-weights-are-needed)
- [15. What This Simplified Method Does Not Include](#15-what-this-simplified-method-does-not-include)
- [16. Common Mistakes and Checks](#16-common-mistakes-and-checks)
- [17. Key Takeaways](#17-key-takeaways)
- [18. Glossary](#18-glossary)
- [References](#references)

---

## 1. Overview

Self-attention builds a **context-aware representation** for each token in a sequence. Rather than relying only on a token's original embedding, it combines information from the other tokens according to their attention weights.

This simplified version demonstrates the central calculation without any trainable projection matrices:

1. Compare a query embedding with every input embedding using a dot product.
2. Apply softmax to convert the scores into attention weights.
3. Multiply each input embedding by its weight and add the weighted vectors to obtain a context vector.

When this is repeated for every token, the result is a context vector for every position in the sequence.

> **Scope:** This is an educational form of self-attention. It is useful for understanding the data flow and matrix operations, but it is not the complete trainable attention layer used in modern language models.

## 2. Why Token Embeddings Need Context

A token embedding represents information about a token in a vector space. Embeddings are useful because they map tokens to numerical vectors that can be processed by a neural network.

However, an embedding by itself does not explicitly contain the relationships between that token and all the other tokens in the current sequence.

Consider:

> Your journey starts with one step.

The embedding for `journey` represents that token, but the model also needs to represent how `journey` relates to `your`, `starts`, `with`, `one`, and `step` in this particular sequence.

Self-attention creates an enriched representation by combining the original embedding with weighted information from the other embeddings.

### Embedding versus context vector

| Representation | What it contains |
|---|---|
| Token embedding | The initial vector representation of one token |
| Context vector | A weighted combination of input embeddings, based on the token's attention weights |

A context vector is therefore sequence-aware: its value depends on the other embeddings that participate in the attention calculation.

## 3. Notation and Example Sequence

Use the sequence:

```text
Your journey starts with one step
```

For this example, treat each displayed word as one token to keep the notation simple. In a real language model, a tokenizer may split a word into multiple subword tokens.

Let the six input embeddings be:

$$
X = \begin{bmatrix}
\mathbf{x}_1^T \\
\mathbf{x}_2^T \\
\mathbf{x}_3^T \\
\mathbf{x}_4^T \\
\mathbf{x}_5^T \\
\mathbf{x}_6^T
\end{bmatrix}
$$

The notation is:

| Symbol | Meaning |
|---|---|
| $\mathbf{x}_i$ | Embedding vector at token position $i$ |
| $\mathbf{x}_i$ as query | The token embedding currently being used to calculate attention |
| $e_{ij}$ | Attention score between query $\mathbf{x}_i$ and input embedding $\mathbf{x}_j$ |
| $a_{ij}$ | Normalized attention weight for input position $j$, given query position $i$ |
| $\mathbf{z}_i$ | Context vector produced for query position $i$ |
| $n$ | Number of tokens in the sequence |
| $d$ | Embedding dimension |

For a small numerical demonstration, use three dimensions per embedding. This is only to make the tensor operations easy to inspect. Real language-model embeddings generally have many more dimensions.

The input matrix therefore has shape:

$$
X \in \mathbb{R}^{6 \times 3}
$$

Each row represents one token; each column represents one embedding dimension.

## 4. The Three-Step Attention Workflow

For a selected query token, the calculation follows this sequence:

```mermaid
flowchart TD
    A[Input token embeddings X] --> B[Choose a query vector]
    B --> C[Dot product with every input vector]
    C --> D[Attention scores]
    D --> E[Softmax normalization]
    E --> F[Attention weights]
    F --> G[Weighted sum of input embeddings]
    G --> H[Context vector for the query]
```

In compact form:

$$
\boxed{\text{Embeddings} \rightarrow \text{Scores} \rightarrow \text{Weights} \rightarrow \text{Context}}
$$

## 5. Step 1: Select a Query

A **query** is the token representation for which we want to calculate a context vector.

For example, `journey` is the second token, so its embedding is:

$$
\mathbf{q} = \mathbf{x}_2
$$

The goal is to find how much information this query should receive from every input embedding in the sequence.

The same operation can later be repeated with `your`, `starts`, `with`, `one`, and `step` as the query.

## 6. Step 2: Calculate Attention Scores

An attention score measures the relationship between the selected query and an input embedding.

In this simplified method, calculate the score using a dot product:

$$
e_{2j} = \mathbf{x}_2^T\mathbf{x}_j
$$

For the six-token sequence, the scores for the `journey` query are:

$$
\mathbf{e}_2 = \begin{bmatrix}
\mathbf{x}_2^T\mathbf{x}_1 &
\mathbf{x}_2^T\mathbf{x}_2 &
\mathbf{x}_2^T\mathbf{x}_3 &
\mathbf{x}_2^T\mathbf{x}_4 &
\mathbf{x}_2^T\mathbf{x}_5 &
\mathbf{x}_2^T\mathbf{x}_6
\end{bmatrix}
$$

This produces one score for each input token.

### Why use the dot product?

For two vectors $\mathbf{a}$ and $\mathbf{b}$:

$$
\mathbf{a}^T\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos(\theta)
$$

where $\theta$ is the angle between the vectors.

When two vectors point in similar directions, their dot product tends to be larger than when they point in perpendicular directions, assuming comparable vector magnitudes. This makes the dot product a convenient way to create a raw compatibility score in this simplified example.

**Important mathematical detail:** A dot product depends on both vector direction and vector magnitude. It is not exactly the same as cosine similarity, which normalizes by vector magnitudes.

### Code: scores for one query

```python
import torch

# `inputs` has shape (number_of_tokens, embedding_dimension).
# The second row represents the token "journey".
query = inputs[1]

attention_scores = torch.empty(inputs.shape[0], dtype=inputs.dtype)

for i, token_embedding in enumerate(inputs):
    attention_scores[i] = torch.dot(query, token_embedding)

print(attention_scores)
```

`torch.dot()` calculates the dot product of two one-dimensional tensors. The loop compares the query with every input embedding, including the query embedding itself.

## 7. Convert Scores into Attention Weights

Attention scores are raw values. They do not yet form a normalized distribution that can be interpreted as relative contributions.

Attention weights are normalized scores that:

- are non-negative when produced by softmax;
- sum to one for each query;
- specify the relative contribution of each input embedding to the query's context vector.

For a query at position $i$, the attention weights are denoted by $a_{ij}$.

### Simple sum normalization

A basic normalization idea is to divide each score by the sum of all scores:

$$
a_j = \frac{e_j}{\sum_k e_k}
$$

This illustrates the idea of rescaling a set of values so that they add up to one. However, it is not a reliable general method for attention scores: dot products can be negative, and the total can be zero or close to zero. It can also preserve non-trivial proportions for small values when one score is much larger than the rest.

For attention, softmax is the standard choice in this calculation.

## 8. Why Softmax Is Preferred

The softmax function converts a vector of scores into positive weights that sum to one.

For a score vector $\mathbf{e}$, the softmax weight for element $j$ is:

$$
a_j = \frac{\exp(e_j)}{\sum_k \exp(e_k)}
$$

The exponential makes every output positive. Dividing by the sum of the exponentials makes the outputs add up to one.

### Why not simply divide by the sum?

Suppose the scores are:

$$
[1, 2, 3, 400]
$$

Direct sum normalization divides by $406$. The largest value receives most of the weight, but the other values retain non-zero proportions based directly on their original magnitudes.

Softmax exponentiates the values before normalization. A very large score can then dominate the distribution, while much smaller scores receive weights close to zero.

### Numerically stable softmax

Computing exponentials of very large numbers can cause numerical overflow. A stable form subtracts the maximum score before exponentiation:

$$
\operatorname{softmax}(\mathbf{e})_j =
\frac{\exp(e_j - m)}{\sum_k \exp(e_k - m)}
$$

where:

$$
m = \max_k e_k
$$

Subtracting the same constant from every score does not change the final softmax distribution. It reduces the size of the exponentials and helps avoid numerical instability.

In PyTorch, use the built-in implementation:

```python
attention_weights = torch.softmax(attention_scores, dim=0)
```

For a one-dimensional score vector, `dim=0` applies softmax across its elements.

### Scores versus weights

| Attention scores | Attention weights |
|---|---|
| Raw compatibility values | Normalized values |
| Can be negative, zero, or positive | Positive when calculated with softmax |
| Do not necessarily sum to one | Sum to one for each query |
| Used as input to normalization | Used to calculate the context vector |

## 9. Step 3: Calculate a Context Vector

After calculating the attention weights, combine the input embeddings using a weighted sum.

For query position $i$:

$$
\boxed{\mathbf{z}_i = \sum_{j=1}^{n} a_{ij}\mathbf{x}_j}
$$

For the `journey` query, each input embedding is multiplied by its corresponding attention weight:

$$
\mathbf{z}_2 = a_{21}\mathbf{x}_1 + a_{22}\mathbf{x}_2 + \cdots + a_{26}\mathbf{x}_6
$$

A token with a larger attention weight contributes more to the resulting context vector. A token with a smaller weight contributes less.

The context vector is an enriched representation: it combines the query's own embedding with information from the other tokens, weighted according to their scores.

### Code: weighted sum

```python
# Each attention weight scales the corresponding input embedding.
weighted_embeddings = attention_weights.unsqueeze(1) * inputs

# Add the weighted embeddings to obtain one context vector.
context_vector = weighted_embeddings.sum(dim=0)

print(context_vector)
```

`unsqueeze(1)` changes the weight tensor from shape `(n,)` to `(n, 1)`. This allows each scalar weight to multiply every component of its corresponding embedding row.

The weighted sum can also be written more compactly as:

```python
context_vector = attention_weights @ inputs
```

For shapes `(n,) @ (n, d)`, the result has shape `(d,)`.

## 10. PyTorch: Context Vector for One Query

The following complete example demonstrates the calculation for the `journey` token.

The numerical embeddings below are **illustrative toy values** chosen to demonstrate the tensor operations. They are not claimed to be pretrained embeddings or the exact values used in any external implementation.

```python
import torch

# Six illustrative token embeddings, each with three dimensions.
# Rows correspond to: your, journey, starts, with, one, step.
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

tokens = ["your", "journey", "starts", "with", "one", "step"]

# Select "journey" as the query. Python uses zero-based indexing.
query_index = 1
query = inputs[query_index]

# 1. Calculate one dot-product score for each input embedding.
attention_scores = torch.empty(inputs.shape[0], dtype=inputs.dtype)
for i, token_embedding in enumerate(inputs):
    attention_scores[i] = torch.dot(query, token_embedding)

# 2. Convert the scores into weights that sum to one.
attention_weights = torch.softmax(attention_scores, dim=0)

# 3. Calculate the weighted sum of the input embeddings.
context_vector = attention_weights @ inputs

print("Query:", tokens[query_index])
print("Attention scores:", attention_scores)
print("Attention weights:", attention_weights)
print("Sum of weights:", attention_weights.sum())
print("Context vector:", context_vector)
```

The result is one context vector with three components. The weights describe how much each of the six input embeddings contributes to the context vector for `journey`.

## 11. Calculate Attention for Every Token

The same calculation can be repeated for every token. Each token becomes a query once, and each query is compared with all input embeddings.

For a sequence with $n$ tokens, this produces an $n \times n$ attention-score matrix.

### The attention-score matrix

Let:

$$
X \in \mathbb{R}^{n \times d}
$$

The score matrix is:

$$
\boxed{E = XX^T}
$$

Its shape is:

$$
(n \times d)(d \times n) = n \times n
$$

Each element is:

$$
E_{ij} = \mathbf{x}_i^T\mathbf{x}_j
$$

- Row $i$ contains the scores for query token $i$ against all input tokens.
- Column $j$ contains the scores associated with input token $j$ across all queries.

### Normalize each row

Apply softmax along the last dimension:

$$
A = \operatorname{softmax}(E, \text{dim}=-1)
$$

For a two-dimensional matrix, `dim=-1` refers to the last dimension: the columns. This means each row is normalized independently, so every query's attention weights sum to one.

### Calculate all context vectors

Multiply the attention-weight matrix by the input embedding matrix:

$$
\boxed{Z = AX}
$$

The dimensions are:

$$
(n \times n)(n \times d) = n \times d
$$

Every row of $Z$ is the context vector for the corresponding token position.

### Complete vectorized PyTorch implementation

```python
# `inputs` has shape (n, d).

# 1. All pairwise dot products: shape (n, n).
attention_scores = inputs @ inputs.T

# 2. Normalize each query's row across all input tokens.
attention_weights = torch.softmax(attention_scores, dim=-1)

# 3. Weighted combination of input embeddings: shape (n, d).
context_vectors = attention_weights @ inputs

print("Input shape:", inputs.shape)
print("Attention scores shape:", attention_scores.shape)
print("Attention weights shape:", attention_weights.shape)
print("Context vectors shape:", context_vectors.shape)

# Check that each row of attention weights sums to one.
row_sums = attention_weights.sum(dim=-1)
print("Attention-weight row sums:", row_sums)
```

For six tokens with three-dimensional embeddings, the expected shapes are:

| Tensor | Shape | Meaning |
|---|---:|---|
| `inputs` | `(6, 3)` | Six token embeddings |
| `attention_scores` | `(6, 6)` | Score of every query against every input |
| `attention_weights` | `(6, 6)` | Row-normalized attention scores |
| `context_vectors` | `(6, 3)` | One context vector for each token |

The second row of `context_vectors` is the context vector for `journey`, because `journey` is the second token in the sequence and Python indexing starts at zero.

## 12. Understand the Matrix Dimensions

The matrix multiplication can be understood one query at a time.

For one query, its attention-weight row has shape $(1, n)$. The input matrix has shape $(n, d)$:

$$
(1 \times n)(n \times d) = (1 \times d)
$$

The result is one context vector.

For all queries, the attention-weight matrix has shape $(n, n)$:

$$
(n \times n)(n \times d) = (n \times d)
$$

The result contains all $n$ context vectors.

### Why does matrix multiplication produce a weighted sum?

Consider row $i$ of the attention-weight matrix:

$$
[a_{i1}, a_{i2}, \ldots, a_{in}]
$$

Multiplying this row by $X$ gives:

$$
a_{i1}\mathbf{x}_1 + a_{i2}\mathbf{x}_2 + \cdots + a_{in}\mathbf{x}_n
$$

That is exactly the weighted-sum formula for the context vector $\mathbf{z}_i$.

## 13. Why Matrix Multiplication Is Useful

A pair of nested loops can calculate all pairwise dot products:

```python
score_rows = []

for query_embedding in inputs:
    row_scores = []
    for input_embedding in inputs:
        row_scores.append(torch.dot(query_embedding, input_embedding))

    score_rows.append(torch.stack(row_scores))

loop_attention_scores = torch.stack(score_rows)
```

This is useful for understanding the operation, but it is cumbersome and usually less efficient than using the tensor operation:

```python
attention_scores = inputs @ inputs.T
```

Matrix multiplication calculates the same collection of row-to-row dot products in a compact operation and can take advantage of highly optimized numerical libraries and hardware.

For a query matrix $X$, the transpose $X^T$ turns the input rows into columns. The product $XX^T$ therefore compares every row with every other row.

## 14. Why Trainable Weights Are Needed

The simplified method calculates attention scores directly from the original embeddings. As a result, the attention pattern is strongly tied to the similarity represented by those embeddings.

But **semantic similarity and contextual importance are not always the same thing**.

Consider:

> The cat sat on the mat because it is warm.

Suppose the query is `warm`. A direct dot product between the `warm` embedding and every other embedding may give high scores to tokens that are semantically similar to `warm`. However, `mat` may be important to interpreting the sentence even if the embedding for `mat` is not especially similar to the embedding for `warm`.

A trainable attention mechanism introduces learned transformations so the model can learn which relationships matter for the task and context—not merely which original embedding vectors are closest in direction.

This is the key limitation of the no-trainable-weights version:

- It demonstrates how attention scores, weights, and context vectors are calculated.
- It does not learn task-specific projections from training data.
- Its dot-product scores are based directly on the supplied embeddings.

Trainable query, key, and value projections are the next step toward the attention mechanism used in modern transformer models.

## 15. What This Simplified Method Does Not Include

This implementation intentionally leaves out important parts of a full transformer attention layer:

| Component | Included here? | Explanation |
|---|---|---|
| Input token embeddings | Yes | Supplied as the input matrix $X$ |
| Dot-product attention scores | Yes | Computed as $XX^T$ |
| Softmax attention weights | Yes | Applied row by row |
| Weighted context vectors | Yes | Computed as $AX$ |
| Trainable query/key/value projections | No | The original embeddings are used directly |
| Causal mask | No | Every position can attend to every position in this simplified calculation |
| Multiple attention heads | No | Only one attention operation is demonstrated |

Because there is no causal mask, this calculation allows a token to use information from positions later in the sequence. It therefore should not be mistaken for the causal attention used to prevent a decoder from looking at future tokens during autoregressive next-token generation.

## 16. Common Mistakes and Checks

### 1. Confusing scores with weights

Scores are raw dot products. Weights are the values after softmax. Use the weights—not the raw scores—to calculate the weighted context vector.

### 2. Applying softmax along the wrong dimension

For a score matrix with shape `(n, n)`, use:

```python
attention_weights = torch.softmax(attention_scores, dim=-1)
```

This normalizes each row. Verify it with:

```python
print(attention_weights.sum(dim=-1))
```

Every value should be approximately `1.0`.

### 3. Forgetting zero-based indexing

The second token is at index `1`, not index `2`:

```python
query = inputs[1]  # "journey"
```

### 4. Multiplying embeddings by weights without broadcasting correctly

For a manual weighted sum, expand the weight dimension:

```python
weighted_embeddings = attention_weights.unsqueeze(1) * inputs
context_vector = weighted_embeddings.sum(dim=0)
```

For all tokens, matrix multiplication is simpler:

```python
context_vectors = attention_weights @ inputs
```

### 5. Treating toy embeddings as real model embeddings

The numerical input vectors in a demonstration are only examples. In an actual model, an embedding layer supplies learned vectors.

### Useful assertions

```python
# Every query's attention weights should sum to one.
assert torch.allclose(
    attention_weights.sum(dim=-1),
    torch.ones(inputs.shape[0]),
    atol=1e-6,
)

# There should be one context vector per input token.
assert context_vectors.shape == inputs.shape
```

## 17. Key Takeaways

- Token embeddings represent tokens, while context vectors combine information across a sequence.
- A query identifies which token's context vector is being calculated.
- Dot products produce raw attention scores between a query and the input embeddings.
- Softmax converts the scores into positive attention weights that sum to one.
- A context vector is the weighted sum of the input embeddings.
- For all tokens at once, the calculation is:

$$
E = XX^T, \qquad A = \operatorname{softmax}(E, \text{dim}=-1), \qquad Z = AX
$$

- Matrix multiplication performs all pairwise score calculations and all weighted sums in compact tensor operations.
- This simplified form has no trainable projections and therefore cannot learn contextual relationships as flexibly as a trainable attention layer.

## 18. Glossary

| Term | Meaning |
|---|---|
| Token | A unit produced by a tokenizer; it may be a whole word or a subword |
| Token embedding | A vector representation of a token |
| Query | The token representation currently seeking information from the sequence |
| Attention score | A raw compatibility value between a query and an input embedding |
| Attention weight | A normalized score that controls an input embedding's contribution |
| Softmax | A function that converts scores into positive values summing to one |
| Context vector | A weighted combination of the input embeddings for one query |
| Attention-weight matrix | A matrix whose rows contain the attention weights for each query |
| Trainable weights | Parameters learned during training that transform representations |
| Causal mask | A mask that prevents a position from attending to future positions |

## References

- Original source: [Simplified Attention Mechanism — Coded from Scratch in Python | No Trainable Weights](https://youtu.be/eSRhpYLerw4)
