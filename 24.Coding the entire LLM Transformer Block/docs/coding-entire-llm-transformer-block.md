# Coding the Entire LLM Transformer Block

## Table of Contents

- [1. Purpose of the Transformer Block](#1-purpose-of-the-transformer-block)
- [2. Where the Block Fits in GPT](#2-where-the-block-fits-in-gpt)
- [3. GPT-2 Small Configuration](#3-gpt-2-small-configuration)
- [4. The Five Building Blocks](#4-the-five-building-blocks)
  - [4.1 Causal Multi-Head Self-Attention](#41-causal-multi-head-self-attention)
  - [4.2 Layer Normalization](#42-layer-normalization)
  - [4.3 Dropout](#43-dropout)
  - [4.4 Feed-Forward Network and GELU](#44-feed-forward-network-and-gelu)
  - [4.5 Shortcut or Residual Connections](#45-shortcut-or-residual-connections)
- [5. Exact Order of Operations](#5-exact-order-of-operations)
- [6. Tensor Shapes Through the Block](#6-tensor-shapes-through-the-block)
- [7. Pre-Layer Normalization](#7-pre-layer-normalization)
- [8. Implementing the Components in PyTorch](#8-implementing-the-components-in-pytorch)
  - [8.1 GPT-2 Configuration](#81-gpt-2-configuration)
  - [8.2 Layer Normalization](#82-layer-normalization)
  - [8.3 GELU Activation](#83-gelu-activation)
  - [8.4 Feed-Forward Network](#84-feed-forward-network)
  - [8.5 Causal Multi-Head Attention](#85-causal-multi-head-attention)
  - [8.6 Transformer Block](#86-transformer-block)
- [9. Complete Runnable Implementation](#9-complete-runnable-implementation)
- [10. Understanding the Forward Pass Line by Line](#10-understanding-the-forward-pass-line-by-line)
- [11. Why the Block Preserves Its Input Shape](#11-why-the-block-preserves-its-input-shape)
- [12. Stacking Transformer Blocks](#12-stacking-transformer-blocks)
- [13. Attention vs Feed-Forward Processing](#13-attention-vs-feed-forward-processing)
- [14. Common Mistakes](#14-common-mistakes)
- [15. Key Takeaways](#15-key-takeaways)
- [16. Glossary](#16-glossary)
- [References](#references)

---

## 1. Purpose of the Transformer Block

A Transformer block is a reusable neural-network module that transforms a sequence of token representations while preserving the sequence length and embedding dimension.

In a GPT-style decoder, the block combines five main components:

1. Causal multi-head self-attention
2. Layer normalization
3. Dropout
4. A feed-forward neural network
5. Shortcut (residual) connections

The main objective is to combine information from other tokens with the representation of each token, then further process each token representation using a feed-forward network.

The block does **not** predict the next token directly. It returns updated contextual representations. The GPT model applies additional processing and an output head to turn these representations into vocabulary logits.

### Main idea

- Attention lets a token gather information from earlier tokens in the sequence.
- The feed-forward network transforms each token representation independently.
- Layer normalization helps control the scale of the features.
- Dropout regularizes the model during training.
- Residual connections provide an identity path around each major sublayer and support gradient flow.

## 2. Where the Block Fits in GPT

A simplified GPT processing pipeline is:

```text
Input text
    |
    v
Tokenizer
    |
    v
Token IDs
    |
    v
Token embeddings + positional embeddings
    |
    v
Embedding dropout
    |
    v
Transformer block 1
    |
    v
Transformer block 2
    |
    v
       ...
    |
    v
Transformer block 12
    |
    v
Final layer normalization
    |
    v
Output projection (language-model head)
    |
    v
Vocabulary logits
    |
    v
Next-token selection / decoding
```

The Transformer block is repeated multiple times. In the GPT-2 Small configuration used here, there are 12 blocks.

### Inside one Transformer block

```mermaid
flowchart TD
    A["Input x"] --> B["Save residual: shortcut = x"]
    B --> C["LayerNorm 1"]
    C --> D["Causal Multi-Head Attention"]
    D --> E["Dropout"]
    E --> F["Add shortcut"]
    F --> G["Save residual: shortcut = x"]
    G --> H["LayerNorm 2"]
    H --> I["Feed-Forward Network"]
    I --> J["Dropout"]
    J --> K["Add shortcut"]
    K --> L["Output"]
```

The two residual additions are essential parts of the block. The first surrounds the attention sublayer; the second surrounds the feed-forward sublayer.

## 3. GPT-2 Small Configuration

The implementation follows the GPT-2 Small dimensions described in the source material.

| Configuration | Value | Meaning |
|---|---:|---|
| `vocab_size` | 50,257 | Number of token IDs in the tokenizer vocabulary |
| `context_length` | 1,024 | Maximum number of tokens processed in one context window |
| `emb_dim` | 768 | Number of features in each token representation |
| `n_heads` | 12 | Number of attention heads inside each attention module |
| `n_layers` | 12 | Number of Transformer blocks stacked in GPT-2 Small |
| `drop_rate` | 0.1 | Dropout probability |
| `qkv_bias` | `False` | Whether Q, K, and V projections use bias terms |

### Do not confuse attention heads with Transformer blocks

These two configuration values describe different levels of the architecture:

- `n_heads = 12`: one multi-head attention module contains 12 attention heads.
- `n_layers = 12`: the complete GPT model stacks 12 Transformer blocks.

Each Transformer block contains its own multi-head attention module.

### Head dimension

The embedding dimension is split across the attention heads:

$$
d_{\text{head}} = \frac{d_{\text{model}}}{h}
$$

For GPT-2 Small:

$$
d_{\text{head}} = \frac{768}{12} = 64
$$

Each of the 12 heads therefore works with 64-dimensional query, key, and value representations.

## 4. The Five Building Blocks

### 4.1 Causal Multi-Head Self-Attention

Self-attention allows each token to build a representation using information from other tokens in the same sequence.

For GPT-style next-token prediction, attention must be causal: a token cannot use information from future tokens.

For example, when processing:

```text
Every effort moves you
```

the representation at `effort` may use `Every` and `effort`, but it must not use `moves` or `you`.

The attention operation creates queries, keys, and values from the input representations. In simplified form:

$$
Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V
$$

The attention scores are:

$$
S = \frac{QK^\top}{\sqrt{d_{\text{head}}}}
$$

A causal mask prevents attention to future positions. The masked scores are converted into attention weights with softmax, and the weights are used to combine the values:

$$
\text{Attention}(Q,K,V)
=
\text{softmax}\left(\frac{QK^\top + M}{\sqrt{d_{\text{head}}}}\right)V
$$

Here, `M` represents the causal masking operation. In code, future positions are filled with negative infinity before softmax so their probabilities become zero.

The heads are combined and projected back to the model embedding dimension. Therefore, the attention module maps:

$$
(B,T,768)\rightarrow(B,T,768)
$$

where:

- $B$ = batch size
- $T$ = number of tokens
- $768$ = embedding dimension

The attention module changes the **content** of each token representation, not its shape.

### 4.2 Layer Normalization

Layer normalization normalizes the feature values within each token representation.

For an input tensor shaped `(batch, tokens, embedding_dim)`, normalization is performed over the last dimension:

```python
mean = x.mean(dim=-1, keepdim=True)
variance = x.var(dim=-1, keepdim=True, unbiased=False)
```

For one token vector $x$, the normalized output is:

$$
\hat{x} = \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

The normalized values are then adjusted using trainable scale and shift parameters:

$$
y = \gamma\hat{x}+\beta
$$

- $\mu$ is the mean of the token's embedding features.
- $\sigma^2$ is the population variance of those features.
- $\epsilon$ is a small constant for numerical stability.
- $\gamma$ is the learnable scale vector.
- $\beta$ is the learnable shift vector.

The feature dimension remains unchanged.

**Important:** Layer normalization is applied independently to every token. It does not calculate one shared mean across all examples in the batch.

### 4.3 Dropout

Dropout randomly sets selected activations to zero during training.

For a dropout probability of `0.1`, each eligible activation has a 10% probability of being dropped during a training pass. PyTorch uses inverted dropout: surviving activations are scaled so that their expected value remains consistent.

Dropout can reduce overfitting by discouraging the network from relying too heavily on a fixed set of activations.

In this implementation, dropout appears in two distinct places:

1. Inside attention, on the attention weights.
2. In the Transformer block, after the attention output and after the feed-forward output, before each residual addition.

Dropout is disabled automatically when the model is put into evaluation mode with `model.eval()`.

### 4.4 Feed-Forward Network and GELU

The feed-forward network (FFN) is a small neural network applied independently to every token position.

In GPT-2 Small, it expands the feature dimension by a factor of four, applies GELU, and contracts the representation back to its original size.

$$
768 \rightarrow 3072 \rightarrow 768
$$

The sequence length and batch size remain unchanged.

The structure is:

```text
Input token representation: 768 features
              |
              v
Linear expansion: 768 -> 3072
              |
              v
GELU activation
              |
              v
Linear contraction: 3072 -> 768
              |
              v
Output token representation: 768 features
```

GELU introduces nonlinearity. The tanh approximation used in the GPT-2-style implementation is:

$$
\operatorname{GELU}(x)
=
\frac{1}{2}x
\left[
1+\tanh\left(
\sqrt{\frac{2}{\pi}}
\left(x+0.044715x^3\right)
\right)
\right]
$$

The FFN does not calculate relationships between different token positions. It transforms the features of each position using the same learned layers.

### 4.5 Shortcut or Residual Connections

A shortcut connection adds the input of a sublayer to that sublayer's output.

For a sublayer represented by $F$:

$$
y = x + F(x)
$$

The input $x$ has a direct path to the addition, bypassing the operations inside $F$.

This gives gradients an identity route during backpropagation. It helps deep networks train more effectively and mitigates vanishing-gradient problems, although it does not guarantee that gradients can never vanish.

For residual addition, both tensors must have compatible shapes:

$$
\operatorname{shape}(x)=\operatorname{shape}(F(x))
$$

That is why the attention and feed-forward modules return the original embedding dimension.

## 5. Exact Order of Operations

The GPT-2-style Transformer block in this implementation uses **pre-layer normalization**.

### Attention sublayer

Let the original block input be $x$.

1. Save the input as the residual.
2. Normalize the input.
3. Apply causal multi-head self-attention.
4. Apply dropout.
5. Add the saved input.

Mathematically:

$$
x_1 = x + \operatorname{Dropout}
\left(
\operatorname{MHA}(\operatorname{LN}_1(x))
\right)
$$

### Feed-forward sublayer

The result of the attention sublayer becomes the input to the second sublayer.

1. Save the current representation as the residual.
2. Apply the second layer normalization.
3. Apply the feed-forward network.
4. Apply dropout.
5. Add the saved representation.

Mathematically:

$$
y = x_1 + \operatorname{Dropout}
\left(
\operatorname{FFN}(\operatorname{LN}_2(x_1))
\right)
$$

The block returns $y$.

### Complete conceptual sequence

```text
x
|
+-------------------------------+
|                               |
v                               |
LayerNorm 1                     |
|                               |
Causal Multi-Head Attention     |
|                               |
Dropout                         |
|                               |
+------------- Add -------------+
              |
              v
             x1
              |
              +-------------------------------+
              |                               |
              v                               |
         LayerNorm 2                          |
              |                               |
       Feed-Forward Network                   |
              |                               |
           Dropout                            |
              |                               |
              +------------- Add -------------+
                            |
                            v
                         Output
```

## 6. Tensor Shapes Through the Block

Assume the input contains:

- Batch size: 2
- Tokens per sequence: 4
- Embedding dimension: 768

The input shape is:

$$
X\in\mathbb{R}^{2\times4\times768}
$$

| Operation | Shape | Why the shape changes or stays the same |
|---|---|---|
| Input | `(2, 4, 768)` | Two sequences, four tokens each, 768 features per token |
| LayerNorm 1 | `(2, 4, 768)` | Normalizes features without changing dimensions |
| Q, K, V projection | Each `(2, 4, 768)` | Projects each token into Q, K, and V features |
| Split into heads | Each `(2, 12, 4, 64)` | Splits 768 features across 12 heads |
| Attention scores | `(2, 12, 4, 4)` | Each head compares four query positions with four key positions |
| Attention context, merged | `(2, 4, 768)` | Combines the 12 heads back into 768 features |
| Attention dropout | `(2, 4, 768)` | Dropout does not change shape |
| First residual addition | `(2, 4, 768)` | Adds tensors with identical shape |
| LayerNorm 2 | `(2, 4, 768)` | Normalizes each token's features |
| FFN expansion | `(2, 4, 3072)` | Expands the last dimension by four |
| GELU | `(2, 4, 3072)` | Activation preserves shape |
| FFN contraction | `(2, 4, 768)` | Returns to the original embedding size |
| FFN dropout | `(2, 4, 768)` | Dropout does not change shape |
| Second residual addition | `(2, 4, 768)` | Adds tensors with identical shape |
| Block output | `(2, 4, 768)` | Same shape as the input |

### Why attention scores have shape `(B, H, T, T)`

For every batch and attention head, each of the $T$ query positions receives a score against each of the $T$ key positions.

Therefore, the score tensor has four dimensions:

$$
(B,H,T,T)
$$

For the example:

$$
(2,12,4,4)
$$

### Why the feed-forward expansion does not change the sequence length

`nn.Linear` operates on the final dimension of the input tensor. For an input `(B, T, C)`, it transforms each token's `C` features while leaving `B` and `T` unchanged.

Thus:

$$
(2,4,768)\rightarrow(2,4,3072)\rightarrow(2,4,768)
$$

## 7. Pre-Layer Normalization

The Transformer block described here applies layer normalization **before** each major sublayer:

- Before multi-head attention
- Before the feed-forward network

This arrangement is called pre-layer normalization, or Pre-LN.

In contrast, a post-layer-normalization arrangement applies normalization after the relevant sublayer and residual operation. The source material contrasts GPT-2's pre-normalization arrangement with the post-normalization layout used in the original Transformer design.

The distinction is about where normalization sits in the computation graph. The code must preserve the intended order.

**Do not move `norm1` or `norm2` after the residual addition** when implementing this Pre-LN block.

## 8. Implementing the Components in PyTorch

The Transformer block combines previously defined modules. The implementation below includes those dependencies so the code can run as a standalone example.

The block composition follows the source architecture: `att`, `ff`, `norm1`, `norm2`, and `drop_shortcut`. The included attention module uses a combined QKV projection, splits the projection into heads, and applies a causal mask.

### 8.1 GPT-2 Configuration

```python
GPT2_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}
```

The Transformer block directly uses `context_length`, `emb_dim`, `n_heads`, `drop_rate`, and `qkv_bias`.

`vocab_size` is used by the tokenizer embedding and output head in the complete GPT model. `n_layers` controls how many Transformer blocks the outer GPT model creates.

### 8.2 Layer Normalization

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()

        self.eps = eps

        # Learnable feature-wise scale and shift parameters.
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize each token across its embedding features.
        mean = x.mean(dim=-1, keepdim=True)

        # Use population variance, matching GPT-2-style LayerNorm.
        variance = x.var(
            dim=-1,
            keepdim=True,
            unbiased=False
        )

        # Epsilon avoids division by zero.
        x_norm = (x - mean) / torch.sqrt(variance + self.eps)

        # Apply learnable scale and shift.
        return self.scale * x_norm + self.shift
```

Important implementation details:

- `dim=-1` means the final dimension: the embedding features.
- `keepdim=True` retains a singleton dimension so broadcasting works.
- `unbiased=False` uses population variance rather than Bessel-corrected sample variance.
- `scale` and `shift` are trainable parameters.

### 8.3 GELU Activation

```python
class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (
            1.0 + torch.tanh(
                math.sqrt(2.0 / math.pi)
                * (x + 0.044715 * torch.pow(x, 3))
            )
        )
```

This is the tanh-based GELU approximation used in the GPT-2-style implementation.

### 8.4 Feed-Forward Network

```python
class FeedForward(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()

        emb_dim = cfg["emb_dim"]

        self.layers = nn.Sequential(
            # Expansion: C -> 4C
            nn.Linear(emb_dim, 4 * emb_dim),

            # Nonlinear transformation
            GELU(),

            # Contraction: 4C -> C
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
```

`nn.Sequential` runs its child modules in order. Here the order is expansion, activation, and contraction.

### 8.5 Causal Multi-Head Attention

The Transformer block expects an attention module that accepts and returns tensors of shape `(B, T, emb_dim)`.

The following implementation is included to make the complete example executable. It uses one projection layer for Q, K, and V, then splits the result into three tensors.

```python
class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        num_heads: int,
        dropout: float,
        qkv_bias: bool = False,
    ):
        super().__init__()

        if d_out % num_heads != 0:
            raise ValueError(
                "d_out must be divisible by num_heads."
            )

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        # One projection produces concatenated Q, K, and V.
        self.qkv = nn.Linear(
            d_in,
            3 * d_out,
            bias=qkv_bias
        )

        # Combines the attention heads after they are merged.
        self.out_proj = nn.Linear(d_out, d_out)

        self.attn_dropout = nn.Dropout(dropout)

        # True entries identify future positions that must be masked.
        causal_mask = torch.triu(
            torch.ones(
                context_length,
                context_length,
                dtype=torch.bool
            ),
            diagonal=1
        )

        # A registered buffer moves with the module across devices.
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, _ = x.shape

        if num_tokens > self.causal_mask.size(0):
            raise ValueError(
                "Input sequence is longer than context_length."
            )

        # Shape: (B, T, 3 * d_out)
        qkv = self.qkv(x)

        # Each tensor has shape: (B, T, d_out)
        queries, keys, values = qkv.chunk(3, dim=-1)

        # Split the embedding dimension into attention heads.
        queries = queries.view(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        keys = keys.view(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        values = values.view(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        # Attention scores: (B, H, T, T)
        scores = queries @ keys.transpose(-2, -1)

        # Prevent each position from attending to future positions.
        mask = self.causal_mask[:num_tokens, :num_tokens]
        scores = scores.masked_fill(mask, float("-inf"))

        # Scale scores before softmax.
        attn_weights = torch.softmax(
            scores / math.sqrt(self.head_dim),
            dim=-1
        )

        # Dropout is applied to attention weights during training.
        attn_weights = self.attn_dropout(attn_weights)

        # Combine values using the attention weights.
        context = attn_weights @ values

        # Merge heads back into the model embedding dimension.
        context = context.transpose(1, 2).contiguous().view(
            batch_size,
            num_tokens,
            self.d_out
        )

        return self.out_proj(context)
```

The registered causal mask is a buffer rather than a trainable parameter. It is not optimized by gradient descent, but it moves to the same device as the module.

### 8.6 Transformer Block

This is the central class. It composes attention, feed-forward processing, normalization, dropout, and residual addition.

```python
class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()

        emb_dim = cfg["emb_dim"]

        self.att = MultiHeadAttention(
            d_in=emb_dim,
            d_out=emb_dim,
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )

        self.ff = FeedForward(cfg)

        self.norm1 = LayerNorm(emb_dim)
        self.norm2 = LayerNorm(emb_dim)

        # Used after attention and after the feed-forward network.
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # --------------------------------------
        # First sublayer: attention + residual
        # --------------------------------------

        shortcut = x

        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)

        # Residual addition
        x = x + shortcut

        # --------------------------------------
        # Second sublayer: FFN + residual
        # --------------------------------------

        shortcut = x

        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)

        # Residual addition
        x = x + shortcut

        return x
```

A separate class for shortcut connections is unnecessary here. Each shortcut is implemented with two operations:

```python
shortcut = x
x = x + shortcut
```

The saved tensor is the input to the corresponding sublayer. It is not the original input to the entire Transformer block in both places: the second residual saves the result after the first residual addition.

## 9. Complete Runnable Implementation

The following script combines all required classes and checks the block's output shape, gradients, and causal behavior.

```python
import math
import torch
import torch.nn as nn


GPT2_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(
            dim=-1,
            keepdim=True,
            unbiased=False
        )
        x_norm = (x - mean) / torch.sqrt(variance + self.eps)
        return self.scale * x_norm + self.shift


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (
            1.0 + torch.tanh(
                math.sqrt(2.0 / math.pi)
                * (x + 0.044715 * torch.pow(x, 3))
            )
        )


class FeedForward(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        emb_dim = cfg["emb_dim"]

        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        num_heads: int,
        dropout: float,
        qkv_bias: bool = False,
    ):
        super().__init__()

        if d_out % num_heads != 0:
            raise ValueError(
                "d_out must be divisible by num_heads."
            )

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.qkv = nn.Linear(
            d_in,
            3 * d_out,
            bias=qkv_bias
        )
        self.out_proj = nn.Linear(d_out, d_out)
        self.attn_dropout = nn.Dropout(dropout)

        causal_mask = torch.triu(
            torch.ones(
                context_length,
                context_length,
                dtype=torch.bool
            ),
            diagonal=1
        )
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, _ = x.shape

        if num_tokens > self.causal_mask.size(0):
            raise ValueError(
                "Input sequence is longer than context_length."
            )

        qkv = self.qkv(x)
        queries, keys, values = qkv.chunk(3, dim=-1)

        queries = queries.view(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        keys = keys.view(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        values = values.view(
            batch_size,
            num_tokens,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        scores = queries @ keys.transpose(-2, -1)
        mask = self.causal_mask[:num_tokens, :num_tokens]
        scores = scores.masked_fill(mask, float("-inf"))

        attn_weights = torch.softmax(
            scores / math.sqrt(self.head_dim),
            dim=-1
        )
        attn_weights = self.attn_dropout(attn_weights)

        context = attn_weights @ values
        context = context.transpose(1, 2).contiguous().view(
            batch_size,
            num_tokens,
            self.d_out
        )

        return self.out_proj(context)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()

        emb_dim = cfg["emb_dim"]

        self.att = MultiHeadAttention(
            d_in=emb_dim,
            d_out=emb_dim,
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )

        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(emb_dim)
        self.norm2 = LayerNorm(emb_dim)
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x


if __name__ == "__main__":
    torch.manual_seed(7)

    # Two sequences, four tokens per sequence, 768 features per token.
    x = torch.randn(
        2,
        4,
        GPT2_CONFIG_124M["emb_dim"],
        requires_grad=True
    )

    block = TransformerBlock(GPT2_CONFIG_124M)

    # Evaluation mode disables dropout for deterministic checks.
    block.eval()

    output = block(x)

    print("Input shape: ", tuple(x.shape))
    print("Output shape:", tuple(output.shape))

    assert output.shape == x.shape

    # Confirm that gradients can flow through the block.
    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    print("Input gradients:", "valid")

    # Causal check: changing future tokens must not change
    # the output at the first token position.
    with torch.no_grad():
        sample_a = torch.randn(1, 4, GPT2_CONFIG_124M["emb_dim"])
        sample_b = sample_a.clone()

        sample_b[:, 1:, :] += 100.0

        output_a = block(sample_a)
        output_b = block(sample_b)

        first_position_is_causal = torch.allclose(
            output_a[:, 0, :],
            output_b[:, 0, :],
            atol=1e-5,
            rtol=1e-5
        )

        assert first_position_is_causal

    print("Causal masking:", "valid")
```

Expected output shape:

```text
Input shape:  (2, 4, 768)
Output shape: (2, 4, 768)
Input gradients: valid
Causal masking: valid
```

The numerical tensor values depend on the random initialization. The expected shape and checks are the important parts of this example.

## 10. Understanding the Forward Pass Line by Line

Consider the first part:

```python
shortcut = x
x = self.norm1(x)
x = self.att(x)
x = self.drop_shortcut(x)
x = x + shortcut
```

| Line | What happens | Why it is needed |
|---|---|---|
| `shortcut = x` | Preserves the sublayer input | Creates the identity path |
| `self.norm1(x)` | Normalizes each token's features | Prepares input for attention |
| `self.att(x)` | Performs causal self-attention | Adds information from permitted context positions |
| `self.drop_shortcut(x)` | Applies dropout to attention output | Regularizes the attention sublayer |
| `x + shortcut` | Adds the saved input | Completes the first residual connection |

The second part follows the same pattern, but uses the feed-forward network:

```python
shortcut = x
x = self.norm2(x)
x = self.ff(x)
x = self.drop_shortcut(x)
x = x + shortcut
```

The second `shortcut = x` is important. It saves the output of the first residual addition, which is now the input to the feed-forward sublayer.

### Why use the same dropout module twice?

The module stores the dropout probability. Each call samples a dropout mask during training. Reusing the module does not mean that the same mask is applied twice.

## 11. Why the Block Preserves Its Input Shape

The block begins with:

$$
X\in\mathbb{R}^{B\times T\times C}
$$

Each major operation preserves or restores the feature dimension:

- Layer normalization: $C\rightarrow C$
- Multi-head attention: $C\rightarrow C$
- Attention dropout: $C\rightarrow C$
- First residual addition: requires $C=C$
- Feed-forward expansion: $C\rightarrow4C$
- GELU: $4C\rightarrow4C$
- Feed-forward contraction: $4C\rightarrow C$
- FFN dropout: $C\rightarrow C$
- Second residual addition: requires $C=C$

Therefore:

$$
\operatorname{shape}(\operatorname{TransformerBlock}(X))
=
\operatorname{shape}(X)
$$

For the example:

$$
(2,4,768)\rightarrow(2,4,768)
$$

Shape preservation is what makes it possible to stack multiple blocks without changing the expected input dimension between blocks.

The output is not identical to the input. Its feature values have been updated by attention and feed-forward processing. The shape remains the same, while the information represented by each token becomes more contextualized.

## 12. Stacking Transformer Blocks

A GPT-2 Small model uses 12 Transformer blocks.

A simplified PyTorch container for stacking the blocks is:

```python
transformer_blocks = nn.Sequential(
    *[
        TransformerBlock(GPT2_CONFIG_124M)
        for _ in range(GPT2_CONFIG_124M["n_layers"])
    ]
)
```

The `*` unpacks the generated list so that each block becomes a separate child module in `nn.Sequential`.

Each block receives a tensor shaped `(B, T, 768)` and returns the same shape. Therefore, the output of one block can be passed directly into the next block.

This code creates only the stack of Transformer blocks. A complete GPT model also needs token embeddings, positional embeddings, embedding dropout, a final normalization layer, and an output projection.

## 13. Attention vs Feed-Forward Processing

These two modules perform different jobs.

| Property | Multi-Head Attention | Feed-Forward Network |
|---|---|---|
| Main purpose | Mix information across token positions | Transform the features of each token |
| Looks at other token positions? | Yes | No |
| GPT-style causal restriction? | Yes | Not needed |
| Typical GPT-2 feature dimensions | `768 -> 768` | `768 -> 3072 -> 768` |
| Main operation | Attention-weighted combination of values | Linear layers with GELU |
| Output shape | `(B, T, 768)` | `(B, T, 768)` |

A useful way to remember the distinction:

- **Attention asks:** Which other tokens should contribute information to this token?
- **Feed-forward processing asks:** How should this token's current features be transformed?

Both are needed. Attention provides token-to-token communication, while the feed-forward network increases the model's ability to transform the resulting representations.

## 14. Common Mistakes

### 1. Adding tensors with different shapes

Incorrect:

```python
x = x + ffn_output
```

This fails when `ffn_output` has 3,072 features but `x` has 768.

The feed-forward network must contract back to the original embedding dimension before residual addition.

### 2. Saving the wrong residual input

The second residual must save the value after the attention residual addition:

```python
shortcut = x
x = self.norm2(x)
```

Do not reuse the original block input for the second residual. Each residual surrounds its own sublayer.

### 3. Applying normalization in the wrong location

This implementation is Pre-LN. Normalize before attention and before the FFN.

Moving normalization after residual addition changes the architecture.

### 4. Confusing `n_heads` and `n_layers`

`n_heads` controls the number of attention heads inside one attention module. `n_layers` controls how many Transformer blocks the GPT model stacks.

### 5. Forgetting causal masking

Without a causal mask, a token could use future-token information during training. That would violate the autoregressive next-token prediction setup.

### 6. Forgetting to merge the attention heads

The attention output is initially separated into heads. The heads must be transposed and merged back into the model embedding dimension before the output projection and residual addition.

### 7. Calling `.view()` after `.transpose()` without making the tensor contiguous

A transpose can change the tensor's memory layout. Calling `.contiguous()` before `.view()` makes the intended reshape safe in this implementation.

### 8. Leaving dropout active during evaluation

Use:

```python
model.eval()
```

This disables dropout for evaluation. Use `model.train()` when training.

### 9. Assuming the block predicts a word

The Transformer block returns contextual hidden states, not vocabulary probabilities. The complete GPT model still needs final normalization and an output head to produce logits.

### 10. Assuming shortcut connections guarantee perfect gradient flow

Residual paths provide a direct route for gradients and help deep networks train. They reduce the risk of vanishing gradients but do not guarantee that every gradient remains large.

## 15. Key Takeaways

- A Transformer block combines causal multi-head attention, layer normalization, dropout, a feed-forward network with GELU, and residual connections.
- The GPT-2-style block uses Pre-LN: normalization is applied before attention and before the FFN.
- The first residual surrounds attention; the second residual surrounds the FFN.
- Attention mixes information across token positions. The FFN transforms each token's features independently.
- The FFN expands the feature dimension by four and then contracts it back.
- Residual addition requires matching tensor shapes.
- The block preserves `(batch, tokens, embedding_dim)` throughout.
- GPT-2 Small stacks 12 such blocks.
- The Transformer block produces contextual hidden states. The output head is responsible for converting the final hidden states into vocabulary logits.

## 16. Glossary

| Term | Meaning |
|---|---|
| Transformer block | A repeated neural-network module used in Transformer models |
| Multi-head attention | An attention mechanism that uses multiple attention heads |
| Causal mask | A mask that prevents attention to future token positions |
| Context vector | A token representation enriched with information from other permitted tokens |
| Layer normalization | Feature normalization performed independently for each token |
| Dropout | A training-time regularization method that randomly drops activations |
| Feed-forward network | A position-wise neural network applied to each token representation |
| GELU | A smooth activation function used in the FFN |
| Shortcut connection | A direct path that adds a sublayer's input to its output |
| Residual addition | The element-wise addition used to combine the shortcut and sublayer output |
| Pre-LN | An architecture that applies normalization before a sublayer |
| Embedding dimension | Number of features used to represent each token |
| Attention head dimension | Number of features assigned to one attention head |
| Logits | Unnormalized scores over the model's vocabulary |
