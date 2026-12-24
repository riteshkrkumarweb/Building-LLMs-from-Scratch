# Building the GPT-2 Small Model from Scratch

A practical guide to assembling the GPT-2 Small architecture in PyTorch, from token IDs to vocabulary-sized logits.

> **Scope:** This document builds the GPT model architecture and explains its tensor flow. It does not load pretrained GPT-2 weights, train the model, decode logits, or generate text. A randomly initialized model produces arbitrary logits until it is trained or supplied with pretrained weights.

## Table of Contents

- [1. Big Picture](#1-big-picture)
- [2. GPT-2 Small Configuration](#2-gpt-2-small-configuration)
- [3. Complete Forward-Pass Flow](#3-complete-forward-pass-flow)
- [4. Tensor Shape Walkthrough](#4-tensor-shape-walkthrough)
  - [4.1 Token IDs](#41-token-ids)
  - [4.2 Token Embeddings](#42-token-embeddings)
  - [4.3 Positional Embeddings](#43-positional-embeddings)
  - [4.4 Combining the Embeddings](#44-combining-the-embeddings)
  - [4.5 Transformer Blocks](#45-transformer-blocks)
  - [4.6 Final Normalization and Output Head](#46-final-normalization-and-output-head)
- [5. Self-Contained PyTorch Implementation](#5-self-contained-pytorch-implementation)
  - [5.1 Configuration](#51-configuration)
  - [5.2 Layer Normalization](#52-layer-normalization)
  - [5.3 GELU Activation](#53-gelu-activation)
  - [5.4 Feed-Forward Network](#54-feed-forward-network)
  - [5.5 Causal Multi-Head Self-Attention](#55-causal-multi-head-self-attention)
  - [5.6 Transformer Block](#56-transformer-block)
  - [5.7 GPT Model](#57-gpt-model)
- [6. Run a Forward Pass](#6-run-a-forward-pass)
- [7. Understanding the Logits Tensor](#7-understanding-the-logits-tensor)
- [8. Parameter Count and Weight Tying](#8-parameter-count-and-weight-tying)
- [9. Memory Requirements](#9-memory-requirements)
- [10. Tokenization Is Outside the Model](#10-tokenization-is-outside-the-model)
- [11. Common Mistakes](#11-common-mistakes)
- [12. Key Takeaways](#12-key-takeaways)
- [13. Glossary](#13-glossary)
- [References](#references)

---

## 1. Big Picture

GPT is a decoder-only Transformer language model. Its job is to process a sequence of token IDs and produce a score for every possible next token at every input position.

The complete model can be understood as six stages:

1. Convert text into token IDs using a tokenizer.
2. Look up a trainable vector for each token ID.
3. Look up a trainable vector for each token position.
4. Add token and positional embeddings, then apply embedding dropout.
5. Pass the sequence through a stack of Transformer blocks, followed by a final LayerNorm.
6. Project every token representation to vocabulary-sized logits.

```mermaid
flowchart TD
    A[Input text] --> B[GPT-2 tokenizer]
    B --> C[Token IDs: B × T]
    C --> D[Token embedding]
    E[Position indices] --> F[Positional embedding]
    D --> G[Add embeddings]
    F --> G
    G --> H[Embedding dropout]
    H --> I[12 Transformer blocks]
    I --> J[Final LayerNorm]
    J --> K[Output projection]
    K --> L[Logits: B × T × 50257]
```

The Transformer block itself contains two residual sub-blocks:

```text
Input x
  │
  ├── LayerNorm → Causal Multi-Head Attention → Dropout ──┐
  │                                                       + → x₁
  └──────────────────────── residual path ────────────────┘
                                                          │
  ├── LayerNorm → Feed-Forward Network (Linear → GELU → Linear)
  │              → Dropout ───────────────────────────────┐
  │                                                      + → Output
  └──────────────────────── residual path ───────────────┘
```

The important design principle is that each Transformer block preserves the hidden representation size. The input and output of one block both have shape `(batch_size, sequence_length, 768)`. Therefore, multiple blocks can be stacked without changing the shape between blocks.

## 2. GPT-2 Small Configuration

The architecture in this implementation uses the GPT-2 Small configuration commonly associated with approximately 124 million parameters when the token embedding and output projection weights are tied.

| Configuration | Value | Meaning |
|---|---:|---|
| `vocab_size` | 50,257 | Number of tokenizer token IDs |
| `context_length` | 1,024 | Maximum sequence length processed at once |
| `emb_dim` | 768 | Hidden size / embedding dimension |
| `n_heads` | 12 | Attention heads in each block |
| `n_layers` | 12 | Transformer blocks stacked in the model |
| `drop_rate` | 0.1 | Dropout probability during training |
| `qkv_bias` | `False` | Whether Q, K and V projections use bias terms |
| `ffn expansion` | 4 | Feed-forward hidden size is `4 × 768 = 3,072` |

### Do not confuse heads with layers

- **12 attention heads** are used inside the attention module of each Transformer block.
- **12 Transformer blocks** are stacked one after another in the GPT-2 Small model.

These are two different configuration values.

## 3. Complete Forward-Pass Flow

The model's `forward()` method accepts integer token IDs. It does not accept raw text directly.

```text
Token IDs                         (B, T)
    │
    ├── Token embedding            (B, T, 768)
    │
    ├── Positional embedding       (T, 768)
    │
    └── Element-wise addition      (B, T, 768)
             │
             └── Embedding dropout (B, T, 768)
                      │
                      └── 12 Transformer blocks
                               │
                               └── Final LayerNorm
                                        │
                                        └── Output head
                                                 │
                                                 └── Logits (B, T, 50257)
```

Here:

- `B` = batch size, or the number of sequences processed together.
- `T` = sequence length, or the number of tokens in each sequence.
- `768` = GPT-2 Small hidden dimension.
- `50,257` = vocabulary size.

Only the final output projection changes the last dimension from `768` to `50,257`.

## 4. Tensor Shape Walkthrough

For a concrete example, suppose the input contains two sequences, each with four token IDs:

`input_ids.shape == (2, 4)`

The following shape walkthrough uses `B = 2`, `T = 4`, and `D = 768`.

### 4.1 Token IDs

Each integer identifies one token in the GPT-2 vocabulary.

```python
import torch

input_ids = torch.tensor([
    [15496, 995, 11, 318],
    [40, 588, 257, 262],
])
```

The values above are only example IDs, not a meaningful sentence encoding. The shape is:

$$
(B, T) = (2, 4)
$$

The model needs integer IDs because `nn.Embedding` uses each ID as an index into a learned embedding matrix.

### 4.2 Token Embeddings

The token embedding table has one row per vocabulary ID and 768 columns:

$$
W_{token} \in \mathbb{R}^{50257 \times 768}
$$

Looking up four IDs returns four 768-dimensional vectors per sequence:

$$
(2, 4) \rightarrow (2, 4, 768)
$$

The embedding vectors are trainable parameters. Their initial values do not yet encode useful language knowledge; training adjusts them.

### 4.3 Positional Embeddings

The position table has one row for each allowed position and 768 columns:

$$
W_{position} \in \mathbb{R}^{1024 \times 768}
$$

For a sequence of length four, the model looks up positions `0, 1, 2, 3`:

$$
(4) \rightarrow (4, 768)
$$

A leading batch dimension is not required for the position table lookup. When added to token embeddings, PyTorch broadcasts `(4, 768)` across the batch dimension.

### 4.4 Combining the Embeddings

Token and positional embeddings have matching dimensions, so they can be added element by element:

$$
X = E_{token} + E_{position}
$$

Shape:

$$
(2, 4, 768) + (4, 768) \rightarrow (2, 4, 768)
$$

Embedding dropout is then applied. Dropout changes values during training, not tensor shape.

### 4.5 Transformer Blocks

Each block accepts and returns:

$$
(B, T, D) = (2, 4, 768)
$$

Inside the attention module, Q, K and V are split into 12 heads. The per-head dimension is:

$$
D_{head} = \frac{768}{12} = 64
$$

A typical shape progression inside multi-head attention is:

| Operation | Shape |
|---|---|
| Input | `(2, 4, 768)` |
| Combined QKV projection | `(2, 4, 2304)` |
| Split into Q, K and V | Three tensors of `(2, 4, 768)` |
| Split into heads and transpose | Three tensors of `(2, 12, 4, 64)` |
| Attention scores | `(2, 12, 4, 4)` |
| Weighted values per head | `(2, 12, 4, 64)` |
| Merge heads | `(2, 4, 768)` |
| Attention output projection | `(2, 4, 768)` |

The causal mask prevents a position from attending to future positions. This is essential for autoregressive next-token prediction.

The feed-forward sub-block expands the last dimension and then contracts it:

$$
768 \rightarrow 3072 \rightarrow 768
$$

The intermediate activation does not change the shape. The residual addition also requires the branch output and shortcut input to have matching shapes.

After all 12 blocks, the sequence still has shape `(2, 4, 768)`.

### 4.6 Final Normalization and Output Head

The final LayerNorm normalizes the hidden dimension for each token and preserves shape:

$$
(2, 4, 768) \rightarrow (2, 4, 768)
$$

The output head is a linear projection from the hidden dimension to vocabulary size:

$$
W_{out} \in \mathbb{R}^{768 \times 50257}
$$

Therefore:

$$
(2, 4, 768) \rightarrow (2, 4, 50257)
$$

Each of the four positions in each batch now has 50,257 scores: one score for every vocabulary token.

## 5. Self-Contained PyTorch Implementation

The implementation below defines the building blocks in one place so it can be studied as a standalone file. It follows the architecture and configuration described in the source material: pre-normalization, causal multi-head attention, GELU feed-forward layers, dropout, residual additions, a final normalization layer and an output head.

**Requirements:** Python and PyTorch. The optional tokenizer example later in this document also uses `tiktoken`.

### 5.1 Configuration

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

### 5.2 Layer Normalization

LayerNorm computes statistics across the final feature dimension independently for every token. The learned scale and shift allow the network to adjust the normalized values.

```python
import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)
        return self.scale * normalized + self.shift
```

### 5.3 GELU Activation

The tanh approximation used for GPT-2-style GELU is:

$$
GELU(x) = 0.5x\left[1 + \tanh\left(\sqrt{\frac{2}{\pi}}(x + 0.044715x^3)\right)\right]
$$

```python
import math


class GELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (
            1.0
            + torch.tanh(
                math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
            )
        )
```

### 5.4 Feed-Forward Network

The feed-forward network operates on each token representation independently. It expands the hidden dimension four times, applies GELU, and projects back to the original hidden dimension.

```python
class FeedForward(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        emb_dim = cfg["emb_dim"]
        hidden_dim = 4 * emb_dim

        self.layers = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            GELU(),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
```

### 5.5 Causal Multi-Head Self-Attention

This module uses one combined linear layer to produce Q, K and V, then splits the result into three tensors. It applies a causal mask, computes scaled dot-product attention and merges the heads.

```python
import math


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()

        emb_dim = cfg["emb_dim"]
        n_heads = cfg["n_heads"]
        context_length = cfg["context_length"]
        dropout = cfg["drop_rate"]

        if emb_dim % n_heads != 0:
            raise ValueError("emb_dim must be divisible by n_heads")

        self.n_heads = n_heads
        self.head_dim = emb_dim // n_heads
        self.emb_dim = emb_dim

        self.qkv = nn.Linear(
            emb_dim,
            3 * emb_dim,
            bias=cfg["qkv_bias"],
        )
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.attn_dropout = nn.Dropout(dropout)

        # True values mark positions that must not be attended to.
        causal_mask = torch.triu(
            torch.ones(context_length, context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        if seq_len > self.causal_mask.size(0):
            raise ValueError(
                f"Sequence length {seq_len} exceeds context length "
                f"{self.causal_mask.size(0)}"
            )

        # One projection produces Q, K and V together.
        qkv = self.qkv(x)  # (B, T, 3 * D)
        queries, keys, values = qkv.chunk(3, dim=-1)

        # Split the embedding dimension into attention heads.
        queries = queries.reshape(
            batch_size, seq_len, self.n_heads, self.head_dim
        ).transpose(1, 2)  # (B, H, T, Hd)
        keys = keys.reshape(
            batch_size, seq_len, self.n_heads, self.head_dim
        ).transpose(1, 2)
        values = values.reshape(
            batch_size, seq_len, self.n_heads, self.head_dim
        ).transpose(1, 2)

        # Scaled dot-product attention scores.
        scores = queries @ keys.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        # Block future positions to preserve autoregressive behaviour.
        mask = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        context = weights @ values  # (B, H, T, Hd)

        # Merge heads back into the model embedding dimension.
        context = context.transpose(1, 2).contiguous()
        context = context.reshape(batch_size, seq_len, self.emb_dim)

        return self.out_proj(context)
```

### 5.6 Transformer Block

The block has two pre-normalized residual sub-blocks:

1. LayerNorm → attention → residual dropout → add the original input.
2. LayerNorm → feed-forward network → residual dropout → add the previous sub-block output.

```python
class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.att = MultiHeadAttention(cfg)
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.ff = FeedForward(cfg)
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention sub-block with a residual connection.
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        # Feed-forward sub-block with a second residual connection.
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x
```

### 5.7 GPT Model

The full model combines token embeddings, positional embeddings, embedding dropout, a stack of Transformer blocks, final LayerNorm and the output projection.

```python
class GPTModel(nn.Module):
    def __init__(self, cfg: dict, tie_weights: bool = False):
        super().__init__()

        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"],
            cfg["vocab_size"],
            bias=False,
        )

        # Optional: share output projection weights with token embeddings.
        if tie_weights:
            self.out_head.weight = self.tok_emb.weight

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        if in_idx.ndim != 2:
            raise ValueError("Input token IDs must have shape (batch, sequence)")

        batch_size, seq_len = in_idx.shape
        if seq_len > self.cfg["context_length"]:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context length "
                f"{self.cfg['context_length']}"
            )

        # Token IDs -> learned token vectors.
        tok_embeds = self.tok_emb(in_idx)  # (B, T, D)

        # Positions 0 ... T-1 -> learned positional vectors.
        positions = torch.arange(seq_len, device=in_idx.device)
        pos_embeds = self.pos_emb(positions)  # (T, D)

        # Broadcasting adds the same position vectors to each batch item.
        x = tok_embeds + pos_embeds  # (B, T, D)
        x = self.drop_emb(x)

        # Pass through the stacked Transformer blocks.
        x = self.trf_blocks(x)  # (B, T, D)

        # Normalize and project each token representation to vocabulary scores.
        x = self.final_norm(x)
        logits = self.out_head(x)  # (B, T, vocab_size)

        return logits
```

## 6. Run a Forward Pass

This example uses two batches with four token IDs in each batch. The IDs are illustrative. To run the architecture without downloading a pretrained checkpoint:

```python
import torch

model = GPTModel(GPT2_CONFIG_124M)

input_ids = torch.tensor(
    [
        [15496, 995, 11, 318],
        [40, 588, 257, 262],
    ],
    dtype=torch.long,
)

model.eval()  # Disable dropout for a deterministic inference-style pass.

with torch.no_grad():
    logits = model(input_ids)

print("Input shape:", tuple(input_ids.shape))
print("Logits shape:", tuple(logits.shape))
```

Expected shapes:

```text
Input shape: (2, 4)
Logits shape: (2, 4, 50257)
```

The values are not meaningful language predictions because this model has randomly initialized parameters. The example verifies the forward-pass structure and output dimensions, not language quality.

## 7. Understanding the Logits Tensor

The output has three dimensions:

$$
(B, T, V)
$$

For the example above:

$$
(2, 4, 50257)
$$

- Dimension 0 contains the two sequences in the batch.
- Dimension 1 contains one output position for each input token.
- Dimension 2 contains one score for every token in the vocabulary.

For a sequence containing four tokens, the model returns four vocabulary-score vectors. These correspond to next-token prediction at each position:

| Input context visible at a position | Training target for next-token prediction |
|---|---|
| `Every` | `effort` |
| `Every effort` | `moves` |
| `Every effort moves` | `you` |
| `Every effort moves you` | The following token, e.g. `forward` in the illustrative phrase |

The causal attention mask ensures a position cannot use future tokens when forming its representation.

**Logits are not probabilities.** They are unnormalized scores. A later decoding or training step may apply softmax or another selection/sampling procedure. This architecture section stops at returning logits; it does not implement that next-token decoding procedure.

## 8. Parameter Count and Weight Tying

A crucial detail is why a GPT-2 Small architecture can be described as approximately 124 million parameters while a straightforward implementation with separate token embeddings and output weights has approximately 163 million parameters.

### Token embedding table

The token embedding matrix has:

$$
50257 \times 768 = 38,597,376
$$

parameters.

### Output projection

The output head has a weight matrix of the same number of values:

$$
768 \times 50257 = 38,597,376
$$

The two matrices have compatible shapes when represented in PyTorch:

- `tok_emb.weight`: `(50257, 768)`
- `out_head.weight`: `(50257, 768)`

### Untied and tied weights

With separate matrices, both tables are counted independently. The implementation above defaults to `tie_weights=False`, matching that separate-layer setup.

With weight tying, the output head reuses the token embedding parameter:

```python
model = GPTModel(GPT2_CONFIG_124M, tie_weights=True)
```

This line assigns the same `Parameter` object to the embedding layer and output head. It does not merely copy equal values into two separate matrices.

For this architecture and the stated bias choices, the parameter counts are:

| Setup | Parameter count (approximately) |
|---|---:|
| Separate token and output weights | 163,009,536 (163.0M) |
| Tied token and output weights | 124,412,160 (124.4M) |

The difference is exactly one vocabulary-by-embedding matrix:

$$
163,009,536 - 38,597,376 = 124,412,160
$$

Weight tying reduces the number of unique learned parameters and the storage required for those weights. Whether tying is desirable is an architectural choice; it should not be treated as a universal guarantee of better or worse model quality.

### Count parameters in PyTorch

```python
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")
```

For a model with shared parameters, PyTorch's normal parameter iterator avoids counting the same parameter object twice.

## 9. Memory Requirements

For the untied 163,009,536-parameter model, assuming 32-bit floating-point parameters:

$$
163,009,536 \times 4 = 652,038,144\text{ bytes}
$$

That is approximately **652 MB** in decimal units, or **622 MiB** in binary units, for parameter storage alone.

This is not the total memory required for training. Training also needs memory for gradients, optimizer state and intermediate activations. Memory use during inference also includes input tensors, attention intermediates, runtime allocations and other overhead.

The tied version stores one fewer vocabulary-by-embedding matrix, reducing parameter storage by about 147 MiB when stored in FP32.

## 10. Tokenization Is Outside the Model

The model's `forward()` method receives token IDs, not strings. Text tokenization happens before the model is called.

GPT-2 uses byte-level BPE tokenization. A visible word is not guaranteed to correspond to exactly one token: a token can represent a whole word, part of a word, whitespace, or other byte-level text fragments.

Optional example using `tiktoken`:

```python
# Install once in the Python environment:
# pip install tiktoken

import tiktoken
import torch

encoder = tiktoken.get_encoding("gpt2")
text = "Every effort moves you"

# Encode text into integer token IDs.
token_ids = encoder.encode(text)
input_ids = torch.tensor([token_ids], dtype=torch.long)

print("Token IDs:", token_ids)
print("Input shape:", tuple(input_ids.shape))
```

The tokenizer's output length may differ from the number of visible words. The model uses token count, not whitespace-separated word count, when enforcing the context-length limit.

## 11. Common Mistakes

| Mistake | Why it is a problem | Correct approach |
|---|---|---|
| Passing raw text to `GPTModel` | The model expects integer token IDs | Tokenize text before calling the model |
| Using floating-point token IDs | Embedding lookup expects integer indices | Use `torch.long` token IDs |
| Confusing `n_heads` and `n_layers` | They control different parts of the architecture | Heads are inside each block; layers are the number of blocks |
| Forgetting positional embeddings | Token embeddings alone do not identify sequence position | Add position vectors before Transformer blocks |
| Adding tensors with incompatible shapes | Residual addition requires matching dimensions | Keep each residual branch at hidden size 768 |
| Omitting the causal mask | A position could access future tokens | Mask keys at positions later than the current query |
| Applying softmax inside the output head | It changes logits into probabilities prematurely | Return raw logits; apply decoding or loss logic separately |
| Calling `model.train()` for evaluation | Dropout remains active | Use `model.eval()` for inference-style evaluation |
| Treating random logits as useful predictions | Randomly initialized parameters have not learned language | Train the model or load compatible pretrained weights |
| Exceeding context length | The position table and causal mask are limited to 1,024 positions | Keep `sequence_length <= 1024` or use a deliberately changed configuration |
| Assuming 124M parameters with untied weights | Separate token and output matrices add about 38.6M extra parameters | Tie the weights when reproducing the tied parameter count |

## 12. Key Takeaways

- The GPT model converts token IDs into token and positional embeddings, then adds them.
- Embedding dropout is applied before the Transformer stack.
- GPT-2 Small uses 12 Transformer blocks, each containing causal multi-head attention and a feed-forward network.
- Each block uses two pre-normalization layers and two residual connections.
- The hidden shape remains `(B, T, 768)` throughout the Transformer stack and final LayerNorm.
- The output projection changes the final dimension from `768` to the vocabulary size `50,257`.
- The returned tensor contains logits, not decoded words or probabilities.
- Separate embedding and output matrices produce about 163.0M parameters; tying them produces about 124.4M unique parameters for this configuration.
- Building the architecture is not the same as training it or loading pretrained GPT-2 weights.

## 13. Glossary

| Term | Meaning |
|---|---|
| Token ID | Integer index assigned to a token by a tokenizer |
| Vocabulary | Set of all token IDs known to the tokenizer/model |
| Token embedding | Learned vector associated with a token ID |
| Positional embedding | Learned vector associated with a token position |
| Hidden dimension | Number of features in each token representation; 768 here |
| Context length | Maximum number of input tokens processed in one sequence; 1,024 here |
| Transformer block | Module containing attention, feed-forward processing, normalization, dropout and residual paths |
| Causal mask | Mask that prevents attention to future token positions |
| Logits | Unnormalized scores over the vocabulary |
| Weight tying | Reuse of one parameter matrix for token embeddings and output projection |
| Forward pass | Computation that maps input token IDs to output logits |

## References

- Source: *Coding the 124 million parameter GPT-2 model* — <https://2outube.com/watch?v=G3-JgHckzjw>
- PyTorch `nn.Embedding`: <https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html>
- PyTorch `nn.Linear`: <https://pytorch.org/docs/stable/generated/torch.nn.Linear.html>
- PyTorch `nn.Dropout`: <https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html>
