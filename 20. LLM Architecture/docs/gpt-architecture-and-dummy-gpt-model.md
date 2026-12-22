# GPT Architecture and the Dummy GPT Model

## Table of Contents

- [1. Overview](#1-overview)
- [2. Where the GPT Architecture Fits in an LLM](#2-where-the-gpt-architecture-fits-in-an-llm)
  - [2.1 The three broad stages](#21-the-three-broad-stages)
  - [2.2 The complete input-to-output path](#22-the-complete-input-to-output-path)
- [3. The Transformer Block](#3-the-transformer-block)
  - [3.1 Components inside a Transformer block](#31-components-inside-a-transformer-block)
  - [3.2 Why attention is central but not the entire Transformer](#32-why-attention-is-central-but-not-the-entire-transformer)
- [4. A Brief Review of Masked Multi-Head Attention](#4-a-brief-review-of-masked-multi-head-attention)
- [5. GPT-2 Small Configuration](#5-gpt-2-small-configuration)
  - [5.1 Configuration parameters](#51-configuration-parameters)
  - [5.2 GPT-2 model sizes](#52-gpt-2-model-sizes)
- [6. What Enters the GPT Model](#6-what-enters-the-gpt-model)
  - [6.1 Tokenization happens before the model forward pass](#61-tokenization-happens-before-the-model-forward-pass)
  - [6.2 Input tensor shape](#62-input-tensor-shape)
- [7. Token Embeddings](#7-token-embeddings)
  - [7.1 The embedding lookup matrix](#71-the-embedding-lookup-matrix)
  - [7.2 Token embedding shapes](#72-token-embedding-shapes)
  - [7.3 How token embeddings are learned](#73-how-token-embeddings-are-learned)
- [8. Positional Embeddings](#8-positional-embeddings)
  - [8.1 Why position information is needed](#81-why-position-information-is-needed)
  - [8.2 The positional embedding matrix](#82-the-positional-embedding-matrix)
  - [8.3 Looking up positions in PyTorch](#83-looking-up-positions-in-pytorch)
- [9. Combining Token and Positional Embeddings](#9-combining-token-and-positional-embeddings)
- [10. Embedding Dropout](#10-embedding-dropout)
- [11. The Transformer Stack and Final Normalization](#11-the-transformer-stack-and-final-normalization)
- [12. The Output Head and Logits](#12-the-output-head-and-logits)
  - [12.1 Why the output dimension equals vocabulary size](#121-why-the-output-dimension-equals-vocabulary-size)
  - [12.2 What logits represent](#122-what-logits-represent)
  - [12.3 Next-token targets during training](#123-next-token-targets-during-training)
- [13. The Dummy GPT Architecture in PyTorch](#13-the-dummy-gpt-architecture-in-pytorch)
  - [13.1 Configuration](#131-configuration)
  - [13.2 Placeholder Transformer and normalization classes](#132-placeholder-transformer-and-normalization-classes)
  - [13.3 Dummy GPT model](#133-dummy-gpt-model)
  - [13.4 Run a shape test](#134-run-a-shape-test)
- [14. Complete Tensor Shape Trace](#14-complete-tensor-shape-trace)
- [15. What Is Trainable at This Stage](#15-what-is-trainable-at-this-stage)
- [16. Common Misunderstandings and Implementation Notes](#16-common-misunderstandings-and-implementation-notes)
- [17. Key Takeaways](#17-key-takeaways)
- [18. Glossary](#18-glossary)
- [References](#references)

---

## 1. Overview

A GPT-style large language model is a deep neural network that processes token IDs and produces a score for every possible next token at every sequence position.

The architecture brings together concepts that are often studied separately:

- Tokenization converts text into token IDs.
- Token embeddings convert token IDs into dense vectors.
- Positional embeddings add information about token order.
- Transformer blocks process the sequence using masked multi-head attention and other neural-network layers.
- A final normalization layer prepares the final hidden representations.
- An output head maps each hidden representation to vocabulary-sized logits.

The goal of this architecture overview is to understand how these parts connect. Some internal components—such as layer normalization, feed-forward networks, dropout, and shortcut connections—are represented by placeholders in the initial implementation. Their detailed implementations belong in later stages of building the model.

## 2. Where the GPT Architecture Fits in an LLM

### 2.1 The three broad stages

The overall process of building a language model can be divided into three broad stages:

1. **Foundation and architecture:** prepare data, tokenize text, create embeddings, understand attention, and assemble the model architecture.
2. **Pre-training:** train the model's parameters on a large text corpus using a next-token prediction objective.
3. **Fine-tuning:** adapt the pre-trained model for a more specific task or behavior.

The architecture described here belongs to the foundation stage. It explains how the components previously studied—especially embeddings and attention—fit into one GPT model.

### 2.2 The complete input-to-output path

A simplified GPT processing path is:

```text
Raw text
   |
   v
Tokenizer
   |
   v
Token IDs                         Shape: (batch_size, sequence_length)
   |
   v
Token embedding lookup           Shape: (batch_size, sequence_length, embedding_dim)
   |
   +  Positional embeddings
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
  ...
   |
   v
Transformer block 12              GPT-2 Small configuration
   |
   v
Final layer normalization
   |
   v
Output head
   |
   v
Logits                            Shape: (batch_size, sequence_length, vocabulary_size)
   |
   v
Softmax / token selection / decoding
   |
   v
Predicted token or generated text
```

The tokenizer is outside the neural network's `forward()` method in this implementation. The model receives token IDs, not a raw text string.

## 3. The Transformer Block

A Transformer block is the central processing unit repeated throughout the GPT architecture. It receives a sequence of vectors and returns a sequence of vectors with the same overall shape.

The block combines multiple operations rather than consisting of attention alone.

### 3.1 Components inside a Transformer block

The block described in the architecture contains these components:

1. Layer normalization.
2. Masked multi-head self-attention.
3. Dropout.
4. A shortcut (residual) connection.
5. Another layer normalization.
6. A feed-forward neural network.
7. GELU activation inside the feed-forward network.
8. Another dropout operation.
9. Another shortcut (residual) connection.

A simplified conceptual view is:

```text
Input hidden states
       |
       v
Layer normalization
       |
       v
Masked multi-head attention
       |
       v
Dropout
       |
       +----------------------------- Input shortcut
       |                                      |
       +--------------------(addition) <------+
                              |
                              v
                     Layer normalization
                              |
                              v
                    Feed-forward network
                       (GELU activation)
                              |
                              v
                            Dropout
                              |
                              +------------- Shortcut from block input
                              |                       |
                              +---------(addition) <--+
                                         |
                                         v
                                  Block output
```

This diagram is a conceptual summary of the components and shortcut paths. Exact tensor operations and ordering are implemented when the individual layers are built.

### 3.2 Why attention is central but not the entire Transformer

Masked multi-head attention allows each token to build a contextual representation from the tokens that are permitted by the causal mask. It helps represent relationships between tokens.

However, the Transformer block also needs other operations:

- **Layer normalization** helps control the scale and distribution of hidden activations.
- **Feed-forward networks** transform each token representation using learned neural-network layers.
- **GELU** provides a nonlinear activation in the feed-forward network.
- **Dropout** randomly disables selected activations during training as a regularization method.
- **Shortcut connections** provide paths that add earlier representations to later representations.

The attention mechanism is a crucial component of the Transformer, but the complete Transformer is the combination of these components.

## 4. A Brief Review of Masked Multi-Head Attention

The input to attention is a sequence of token representations. Learned projection matrices produce queries, keys, and values:

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

Queries are compared with keys to calculate attention scores. The scores are scaled, masked where future-token access is not allowed, and passed through softmax to obtain attention weights. The weights are then applied to the values to produce contextual representations.

A compact expression for causal self-attention is:

$$
\operatorname{Attention}(Q,K,V)
= \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V
$$

Here, $M$ is a causal mask that prevents a position from attending to future positions. In multi-head attention, several attention heads operate in parallel and their results are combined.

The important connection is that attention transforms the input representations into contextualized representations. The rest of the Transformer block further processes those representations.

## 5. GPT-2 Small Configuration

The architecture uses the GPT-2 Small configuration as its reference model. The target model is commonly described here as having approximately 124 million parameters and 12 Transformer blocks.

### 5.1 Configuration parameters

| Parameter | Value | Meaning |
|---|---:|---|
| `vocab_size` | 50,257 | Number of token IDs supported by the tokenizer vocabulary. |
| `context_length` | 1,024 | Maximum number of tokens processed in one context window. |
| `emb_dim` | 768 | Number of values in each token's hidden representation. |
| `n_heads` | 12 | Number of attention heads inside each Transformer block. |
| `n_layers` | 12 | Number of Transformer blocks stacked in the model. |
| `drop_rate` | Configurable | Dropout probability used by dropout layers. A numeric value is not specified in the spoken transcript. |
| `qkv_bias` | `False` | Whether query, key, and value projection layers use bias terms in the described configuration. |

**Important distinction:** `n_heads` and `n_layers` describe different things. There are 12 attention heads inside each Transformer block, and there are 12 Transformer blocks in the GPT-2 Small model.

The head dimension can be calculated from the embedding dimension and number of heads:

$$
 d_{\text{head}} = \frac{d_{\text{model}}}{n_{\text{heads}}}
$$

For this configuration:

$$
 d_{\text{head}} = \frac{768}{12} = 64
$$

This value is a direct calculation from the configuration.

### 5.2 GPT-2 model sizes

The model family has configurations with different depths and embedding dimensions:

| GPT-2 variant | Transformer blocks | Embedding dimension |
|---|---:|---:|
| Small | 12 | 768 |
| Medium | 24 | 1,024 |
| Large | 36 | 1,280 |
| Extra Large | 48 | 1,600 |

The architecture in these notes focuses on GPT-2 Small because it is more practical to work with on a local machine than the larger variants.

The transcript notes that an earlier parameter-count figure of 117 million was later revised to approximately 124 million for the small model. The configuration used throughout this architecture build is the 124-million-parameter version.

## 6. What Enters the GPT Model

### 6.1 Tokenization happens before the model forward pass

The original text is first processed by a tokenizer. GPT-2 uses byte-pair encoding (BPE), a subword tokenization approach.

For example, the input text:

```text
Every effort moves you
```

is converted into a sequence of token IDs:

```text
[token_id_1, token_id_2, token_id_3, token_id_4]
```

The IDs shown above are placeholders for illustration. Actual IDs depend on the tokenizer vocabulary.

A word-level tokenizer can encounter text that is not present in its fixed vocabulary. A subword tokenizer can represent text using smaller pieces, reducing the out-of-vocabulary problem associated with whole-word vocabularies.

The GPT model's `forward()` method begins after tokenization. It accepts a tensor of token IDs.

### 6.2 Input tensor shape

Let:

- $B$ = batch size, the number of text sequences processed together.
- $T$ = sequence length, the number of tokens in each sequence.
- $V$ = vocabulary size.
- $D$ = embedding dimension.

The input token-ID tensor has shape:

$$
X_{\text{ids}} \in \mathbb{Z}^{B \times T}
$$

For example, if a batch contains two text sequences and each sequence has four tokens:

$$
X_{\text{ids}} \text{ shape} = (2,4)
$$

Each row represents one text sequence; each column represents a token position.

## 7. Token Embeddings

Token IDs are integers. Neural-network layers need vector representations, so each token ID is mapped to a trainable dense vector.

### 7.1 The embedding lookup matrix

The token embedding layer can be understood as a lookup matrix with one row per vocabulary entry and one column per embedding feature.

Its shape is:

$$
E_{\text{token}} \in \mathbb{R}^{V \times D}
$$

For GPT-2 Small:

$$
E_{\text{token}} \text{ shape} = (50257,768)
$$

Each row corresponds to one token ID. Looking up a token ID retrieves the row associated with that ID.

For example, if a token has ID 44, the embedding layer retrieves row 44. That row contains 768 learned values.

This is why an embedding layer is often described as a lookup table: integer IDs select rows from a trainable matrix.

### 7.2 Token embedding shapes

The input IDs have shape $(B,T)$. After the embedding lookup, each integer is replaced with a vector of length $D$:

$$
(B,T) \longrightarrow (B,T,D)
$$

For a batch of two sequences with four tokens each:

$$
(2,4) \longrightarrow (2,4,768)
$$

The tensor now contains one 768-dimensional vector for every token position in every sequence.

### 7.3 How token embeddings are learned

The embedding matrix is initialized with values before training. At the beginning, these values do not yet contain the useful task-specific relationships the model needs.

During pre-training, the loss is calculated from the model's next-token predictions. Backpropagation computes gradients, and the optimizer updates trainable parameters—including the token embedding matrix.

The embeddings therefore become learned representations rather than fixed dictionary definitions.

## 8. Positional Embeddings

### 8.1 Why position information is needed

A sequence contains both token identities and token order. The model needs information about where a token occurs in the context.

For example, the same token can appear at different positions in different sequences. A positional representation gives the model a trainable vector associated with each position.

### 8.2 The positional embedding matrix

The positional embedding matrix contains one row for every supported position in the context window. Each row has the same dimensionality as a token embedding so that the two vectors can be added.

Its shape is:

$$
E_{\text{position}} \in \mathbb{R}^{C \times D}
$$

where $C$ is the context length.

For GPT-2 Small:

$$
E_{\text{position}} \text{ shape} = (1024,768)
$$

There are 1,024 position vectors because the model's context window supports at most 1,024 token positions. Each position vector has 768 dimensions.

### 8.3 Looking up positions in PyTorch

For a sequence of length four, the position indices are:

```python
import torch

position_ids = torch.arange(4)
# tensor([0, 1, 2, 3])
```

Those indices select the first four rows of the positional embedding matrix.

In a batch, the same position sequence is used for each row when all sequences have the same length. The positional embeddings can therefore be broadcast across the batch dimension when added to token embeddings.

## 9. Combining Token and Positional Embeddings

The token embedding and positional embedding have matching dimensions, so they can be added element by element:

$$
X = E_{\text{token}}[X_{\text{ids}}] + E_{\text{position}}[0:T]
$$

For GPT-2 Small, each side contributes a 768-dimensional vector at every token position.

The resulting tensor keeps the same shape:

$$
(B,T,768) + (1,T,768) \longrightarrow (B,T,768)
$$

Conceptually:

```text
Token ID at position 0  -> token vector (768 values)
Position 0              -> position vector (768 values)
                              |
                              v
                   element-wise addition
                              |
                              v
                 combined vector (768 values)
```

The combined representation carries token information together with information about the token's position.

## 10. Embedding Dropout

After token and positional embeddings are added, the result is passed through an embedding dropout layer.

Dropout randomly sets selected activations to zero during training. This discourages the network from relying too heavily on particular activations and can help reduce overfitting.

Dropout does not change the tensor's shape:

$$
(B,T,D) \longrightarrow (B,T,D)
$$

In PyTorch, a dropout layer can be created with:

```python
import torch.nn as nn

drop_rate = 0.1  # Illustrative setting
dropout = nn.Dropout(p=drop_rate)
```

The transcript identifies a configurable dropout rate but does not state its numeric value in the spoken explanation. The runnable example below uses `0.1` as an illustrative setting; it is a code-example choice, not a value established by the transcript.

## 11. The Transformer Stack and Final Normalization

After embedding dropout, the tensor passes through the stack of Transformer blocks.

For GPT-2 Small, the number of blocks is 12. The output of one block becomes the input to the next block.

If the hidden-state input to a block has shape $(B,T,D)$, the block preserves that outer shape:

$$
(B,T,D) \longrightarrow (B,T,D)
$$

The real block performs attention, feed-forward transformations, normalization, dropout, and shortcut additions. In the initial skeleton, the block is a placeholder so that the overall model can be assembled before the internal operations are implemented.

After the Transformer stack, the architecture applies a final layer normalization. This is separate from the normalization operations that occur inside individual Transformer blocks.

The final normalization also preserves the hidden-state shape:

$$
(B,T,D) \longrightarrow (B,T,D)
$$

## 12. The Output Head and Logits

The Transformer stack returns one hidden representation for every input token. The model then needs to translate each hidden representation into scores over the tokenizer vocabulary.

### 12.1 Why the output dimension equals vocabulary size

The output head is a learned linear layer that maps from the embedding dimension $D$ to the vocabulary size $V$.

Its weight matrix has the mapping:

$$
D \longrightarrow V
$$

For GPT-2 Small:

$$
768 \longrightarrow 50257
$$

Therefore, the output tensor has shape:

$$
(B,T,768) \longrightarrow (B,T,50257)
$$

Each token position receives a vector with one score for every token in the vocabulary.

### 12.2 What logits represent

The values returned by the output head are called **logits**. Logits are raw, unnormalized scores. They are not probabilities yet.

To convert logits into a probability distribution over the vocabulary, softmax is applied along the vocabulary dimension:

$$
P(token_i \mid context) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}
$$

where $z_i$ is the logit for vocabulary token $i$.

After softmax, the probabilities for a given position sum to 1. Before softmax, the logits can be negative, positive, and have arbitrary scale.

The transcript sometimes uses probability informally when describing the output matrix, but technically the model's output head returns logits. Softmax or another selection procedure is applied afterward.

### 12.3 Next-token targets during training

Suppose the tokenized sequence corresponds to:

```text
Every | effort | moves | you | forward
```

The input context can be:

```text
Every | effort | moves | you
```

The corresponding next-token targets are:

```text
effort | moves | you | forward
```

This produces a next-token prediction target at each input position:

| Input available at a position | Target token |
|---|---|
| `Every` | `effort` |
| `Every effort` | `moves` |
| `Every effort moves` | `you` |
| `Every effort moves you` | `forward` |

The causal attention mask ensures that the representation at a position cannot use future tokens when making its prediction.

The output tensor contains logits for every position, not just the final position. During training, these positions can be compared with the appropriately shifted target tokens. During text generation, the final position's logits are typically the ones used to choose the next token.

## 13. The Dummy GPT Architecture in PyTorch

The purpose of the dummy model is to assemble the full GPT data flow before implementing every internal component.

The model contains:

- A token embedding layer.
- A positional embedding layer.
- Embedding dropout.
- A stack of placeholder Transformer blocks.
- A placeholder final normalization layer.
- An output head that produces vocabulary-sized logits.

The Transformer block and normalization classes below are deliberately placeholders. They return their input unchanged. They make the model runnable and allow its tensor dimensions to be checked, but they do not yet implement a real GPT Transformer block.

### 13.1 Configuration

```python
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,  # Illustrative example value; configure as required.
    "qkv_bias": False,
}
```

The `drop_rate` value above is supplied only to make the example executable. The spoken transcript names the setting but does not give its numerical value.

### 13.2 Placeholder Transformer and normalization classes

```python
import torch
import torch.nn as nn


class DummyTransformerBlock(nn.Module):
    """Placeholder for a complete Transformer block."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, x):
        # A real block will apply attention, feed-forward layers,
        # normalization, dropout, and shortcut connections.
        # This placeholder returns the input unchanged.
        return x


class DummyLayerNorm(nn.Module):
    """Placeholder for the model's layer normalization."""

    def __init__(self, emb_dim):
        super().__init__()
        self.emb_dim = emb_dim

    def forward(self, x):
        # A real implementation will normalize the hidden features.
        # This placeholder preserves the tensor unchanged.
        return x
```

### 13.3 Dummy GPT model

```python
class DummyGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.tok_emb = nn.Embedding(
            cfg["vocab_size"],
            cfg["emb_dim"],
        )

        self.pos_emb = nn.Embedding(
            cfg["context_length"],
            cfg["emb_dim"],
        )

        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[
                DummyTransformerBlock(cfg)
                for _ in range(cfg["n_layers"])
            ]
        )

        self.final_norm = DummyLayerNorm(cfg["emb_dim"])

        self.out_head = nn.Linear(
            cfg["emb_dim"],
            cfg["vocab_size"],
            bias=False,
        )

    def forward(self, in_idx):
        # in_idx shape: (batch_size, sequence_length)
        batch_size, seq_len = in_idx.shape

        # Convert token IDs into dense token vectors.
        tok_embeds = self.tok_emb(in_idx)

        # Create position IDs on the same device as the input.
        position_ids = torch.arange(
            seq_len,
            device=in_idx.device,
        )

        # Look up one positional vector for every sequence position.
        pos_embeds = self.pos_emb(position_ids)

        # Add positional information to token representations.
        x = tok_embeds + pos_embeds

        # Apply dropout to the combined embeddings.
        x = self.drop_emb(x)

        # Pass through the stack of Transformer blocks.
        x = self.trf_blocks(x)

        # Apply the final normalization layer.
        x = self.final_norm(x)

        # Map every token representation to vocabulary-sized logits.
        logits = self.out_head(x)

        return logits
```

**Forward-pass summary:**

1. `in_idx` contains token IDs with shape `(B, T)`.
2. `self.tok_emb(in_idx)` produces token vectors with shape `(B, T, D)`.
3. `self.pos_emb(position_ids)` produces position vectors with shape `(T, D)`.
4. Broadcasting adds the position vectors to every sequence in the batch.
5. Dropout and the Transformer stack preserve `(B, T, D)`.
6. The output head maps the final dimension from `D` to `V`.
7. The returned logits have shape `(B, T, V)`.

### 13.4 Run a shape test

```python
# Two sequences, each containing four token IDs.
# These are example IDs, not the tokenization of a particular sentence.
input_ids = torch.tensor([
    [100, 200, 300, 400],
    [500, 600, 700, 800],
])

model = DummyGPTModel(GPT_CONFIG_124M)
logits = model(input_ids)

print("Input shape:", input_ids.shape)
print("Logits shape:", logits.shape)
```

Expected shapes:

```text
Input shape: torch.Size([2, 4])
Logits shape: torch.Size([2, 4, 50257])
```

Interpretation:

- `2` is the batch size: two input sequences.
- `4` is the sequence length: four tokens per sequence.
- `50257` is the vocabulary size: one logit for every vocabulary token at every sequence position.

The logits produced by this dummy architecture are not meaningful predictions because the Transformer blocks and normalization are placeholders and the model has not been trained.

## 14. Complete Tensor Shape Trace

For GPT-2 Small, let the input contain two sequences with four tokens each.

| Stage | Operation | Shape |
|---|---|---|
| Input | Token IDs | `(2, 4)` |
| Token embedding | Lookup 768 values per token | `(2, 4, 768)` |
| Positional embedding | Four position vectors | `(4, 768)` |
| Addition | Broadcast positions across batch | `(2, 4, 768)` |
| Embedding dropout | Shape unchanged | `(2, 4, 768)` |
| Transformer stack | 12 blocks; each preserves outer shape | `(2, 4, 768)` |
| Final normalization | Shape unchanged | `(2, 4, 768)` |
| Output head | Map 768 features to 50,257 vocabulary scores | `(2, 4, 50257)` |

General shape formulas:

$$
\text{Input IDs}: (B,T)
$$

$$
\text{Token embeddings}: (B,T,D)
$$

$$
\text{Position embeddings}: (T,D)
$$

$$
\text{Combined embeddings}: (B,T,D)
$$

$$
\text{Transformer output}: (B,T,D)
$$

$$
\text{Logits}: (B,T,V)
$$

The batch size and sequence length are preserved through the Transformer backbone. The final output head changes only the last dimension, from embedding dimension $D$ to vocabulary size $V$.

## 15. What Is Trainable at This Stage

The real GPT model contains many trainable parameters. These include the token embeddings, positional embeddings, attention projections, feed-forward layers, normalization parameters, and output projection.

At this stage, the dummy architecture only creates actual trainable layers for:

- Token embeddings.
- Positional embeddings.
- The output linear layer.

The placeholder Transformer blocks and placeholder normalization layer contain no trainable operations. Consequently, this dummy model is a structural skeleton, not a complete 124-million-parameter GPT-2 implementation.

During pre-training, the full implementation will use a loss based on next-token predictions. Backpropagation computes gradients for trainable parameters, and an optimizer updates them. This is how initially initialized weights become useful model parameters.

## 16. Common Misunderstandings and Implementation Notes

### Confusing attention heads with Transformer blocks

`n_heads` counts attention heads inside one Transformer block. `n_layers` counts how many Transformer blocks are stacked. They are not interchangeable.

### Assuming the model accepts raw text

The model shown here receives token IDs. Tokenization must happen before calling the model's `forward()` method.

### Confusing vocabulary size with embedding dimension

The vocabulary size is the number of token IDs, while the embedding dimension is the number of features in each token vector. In this configuration, they are 50,257 and 768 respectively.

### Giving positional embeddings the wrong shape

The positional embedding table has one row per supported position and one column per embedding feature. Its shape is `(context_length, emb_dim)`, not `(vocab_size, emb_dim)`.

### Forgetting the sequence-length limit

The positional embedding table has 1,024 rows. An input sequence longer than the configured context length cannot be looked up in this table without changing the model's positional handling.

### Calling logits probabilities

The output head returns logits. Apply softmax to obtain probabilities. This distinction matters when interpreting the values and implementing generation or loss calculations.

### Expecting the dummy model to generate meaningful text

The placeholder Transformer and normalization classes do not perform their real operations. The example demonstrates model organization and tensor shapes; it is not a trained language model.

### Confusing the final normalization with normalization inside each block

The architecture contains normalization operations inside Transformer blocks and a separate final normalization after all blocks. The final layer does not replace the internal ones.

## 17. Key Takeaways

- GPT takes token IDs as input; text tokenization occurs before the model forward pass.
- Token embeddings map each token ID to a learned vector.
- Positional embeddings provide a trainable representation of token positions.
- Token and positional embeddings are added, producing a tensor of shape `(B, T, D)`.
- Embedding dropout is applied without changing the tensor shape.
- GPT-2 Small stacks 12 Transformer blocks, each containing attention and additional neural-network components.
- A final normalization layer is applied after the Transformer stack.
- The output head maps each token representation from `D = 768` features to `V = 50,257` vocabulary scores.
- The resulting logits have shape `(B, T, V)`.
- Logits are unnormalized scores; softmax converts them into probabilities.
- The dummy architecture is a structural skeleton. The real Transformer operations and training process must be implemented before it behaves like GPT-2.

## 18. Glossary

| Term | Meaning |
|---|---|
| BPE | Byte-pair encoding, a subword tokenization method. |
| Token ID | Integer identifier assigned to a token by the tokenizer. |
| Vocabulary size | Number of token IDs represented by the tokenizer vocabulary. |
| Context length | Maximum number of tokens processed in one context window. |
| Token embedding | Trainable vector associated with a token ID. |
| Positional embedding | Trainable vector associated with a sequence position. |
| Embedding dimension | Number of features in each token representation. |
| Attention head | One attention computation operating within a multi-head attention layer. |
| Transformer block | A collection of attention, normalization, feed-forward, dropout, and shortcut operations. |
| Layer normalization | Operation that normalizes features within a hidden representation. |
| GELU | Nonlinear activation used in the feed-forward network described here. |
| Dropout | Regularization operation that randomly disables activations during training. |
| Shortcut connection | Path that adds an earlier representation to a later representation. |
| Output head | Final learned projection from hidden dimensions to vocabulary dimensions. |
| Logits | Raw, unnormalized scores for vocabulary tokens. |
| Softmax | Function that converts logits into a probability distribution. |
