# The Importance of Positional Embeddings



## 1. Learning objectives

By the end of this lecture, you should be able to:

1. Explain the difference between token embeddings and positional embeddings.
2. Explain why token embeddings alone do not tell a model where a token appears in a sequence.
3. Distinguish absolute positional embeddings from relative positional embeddings.
4. Understand why token and positional embeddings must have the same embedding dimension when they are added.
5. Create token and positional embedding layers with `torch.nn.Embedding`.
6. Track the tensor shapes from token IDs to final input embeddings.
7. Explain how PyTorch broadcasting adds the same positional vectors to every sequence in a batch.

## 2. Where positional embeddings fit in the LLM input pipeline

The lecture reviews the steps that happen before the input is passed to the language model.

```text
Raw text
   │
   ▼
Tokenization
   │
   ▼
Token IDs
   │
   ▼
Token embeddings
   │
   ├──────────────┐
   │              │
   │        Positional embeddings
   │              │
   └──────┬───────┘
          ▼
  Input embeddings
          │
          ▼
   LLM / Transformer
```

### Step 1: Tokenization

A tokenizer converts text into tokens. A token does not necessarily correspond to one complete word. Depending on the tokenizer, a token can represent a word, a subword, or a character-like unit.

The lecture mentions Byte Pair Encoding (BPE) as an example of a subword-based tokenizer used in GPT tokenization.

### Step 2: Convert tokens into token IDs

The tokenizer uses a vocabulary. Each token is associated with an integer ID.

For example, a simplified vocabulary might look like this:

| Token | Token ID |
|---|---:|
| `cat` | 5 |
| `sat` | 8 |
| `mat` | 12 |

These numbers are only illustrative. A token ID is an index used to look up a vector; the number itself is not a representation of the token's semantic meaning.

### Step 3: Convert token IDs into token embeddings

A token embedding layer maps each token ID to a vector in a higher-dimensional space.

The lecture uses the example of related words such as **dog** and **puppy**, and **cat** and **kitten**. The purpose of the learned embedding representation is to capture useful relationships between tokens. Directly treating token IDs as meaningful numerical inputs would not provide that representation.

For a vocabulary containing 50,257 tokens and an embedding dimension of 256, the token embedding matrix has the shape:

$$
50257 \times 256
$$

Each row stores the embedding vector for one token ID.

### The missing information: token order

Token embeddings represent token identity and learned semantic information, but the same token ID is mapped to the same embedding vector wherever it appears.

Consider these two sequences:

```text
Sequence A: the cat sat on the mat
Sequence B: on the mat the cat sat
```

The token `cat` has the same token ID in both sequences. Therefore, the token embedding lookup returns the same vector in both cases, even though `cat` appears at a different position.

The token embedding layer by itself does not encode the position of a token in the input sequence. Positional embeddings supply this additional information.

## 3. Why positional embeddings are needed

**Meaning:** Positional embeddings provide information about where a token occurs in a sequence.

**Real example:** In `the cat sat`, the word `cat` appears earlier than `sat`. In `sat the cat`, their order is different. The model needs information about token order to interpret the sequence.

**How it works in this lecture:** A position-specific vector is added to each token's embedding. The resulting input vector carries both token information and position information.

**Why it matters:** The order and relationships between tokens contribute to the meaning of a sentence. The lecture's central point is that a language model should receive positional information as well as token embeddings.

## 4. Two types of positional embeddings

The lecture introduces two broad types:

1. Absolute positional embeddings
2. Relative positional embeddings

### 4.1 Absolute positional embeddings

In absolute positional embeddings, each position in the input sequence has its own positional vector. That vector is added to the token embedding at that position.

Suppose the token embedding for `cat` is represented by $X$.

- In one sequence, `cat` appears at position 2, whose positional vector is $P_2$.
- In another sequence, `cat` appears at position 5, whose positional vector is $P_5$.

The resulting vectors are different because each position has its own positional vector:

**At position 2:**

$$
\mathbf{E}_2 = \mathbf{X} + \mathbf{P}_2
$$

**At position 5:**

$$
\mathbf{E}_5 = \mathbf{X} + \mathbf{P}_5
$$

Here, $\mathbf{E}$ represents the final input embedding, $\mathbf{X}$ is the token embedding for `cat`, and $\mathbf{P}_2$ / $\mathbf{P}_5$ are the positional embeddings for positions 2 and 5.

Although the token embedding $X$ is the same, the final vectors differ because the positional vectors differ.

#### Small illustrative example

Assume three-dimensional embeddings. The numbers below are deliberately simple examples, not actual trained values.

| Position | Token embedding | Positional embedding | Final input embedding |
|---|---|---|---|
| 1 | `[0.2, 0.4, 0.1]` | `[1.1, 1.2, 1.3]` | `[1.3, 1.6, 1.4]` |
| 2 | `[0.2, 0.4, 0.1]` | `[2.1, 2.2, 2.3]` | `[2.3, 2.6, 2.4]` |

The same token embedding is combined with a different positional vector at each position.

#### Why must the dimensions match?

The lecture emphasizes that token and positional vectors must have the same dimension because they are added element by element.

For example:

- Token embedding: 256 dimensions
- Positional embedding: 256 dimensions
- Result: 256 dimensions

A 256-dimensional vector cannot be directly added element by element to a 128-dimensional vector. Therefore, the positional embedding dimension must match the token embedding dimension in this additive approach.

### 4.2 Relative positional embeddings

Relative positional embeddings focus on the distance or relationship between tokens rather than only their exact absolute positions.

For example, the model can represent that one token is immediately before another token, or that two tokens are several positions apart.

The lecture highlights these ideas:

- The emphasis is on how far apart tokens are.
- Relative position can be useful when sequences have different lengths.
- It can be helpful for long sequences, where relationships between tokens may matter more than their exact absolute indices.

The lecture contrasts this with absolute positional embeddings, where each sequence position has its own positional vector.

### 4.3 Absolute vs. relative positional embeddings

| Aspect | Absolute positional embeddings | Relative positional embeddings |
|---|---|---|
| Main information | Exact position in the sequence | Distance or relationship between tokens |
| Basic idea | Give each position its own vector | Represent how tokens are positioned relative to one another |
| Sequence length discussion in the lecture | A learned table has a defined set of positions | The lecture describes better generalization to varying sequence lengths |
| Example use discussed | Sequence generation; GPT and the original Transformer are described as using absolute positional information | Long sequences and repeated phrases in different parts of a sequence |

**Important:** This table summarizes how the lecturer explains the two approaches. It is not intended as a complete comparison of every positional-encoding method used in modern language models.

## 5. Positional embeddings in the Transformer and GPT examples

The lecture discusses two implementation ideas:

### Original Transformer paper

The lecturer refers to the paper *Attention Is All You Need*. The lecture says that the original Transformer used absolute positional encoding and describes its positional values as being generated using sinusoidal and cosine formulas.

The lecture's explanation for adding positional information is that the Transformer architecture, as discussed there, needs sequence-order information to be injected into the token representations.

### GPT example described in the lecture

The lecturer describes GPT positional embeddings as absolute positional embeddings whose vector values are optimized during training, rather than values generated by the sinusoidal formula discussed for the original Transformer.

The lecture also emphasizes that token embeddings and positional embeddings are both initialized and then optimized during model training.

> **Scope note:** These are the distinctions presented in this lecture. The video does not derive the sinusoidal equations or provide a broader survey of positional methods.

## 6. Hands-on implementation: token embeddings + positional embeddings

The practical section uses a small setup inspired by GPT-2 dimensions so that the tensor operations are easier to understand.

### 6.1 Configuration used in the lecture

| Parameter | Value | Meaning |
|---|---:|---|
| Vocabulary size | `50257` | Number of token IDs in the GPT-2 vocabulary used in the example |
| Embedding dimension | `256` | Number of values in each token or positional vector |
| Batch size | `8` | Number of input sequences processed together |
| Context length | `4` | Maximum number of tokens in each input sequence in this example |
| Stride | `4` | Step used to move between input chunks in the described data-loader setup |
| Shuffle | `False` | The described data loader does not shuffle the samples |

The lecturer notes that 256 is a smaller illustrative embedding size than the dimensions used by the GPT-2 model configurations discussed in the video. The purpose is to make the tensor dimensions manageable while demonstrating the same operations.

### 6.2 What does the batch look like?

A batch contains eight input sequences. Each sequence contains four token IDs.

Therefore, the input token-ID tensor has the shape:

$$
(8, 4)
$$

Visual view:

```text
                 4 token IDs per sequence
              ┌────┬────┬────┬────┐
Sequence 1    │ ID │ ID │ ID │ ID │
Sequence 2    │ ID │ ID │ ID │ ID │
Sequence 3    │ ID │ ID │ ID │ ID │
Sequence 4    │ ID │ ID │ ID │ ID │
Sequence 5    │ ID │ ID │ ID │ ID │
Sequence 6    │ ID │ ID │ ID │ ID │
Sequence 7    │ ID │ ID │ ID │ ID │
Sequence 8    │ ID │ ID │ ID │ ID │
              └────┴────┴────┴────┘
                  8 sequences

Tensor shape: (8, 4)
```

Each row is one sequence. Each column is one position within that sequence.

### 6.3 Create the token embedding layer

The token embedding layer is a lookup table:

- It has one row for each token ID in the vocabulary.
- Each row contains a vector of length 256.

Its shape is:

$$
(50257, 256)
$$

PyTorch provides `torch.nn.Embedding` for this operation.

```python
import torch
import torch.nn as nn

vocab_size = 50257
embedding_dim = 256

# One 256-dimensional vector for every token ID.
token_embedding_layer = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim
)
```

**How the lookup works:** When the layer receives a token ID, it selects the corresponding row from its embedding matrix and returns that row's vector.

### 6.4 Convert token IDs into token embeddings

Suppose the data loader returns a batch of input IDs with shape `(8, 4)`.

```python
# Example input IDs to demonstrate the tensor dimensions.
# In the actual lecture workflow, these come from the data loader.
input_ids = torch.randint(
    low=0,
    high=vocab_size,
    size=(8, 4)
)

# Look up a 256-dimensional vector for every token ID.
token_embeddings = token_embedding_layer(input_ids)

print(input_ids.shape)
print(token_embeddings.shape)
```

Expected shapes:

```text
torch.Size([8, 4])
torch.Size([8, 4, 256])
```

Why does the output have three dimensions?

- `8`: eight sequences in the batch.
- `4`: four token positions in each sequence.
- `256`: each token is represented by a 256-dimensional vector.

There are `8 × 4 = 32` token IDs in the batch. Each one is replaced by a vector containing 256 values.

### 6.5 Create the positional embedding layer

The positional embedding layer does not need one row for every vocabulary token. It needs one row for every position the model can receive in the current context window.

The context length in this example is four. Therefore, the positional embedding table has:

- 4 rows: positions 0, 1, 2, and 3 (zero-based indexing in the code).
- 256 columns: one value for each embedding dimension.

Its shape is:

$$
(4, 256)
$$

```python
context_length = 4

# One 256-dimensional vector for each position in the context window.
position_embedding_layer = nn.Embedding(
    num_embeddings=context_length,
    embedding_dim=embedding_dim
)
```

### 6.6 Create position IDs and look up positional vectors

The lecture uses `torch.arange` to create the position IDs.

```python
# Create position IDs: tensor([0, 1, 2, 3])
position_ids = torch.arange(context_length)

# Look up the positional vector for each position.
position_embeddings = position_embedding_layer(position_ids)

print(position_ids)
print(position_embeddings.shape)
```

Expected shapes:

```text
tensor([0, 1, 2, 3])
torch.Size([4, 256])
```

The result contains four positional vectors, each with 256 dimensions.

### 6.7 Add token embeddings and positional embeddings

We now have two tensors:

```text
Token embeddings:       (8, 4, 256)
Positional embeddings:  (4, 256)
```

The final step is to add them:

```python
input_embeddings = token_embeddings + position_embeddings

print(input_embeddings.shape)
```

Expected output:

```text
torch.Size([8, 4, 256])
```

The resulting `input_embeddings` contain token information plus positional information. These are the input embeddings passed on to the language model in the lecture's pipeline.

## 7. Understanding broadcasting

A common question is:

> How can PyTorch add a tensor of shape `(8, 4, 256)` to a tensor of shape `(4, 256)`?

PyTorch uses **broadcasting**. In this operation, the positional vectors are applied at the matching positions in every sequence of the batch.

Conceptually, the positional tensor is treated as if it were repeated across the batch dimension:

```text
Token embeddings:       (8, 4, 256)

Positional embeddings:     (4, 256)
                           │
                           │ broadcast over 8 sequences
                           ▼
Broadcasted positions:  (8, 4, 256)

Addition:
(8, 4, 256) + (8, 4, 256)
             │
             ▼
Input embeddings:       (8, 4, 256)
```

The same four positional vectors are added to every sequence in the batch:

- Position 0's vector is added to the token at position 0 in each sequence.
- Position 1's vector is added to the token at position 1 in each sequence.
- Position 2's vector is added to the token at position 2 in each sequence.
- Position 3's vector is added to the token at position 3 in each sequence.

The positional vectors are shared across the eight sequences because each sequence uses the same position indices within the context window.

## 8. A compact end-to-end PyTorch example

The following example brings the narrated steps together. It reconstructs the implementation described in the transcript; it is not a verbatim copy of the speaker's notebook code.

```python
import torch
import torch.nn as nn

# --------------------------------------------------
# 1. Configuration from the lecture's demonstration
# --------------------------------------------------
vocab_size = 50257
embedding_dim = 256
batch_size = 8
context_length = 4

# --------------------------------------------------
# 2. Create the token embedding lookup table
# Shape: (50257, 256)
# --------------------------------------------------
token_embedding_layer = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=embedding_dim
)

# --------------------------------------------------
# 3. Create the positional embedding lookup table
# Shape: (4, 256)
# --------------------------------------------------
position_embedding_layer = nn.Embedding(
    num_embeddings=context_length,
    embedding_dim=embedding_dim
)

# --------------------------------------------------
# 4. Example batch of token IDs
# Shape: (8, 4)
# Replace this with the input batch from your DataLoader.
# --------------------------------------------------
input_ids = torch.randint(
    low=0,
    high=vocab_size,
    size=(batch_size, context_length)
)

# --------------------------------------------------
# 5. Convert token IDs to token embeddings
# Shape: (8, 4, 256)
# --------------------------------------------------
token_embeddings = token_embedding_layer(input_ids)

# --------------------------------------------------
# 6. Create the position IDs: [0, 1, 2, 3]
# Shape: (4,)
# --------------------------------------------------
position_ids = torch.arange(context_length)

# --------------------------------------------------
# 7. Convert position IDs to positional embeddings
# Shape: (4, 256)
# --------------------------------------------------
position_embeddings = position_embedding_layer(position_ids)

# --------------------------------------------------
# 8. Add positional information to token embeddings
# Broadcasting applies the same position vectors
# to each of the 8 sequences in the batch.
# Final shape: (8, 4, 256)
# --------------------------------------------------
input_embeddings = token_embeddings + position_embeddings

print("Input IDs:            ", input_ids.shape)
print("Token embeddings:     ", token_embeddings.shape)
print("Position IDs:         ", position_ids.shape)
print("Position embeddings:  ", position_embeddings.shape)
print("Input embeddings:     ", input_embeddings.shape)
```

Expected shape output:

```text
Input IDs:             torch.Size([8, 4])
Token embeddings:      torch.Size([8, 4, 256])
Position IDs:          torch.Size([4])
Position embeddings:   torch.Size([4, 256])
Input embeddings:      torch.Size([8, 4, 256])
```

### Using a batch from a DataLoader

In the lecture, the input IDs are produced by a data loader. The described example uses a batch size of 8, a context length of 4, a stride of 4, and `shuffle=False`.

Once the data loader has returned `input_ids`, the embedding operations are the same:

```python
# Example: retrieve one batch from an already-created DataLoader.
input_ids, targets = next(iter(train_loader))

# Convert token IDs into vectors.
token_embeddings = token_embedding_layer(input_ids)

# Create positions for the sequence length in this batch.
position_ids = torch.arange(input_ids.size(1), device=input_ids.device)
position_embeddings = position_embedding_layer(position_ids)

# Add positional information to every sequence in the batch.
input_embeddings = token_embeddings + position_embeddings
```

This assumes that `train_loader` has already been created and that its input batch contains integer token IDs with a sequence length supported by `position_embedding_layer`.

## 9. Understanding every tensor dimension

This is the most important numerical part of the lecture.

| Tensor | Shape | Why? |
|---|---|---|
| Token embedding table | `(50257, 256)` | 50,257 token IDs; 256 values per token vector |
| Input IDs | `(8, 4)` | 8 sequences; 4 token IDs per sequence |
| Token embeddings | `(8, 4, 256)` | Each of the 8 × 4 token IDs becomes a 256-dimensional vector |
| Position IDs | `(4,)` | One ID for each of the 4 positions |
| Positional embedding table | `(4, 256)` | 4 possible positions; 256 values per position vector |
| Positional embeddings selected | `(4, 256)` | One vector for each position in the input sequence |
| Final input embeddings | `(8, 4, 256)` | Token and positional vectors are added at each position |

Remember the pattern:

```text
(batch size, context length, embedding dimension)
         8       ×       4       ×       256
```

- **8** tells us how many sequences are processed together.
- **4** tells us how many token positions are in each sequence.
- **256** tells us how many values represent each token at each position.

## 10. What happens to the embedding values during training?

The lecture explains that `torch.nn.Embedding` initializes embedding matrices with values. At the beginning, the values are not yet the final learned representations.

During LLM training, the model optimizes:

1. The token embedding values.
2. The positional embedding values.

The lecture describes this optimization as part of the model's training process. The code in this lesson demonstrates how to create and combine the embeddings; it does not train a complete language model.

## 11. Common points of confusion

### Confusion 1: Are token IDs the same as token embeddings?

No. A token ID is an integer index. A token embedding is a vector retrieved from the embedding table using that index.

### Confusion 2: Does the token embedding tell us the token's position?

Not in the setup explained in this lecture. The same token ID maps to the same token vector, regardless of where it occurs. Positional information is added separately.

### Confusion 3: Why are there only four positional vectors for eight sequences?

Because all eight sequences use the same four position indices. The same set of four positional vectors is reused for each sequence in the batch.

### Confusion 4: Why is the positional embedding table `(4, 256)` instead of `(50257, 256)`?

The token embedding table has one row per vocabulary token. The positional embedding table has one row per position in the context window. In this example, the context length is four.

### Confusion 5: Why must the embedding dimensions match?

The token and positional vectors are added element by element. Both vectors therefore need the same embedding dimension: 256 in this example.

### Confusion 6: Why does the output remain `(8, 4, 256)` after addition?

Broadcasting applies the `(4, 256)` positional tensor across the batch dimension. The resulting sum has the same shape as the token embeddings: `(8, 4, 256)`.

### Confusion 7: Are the example embedding numbers meaningful?

The small decimal values in the lecture's diagrams are illustrative. The actual embedding values are initialized by the embedding layer and optimized during training.

## 12. Key takeaways

- Tokenization converts raw text into tokens, and tokens are mapped to token IDs.
- Token embeddings convert token IDs into vectors that can carry learned token information.
- Token embeddings alone do not tell the model the position of a token in the sequence.
- Positional embeddings add information about token positions.
- Absolute positional embeddings represent exact positions; relative positional embeddings represent relationships or distances between tokens.
- In the additive absolute-position method shown in the coding section, token and positional embeddings must have the same dimension.
- `torch.nn.Embedding` creates a lookup table for token IDs or position IDs.
- `torch.arange(context_length)` creates position IDs for the context window.
- Broadcasting lets a `(context_length, embedding_dim)` positional tensor be added to every sequence in a batch.
- The lecture's final input shape is `(8, 4, 256)`.
- Token and positional embedding values are optimized during training.

## 13. Quick revision questions

Try to answer these without looking at the notes.

1. What information does a token embedding represent?
2. Why can the same token embedding be insufficient when a token appears at different positions?
3. What is the key difference between absolute and relative positional embeddings?
4. Why must the token and positional embedding dimensions match in this additive implementation?
5. What does `nn.Embedding(50257, 256)` represent?
6. Why is the positional embedding table `(4, 256)` in the lecture's example?
7. What does `torch.arange(4)` return?
8. Why does a batch of input IDs with shape `(8, 4)` become token embeddings with shape `(8, 4, 256)`?
9. How does broadcasting allow `(8, 4, 256)` and `(4, 256)` to be added?
10. What does the final `(8, 4, 256)` tensor represent?

### Answers for self-check

1. A learned vector representation for a token ID.
2. The same token ID maps to the same token vector, so the vector alone does not identify where the token occurs.
3. Absolute methods represent exact sequence positions; relative methods represent distances or relationships between tokens.
4. The vectors are added element by element, which requires matching dimensions.
5. A lookup table with 50,257 rows and a 256-dimensional vector for each token ID.
6. The example context length is four, and each positional vector has 256 dimensions.
7. A tensor containing the position IDs `0, 1, 2, 3`.
8. Each of the 8 × 4 token IDs is replaced with a 256-dimensional vector.
9. The positional tensor is broadcast across the batch dimension and added at the matching sequence positions.
10. The final input embeddings: token embeddings combined with positional embeddings.


## Final mental model

Think of each token's final input vector as the combination of two pieces of information:

```text
Token embedding       = What token is this?
Positional embedding  = Where is this token?
                      ────────────────────────
Input embedding       = Token information + position information
```

For the implementation in this lecture:

$$
\boxed{\text{Input embeddings} = \text{Token embeddings} + \text{Positional embeddings}}
$$

The final tensor has the shape:

$$
\boxed{(8, 4, 256)}
$$

