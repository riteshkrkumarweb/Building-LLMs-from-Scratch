# Lecture 12 — The Entire Data Preprocessing Pipeline of Large Language Models (LLMs)

## Table of Contents

1. [Why LLMs Need a Data Preprocessing Pipeline](#1-why-llms-need-a-data-preprocessing-pipeline)
2. [The Four Main Stages](#2-the-four-main-stages)
3. [Tokenization](#3-tokenization)
   - [Word-based tokenization from scratch](#31-word-based-tokenization-from-scratch)
   - [Building a vocabulary and token IDs](#32-building-a-vocabulary-and-token-ids)
   - [Creating an encode/decode tokenizer](#33-creating-an-encodedecode-tokenizer)
   - [Out-of-vocabulary words and special tokens](#34-out-of-vocabulary-words-and-special-tokens)
   - [Word vs character vs subword tokenization](#35-word-vs-character-vs-subword-tokenization)
4. [Byte Pair Encoding (BPE)](#4-byte-pair-encoding-bpe)
5. [Using `tiktoken`](#5-using-tiktoken)
6. [Creating Training Examples: Context Length and Sliding Windows](#6-creating-training-examples-context-length-and-sliding-windows)
7. [Stride](#7-stride)
8. [PyTorch Dataset and DataLoader](#8-pytorch-dataset-and-dataloader)
9. [Why Token IDs Are Not Enough](#9-why-token-ids-are-not-enough)
10. [Token Embeddings](#10-token-embeddings)
11. [Positional Embeddings](#11-positional-embeddings)
12. [Final Input Embeddings](#12-final-input-embeddings)
13. [Complete Pipeline Recap](#13-complete-pipeline-recap)
14. [Important Terms](#14-important-terms)
15. [Revision Questions](#15-revision-questions)

---

## 1. Why LLMs Need a Data Preprocessing Pipeline

Large Language Models work with numerical representations, not raw documents in their original form. A PDF, book, paragraph, or large text file cannot simply be passed directly into the model as-is.

The text must first be transformed into a representation that the model can process.

**Data preprocessing** is the procedure of preparing raw text before it is supplied to an LLM.

Examples of raw data include:

- Books
- Articles
- PDFs and documents
- Paragraphs and sentences
- Other text sources

The lecture emphasizes that preprocessing is a fundamental part of building a strongly performing LLM. The model's training data must be converted into suitable numerical inputs.

For the practical demonstration, the lecture uses a book called *The Verdict* (1908). The example is intentionally small so that the process can be understood without requiring large hardware resources. The same ideas can be scaled to much larger collections of books and articles.

---

## 2. The Four Main Stages

The lecture introduces four stages in the data preparation pipeline:

1. **Tokenization:** Split text into tokens and convert tokens into token IDs.
2. **Token embeddings:** Convert token IDs into dense vectors.
3. **Positional embeddings:** Add information about where each token occurs in the sequence.
4. **Input embeddings:** Add token embeddings and positional embeddings.

The final input embeddings are supplied to the LLM.

```text
Raw text
   |
   v
Tokenization
   |
   v
Tokens
   |
   v
Token IDs
   |
   v
Token Embeddings ---------+
                          |
                          +--> Input Embeddings --> LLM
                          |
Positional Embeddings ----+
```

The lecture's broader LLM development stages are:

- Building the basics of an LLM
- Pre-training
- Fine-tuning

This lecture belongs to the first stage, specifically data preparation and sampling.

---

## 3. Tokenization

**Tokenization** means breaking text into smaller units called tokens.

Depending on the tokenizer, a token can be:

- A complete word
- A subword
- A character
- A punctuation mark or other symbol

For intuition, the lecture first implements a simple word-based tokenizer. It then explains why modern GPT-style models use subword tokenization.

### 3.1 Word-based tokenization from scratch

The demonstration begins by reading the book into Python.

```python
with open("the-verdict.txt", "r", encoding="utf-8") as file:
    raw_text = file.read()

print("Total characters:", len(raw_text))
print(raw_text[:100])
```

In the lecture's example, the text contains **20,479 characters**.

The first 100 characters are printed to confirm that the file has been read correctly.

#### First attempt: split on whitespace

Python's regular-expression library (`re`) can split text wherever whitespace occurs.

```python
import re

sample = "Hello, world. This is a test."

tokens = re.split(r"\s+", sample)
print(tokens)
```

This separates words at spaces, but punctuation remains attached to words. For example, `Hello,` and `world.` are each single tokens.

That is not ideal for the tokenizer being built in the lecture. The aim is to make punctuation separate tokens as well.

#### Improved splitting: separate punctuation

The lecture uses a regular expression that splits on whitespace and selected punctuation characters.

```python
import re

sample = "Hello, world. This is a test."

tokens = re.split(r'([,.:;?_!"()\']|--|\s)', sample)
tokens = [item.strip() for item in tokens if item.strip()]

print(tokens)
```

The important ideas are:

- The punctuation characters are included as separate split points.
- `--` is treated as a separate token.
- Whitespace is also a split point.
- `strip()` removes whitespace around each item.
- The list comprehension removes empty strings.

The resulting tokens look conceptually like:

```python
["Hello", ",", "world", ".", "This", "is", "a", "test", "."]
```

The exact output depends on the input text and the regular expression.

#### Apply the same preprocessing to the complete book

```python
preprocessed = re.split(
    r'([,.:;?_!"()\']|--|\s)',
    raw_text
)

preprocessed = [
    item.strip()
    for item in preprocessed
    if item.strip()
]

print(preprocessed[:30])
print("Total tokens:", len(preprocessed))
```

The lecture reports **4,690 tokens** for this particular preprocessing example.

At this point, `preprocessed` is a list of text tokens. It is not yet a numerical representation.

> **Important:** The number 4,690 is specific to the lecture's sample book and splitting rule. A different text or tokenizer will produce a different count.

### 3.2 Building a vocabulary and token IDs

Neural networks operate on numerical data. Therefore, each token must be mapped to an integer.

A **vocabulary** is a mapping between each unique token and a unique integer called a **token ID**.

The lecture's procedure is:

1. Take all tokens.
2. Remove duplicates.
3. Sort the unique tokens.
4. Assign an integer ID to each token.

Example:

```text
Tokens:
["the", "quick", "brown", "fox", "the", "dog"]

Unique tokens:
{"the", "quick", "brown", "fox", "dog"}

Sorted vocabulary:
["brown", "dog", "fox", "quick", "the"]
```

The IDs could then be:

| Token | Token ID |
|---|---:|
| brown | 0 |
| dog | 1 |
| fox | 2 |
| quick | 3 |
| the | 4 |

Python implementation:

```python
all_words = sorted(set(preprocessed))

vocab = {
    token: integer
    for integer, token in enumerate(all_words)
}

print("Vocabulary size:", len(vocab))
print(list(vocab.items())[:50])
```

In the lecture's example, the initial vocabulary contains **1,130 unique tokens**.

#### Why use `set()`?

A set removes duplicate values.

For example:

```python
words = ["cat", "dog", "cat", "bird"]

unique_words = set(words)

print(unique_words)
```

The repeated occurrence of `"cat"` is removed. The vocabulary needs one entry for each unique token, not one entry for every occurrence.

#### Why use `sorted()`?

Sorting creates a consistent order before IDs are assigned. The exact integer values depend on this ordering.

#### Why use `enumerate()`?

`enumerate()` provides an index along with each item.

```python
words = ["apple", "banana", "cat"]

for index, word in enumerate(words):
    print(index, word)
```

Conceptually:

```text
0 apple
1 banana
2 cat
```

This makes it convenient to create the token-to-ID dictionary.

### 3.3 Creating an encode/decode tokenizer

The lecture next wraps the vocabulary operations inside a Python class.

A tokenizer needs two main operations:

- **Encode:** Text → tokens → token IDs
- **Decode:** Token IDs → tokens → reconstructed text

A simple implementation following the lecture's approach:

```python
import re

class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {
            integer: token
            for token, integer in vocab.items()
        }

    def encode(self, text):
        preprocessed = re.split(
            r'([,.:;?_!"()\']|--|\s)',
            text
        )

        preprocessed = [
            item.strip()
            for item in preprocessed
            if item.strip()
        ]

        ids = [
            self.str_to_int[token]
            for token in preprocessed
        ]

        return ids

    def decode(self, ids):
        text = " ".join(
            self.int_to_str[token_id]
            for token_id in ids
        )

        # Remove spaces before punctuation.
        text = re.sub(r'\s+([,.!?;:])', r'\1', text)

        return text
```

Usage:

```python
tokenizer = SimpleTokenizerV1(vocab)

sample_text = (
    "It's the last he painted, you know "
    "Mrs. Gisburn said with pardonable pride."
)

encoded = tokenizer.encode(sample_text)
print(encoded)

decoded = tokenizer.decode(encoded)
print(decoded)
```

The lecture demonstrates that encoding a sentence and then decoding its IDs can reconstruct the text.

#### Why maintain two dictionaries?

`str_to_int` supports encoding:

```text
"word" → 42
```

`int_to_str` supports decoding:

```text
42 → "word"
```

The second dictionary is the reverse mapping of the first.

### 3.4 Out-of-vocabulary words and special tokens

The simple word-based tokenizer has an important limitation.

Suppose the vocabulary was built from *The Verdict*, but the tokenizer receives:

```text
Hello, do you like tea?
```

If `"Hello"` was not present in the original book, it will not exist in the vocabulary. Looking it up directly raises a `KeyError`.

This is called the **out-of-vocabulary (OOV) problem**.

#### Add an unknown token

One simple solution is to add a special token such as:

```text
<|unk|>
```

When the tokenizer encounters a token that is not in the vocabulary, it maps that token to `<|unk|>`.

#### Add an end-of-text token

The lecture also introduces:

```text
<|endoftext|>
```

This marker is used to indicate the boundary between separate text documents or sources.

For example:

```text
Document 1 <|endoftext|> Document 2 <|endoftext|> Document 3
```

The lecture describes this as a way to signal that one text source has ended before another begins.

#### Extend the vocabulary

```python
all_tokens = sorted(set(preprocessed))

all_tokens.extend(["<|endoftext|>", "<|unk|>"])

vocab = {
    token: integer
    for integer, token in enumerate(all_tokens)
}

print("Vocabulary size:", len(vocab))
```

The lecture's vocabulary increases from **1,130** to **1,132** entries.

#### Version 2 tokenizer

```python
class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {
            integer: token
            for token, integer in vocab.items()
        }

    def encode(self, text):
        preprocessed = re.split(
            r'([,.:;?_!"()\']|--|\s)',
            text
        )

        preprocessed = [
            item.strip()
            for item in preprocessed
            if item.strip()
        ]

        # Replace tokens missing from the vocabulary.
        preprocessed = [
            token if token in self.str_to_int else "<|unk|>"
            for token in preprocessed
        ]

        ids = [
            self.str_to_int[token]
            for token in preprocessed
        ]

        return ids

    def decode(self, ids):
        text = " ".join(
            self.int_to_str[token_id]
            for token_id in ids
        )

        text = re.sub(r'\s+([,.!?;:])', r'\1', text)

        return text
```

Now an unseen word does not cause a lookup error. It is represented by the unknown token ID.

**Limitation:** Decoding cannot recover the original spelling of an unknown word. It can only return `<|unk|>` because the original word was replaced during encoding.

#### Other special tokens mentioned

The lecture notes that different models may use other special tokens, including:

- Beginning-of-sequence (BOS)
- End-of-sequence (EOS)
- Padding (PAD)

The lecture specifically says that the GPT tokenizer being discussed uses an end-of-text token but does not use an unknown token in the same way as the simple tokenizer.

### 3.5 Word vs character vs subword tokenization

The lecture compares three approaches.

#### A. Word-based tokenization

Each complete word is a token, with punctuation often treated as its own token.

Example:

```text
"boys are playing"

["boys", "are", "playing"]
```

**Advantages**

- Tokens are easy for humans to interpret.
- A common word can be represented by one token.

**Disadvantages**

1. **OOV problem:** A new or unseen word may not be in the vocabulary.
2. **Large vocabulary:** A language contains many distinct words and word forms.
3. **Related forms are separate:** `boy` and `boys` receive different IDs, so the tokenizer itself does not represent their shared root.

The lecture mentions an estimate of roughly 600,000 to 1 million English words to illustrate why a word-level vocabulary can become very large. Treat this as the lecture's illustrative estimate, not a precise count.

#### B. Character-based tokenization

Each individual character becomes a token.

Example:

```text
"hobby"

["h", "o", "b", "b", "y"]
```

**Advantages**

- Vocabulary is small compared with word-based tokenization.
- It can represent unseen words using known characters, avoiding the ordinary word-level OOV problem.

**Disadvantages**

1. Word-level meaning is not directly preserved as a token.
2. The sequence becomes much longer.
3. A word such as `hobby` becomes five tokens instead of one.

Longer token sequences require the model to process more positions.

#### C. Subword-based tokenization

Subword tokenization aims to combine useful properties of word-based and character-based approaches.

The lecture describes two general ideas:

- Frequently occurring words can remain whole tokens.
- Rare words can be split into smaller subword units.

Example:

```text
boy  → ["boy"]
boys → ["boy", "s"]
```

The shared part `boy` is reused, while `s` represents the additional suffix.

This helps represent related word forms using common subword units. A subword tokenizer can contain complete words, subwords, and individual characters.

| Approach | Main advantage | Main limitation |
|---|---|---|
| Word-based | Whole words are easy to represent | Large vocabulary and OOV words |
| Character-based | Small vocabulary and flexible coverage | Long sequences; word units are broken apart |
| Subword-based | Balances vocabulary size and reusable word parts | Requires a tokenization algorithm and learned vocabulary |

The lecture identifies **Byte Pair Encoding (BPE)** as the subword algorithm used in the GPT tokenizer example.

---

## 4. Byte Pair Encoding (BPE)

Byte Pair Encoding was originally developed as a data compression algorithm. The lecture introduces its central idea: repeatedly find the most frequent adjacent pair and merge it into a new unit.

### 4.1 A simple compression illustration

The lecture gives a simplified sequence containing repeated pairs.

The procedure is:

1. Count adjacent pairs.
2. Find the pair that occurs most frequently.
3. Replace that pair with a new symbol that does not already occur.
4. Repeat with the updated sequence.

For example, if `AA` is the most frequent pair, merge it into a new symbol such as `Z`. Then find the next most frequent pair and merge it.

This repeated merging reduces the representation length in the compression illustration.

### 4.2 Applying the idea to subword tokenization

For a tokenizer, the goal is to build a vocabulary of useful subword units.

The lecture uses the words:

- `old` — frequency 7
- `older` — frequency 3
- `finest` — frequency 9
- `lowest` — frequency 4

The words are initially split into characters. A word-ending marker is also appended so that word boundaries can be represented.

The algorithm then:

1. Counts adjacent character pairs across the frequency-weighted words.
2. Finds the most frequent pair.
3. Merges that pair into a new token.
4. Repeats the process.

The lecture's example identifies `e` + `s` as a frequent pair because it occurs in `finest` and `lowest`:

\[
9 + 4 = 13
\]

So `e` and `s` are merged into `es`.

In a later iteration, the merged token can combine with another adjacent unit, producing a larger subword such as `est`.

The lecture also demonstrates merging `o` + `l` into `ol`, and then merging `ol` + `d` into `old`.

### 4.3 Why BPE creates useful subwords

After repeated merges, the vocabulary can contain:

- Individual characters
- Common character combinations
- Frequently occurring subwords
- Complete common words

For example, `old` can be a token, while `older` can be represented as:

```text
old + e + r
```

This shares the root `old` rather than requiring unrelated whole-word entries for `old` and `older`.

The lecture explains that merging stops when a configured maximum vocabulary size or a maximum number of merge iterations is reached.

### 4.4 Why the lecture prefers BPE

The lecture gives three main benefits:

1. **Controlled vocabulary size:** It avoids needing a separate token for every possible word.
2. **Reusable word parts:** Related forms can share common subword tokens.
3. **Handling unseen words:** New words can often be represented as combinations of known subwords or characters rather than requiring a dedicated unknown token.

The lecture reports a GPT-2 vocabulary size of approximately **50,000 tokens** as an illustration.

> **Terminology note:** BPE is a subword-tokenization method in this lecture's LLM context. The original compression intuition and the tokenizer's learned merge rules are related, but tokenization is being used to produce reusable token units, not simply to compress a file.

---

## 5. Using `tiktoken`

Instead of implementing a production tokenizer from scratch, the lecture uses OpenAI's `tiktoken` Python library.

Install it:

```bash
pip install tiktoken
```

Create a GPT-2 tokenizer:

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")
```

The tokenizer provides the same two important operations:

- `encode()`
- `decode()`

Example:

```python
text = "Hello, do you like tea?"

token_ids = tokenizer.encode(text)
print(token_ids)

decoded_text = tokenizer.decode(token_ids)
print(decoded_text)
```

The lecture also tests a phrase containing an unfamiliar or unusual word. The BPE tokenizer can break such text into smaller known subword or character-level units, so the encoding operation can still work.

This is different from the simple word-based tokenizer, which fails if a whole word is missing from its vocabulary.

### Encoding and decoding

```python
encoded = tokenizer.encode(
    "Hello, do you like tea?"
)

decoded = tokenizer.decode(encoded)

print(encoded)
print(decoded)
```

The intended round trip is:

```text
Text → token IDs → reconstructed text
```

### Encodings mentioned in the lecture

The lecture explores GPT-2 and encodings associated with later GPT models, noting that vocabulary sizes can differ between encodings.

Do not assume that every GPT model uses the same tokenizer or vocabulary. The encoding name must match the model/tokenizer being used.

---

## 6. Creating Training Examples: Context Length and Sliding Windows

After tokenization, the entire book is encoded into token IDs.

The lecture's BPE-tokenized example contains **5,145 token IDs**.

The next task is to turn this long sequence into input-target pairs for next-token prediction.

### 6.1 What is context length?

**Context length** is the number of tokens provided to the model as the current input context.

For example, if:

```text
Context length = 4
```

then an input example contains four token IDs.

The model is trained to predict the next token at each position.

Suppose the token sequence is:

```text
A B C D E F
```

With a context length of 4, the first training example can be:

```text
Input X:  A B C D
Target y: B C D E
```

The target is the input shifted one position to the left.

This creates multiple next-token prediction tasks from one input sequence:

| Input position | Input token | Target token |
|---:|---|---|
| 1 | A | B |
| 2 | B | C |
| 3 | C | D |
| 4 | D | E |

The model learns to predict the next token based on the tokens available up to that position.

### 6.2 Why shift the target?

The training objective in the lecture is next-token prediction.

The model receives a sequence and learns to predict what comes next. Therefore, the target sequence is shifted by one token relative to the input sequence.

For example:

```text
Input:  [10, 20, 30, 40]
Target: [20, 30, 40, 50]
```

The target for each position is the next token in the original sequence.

---

## 7. Stride

**Stride** controls how far the sliding window moves before creating the next training example.

It determines the overlap between consecutive input sequences.

Assume context length is 4.

### Stride = 1

```text
Sequence: A B C D E F G

Window 1: A B C D
Window 2:   B C D E
Window 3:     C D E F
Window 4:       D E F G
```

The window moves one token at a time, so examples overlap heavily.

### Stride = 4

```text
Sequence: A B C D E F G H

Window 1: A B C D
Window 2:         E F G H
```

The window moves four tokens at a time, so these input windows do not overlap.

### Comparison

| Stride | Window movement | Overlap |
|---:|---|---|
| 1 | Moves by one token | High |
| 2 | Moves by two tokens | Partial |
| 4 | Moves by four tokens | None for context length 4 |

The lecture uses this idea to explain the sliding-window approach.

**Important distinction:**

- Context length determines how many tokens are inside one input window.
- Stride determines how far the next window moves.

---

## 8. PyTorch Dataset and DataLoader

The lecture uses a data-loading pipeline to construct and batch input-target examples.

The main steps are:

1. Encode the entire text into token IDs.
2. Select a window of `context_length` tokens.
3. Create the target by shifting the window one token forward.
4. Move the window according to `stride`.
5. Store the input and target chunks.
6. Use a PyTorch `DataLoader` to produce batches.

### 8.1 A simple dataset implementation

The following implementation expresses the sliding-window procedure discussed in the lecture:

```python
import torch
from torch.utils.data import Dataset, DataLoader

class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]

            self.input_ids.append(
                torch.tensor(input_chunk, dtype=torch.long)
            )

            self.target_ids.append(
                torch.tensor(target_chunk, dtype=torch.long)
            )

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index):
        return self.input_ids[index], self.target_ids[index]
```

#### Understanding the constructor

```python
def __init__(self, txt, tokenizer, max_length, stride):
```

- `txt`: raw text.
- `tokenizer`: tokenizer used to convert text into IDs.
- `max_length`: context length.
- `stride`: movement between consecutive windows.

#### Encode the text

```python
token_ids = tokenizer.encode(txt)
```

The full text becomes one long list of token IDs.

#### Build the input chunk

```python
input_chunk = token_ids[i : i + max_length]
```

This selects `max_length` consecutive token IDs.

#### Build the target chunk

```python
target_chunk = token_ids[i + 1 : i + max_length + 1]
```

This selects the same-sized sequence, shifted by one token.

#### Why use `torch.long`?

Token IDs are integer indices. PyTorch embedding layers expect integer index tensors, typically with dtype `torch.long` (`int64`).

#### Dataset methods

- `__len__()` returns the number of training examples.
- `__getitem__(index)` returns one input-target pair.

### 8.2 Create the DataLoader

```python
dataset = GPTDatasetV1(
    txt=raw_text,
    tokenizer=tokenizer,
    max_length=4,
    stride=1
)

dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    drop_last=True
)
```

The lecture explains the following DataLoader settings:

- **`batch_size`:** Number of input-target examples grouped into one batch.
- **`shuffle`:** Whether the examples are shuffled.
- **`drop_last`:** Whether to drop an incomplete final batch.
- **`num_workers`:** Number of worker processes used for data loading.

### 8.3 What does batch size mean?

If `batch_size=1`, one input-target pair is processed at a time.

If `batch_size=8`, eight input-target pairs are grouped into a batch.

With:

- Batch size = 8
- Context length = 4

the input tensor has shape:

\[
(8, 4)
\]

The target tensor also has shape:

\[
(8, 4)
\]

Each row is one input-target example.

```python
data_iter = iter(dataloader)

inputs, targets = next(data_iter)

print("Inputs shape:", inputs.shape)
print("Targets shape:", targets.shape)
print(inputs)
print(targets)
```

The batch is processed together before the model's parameters are updated in the training step.

### 8.4 DataLoader and parallel processing

The lecture mentions `num_workers` as a way to use multiple workers for data loading. This can help prepare batches while other work is happening.

For the introductory example, the lecture says not to worry about this setting yet.

---

## 9. Why Token IDs Are Not Enough

At this stage, the text has become token IDs. Why not feed those integers directly into the model?

The lecture explains that token IDs are identifiers, not meaningful measurements.

For example, suppose:

```text
cat     → 34
kitten  → -13
```

The numerical values do not tell the model that `cat` and `kitten` are semantically related.

The ID numbers are assigned to identify tokens. Their numerical ordering or distance does not encode semantic similarity.

### What about one-hot encoding?

One-hot encoding gives every token a vector with one position set to 1 and all other positions set to 0.

For example, in a vocabulary of five tokens:

```text
dog     → [1, 0, 0, 0, 0]
puppy   → [0, 1, 0, 0, 0]
cat     → [0, 0, 1, 0, 0]
apple   → [0, 0, 0, 1, 0]
banana  → [0, 0, 0, 0, 1]
```

This still does not directly encode that `dog` and `puppy` are related. Their vectors are different one-hot directions.

### Why use embeddings?

An embedding represents each token as a dense vector whose values are learned during training.

The lecture uses an illustrative feature-based example:

- Has a tail
- Is edible
- Has four legs
- Makes a sound
- Is a pet

Dog and cat would have similar values for several of these features. Apple and banana would have similar values for edibility.

In a real LLM, embedding dimensions are not manually assigned labels like these. The neural network learns useful vector representations during training.

The key idea is:

> Embeddings provide a learned vector representation in which useful semantic and contextual relationships can be represented.

---

## 10. Token Embeddings

A **token embedding** converts a token ID into a dense vector.

The lecture describes an embedding layer as a lookup table (weight matrix).

Suppose:

- Vocabulary size = 50,257
- Embedding dimension = 256

Then the embedding matrix has shape:

\[
50{,}257 \times 256
\]

Each row corresponds to one token ID. Each row contains that token's embedding vector.

The lecture notes that GPT-2 used an embedding dimension of 768; it uses 256 as a smaller illustrative dimension in the explanation.

### 10.1 Embedding lookup

If the input token ID is `2`, the embedding layer retrieves row 2 using zero-based indexing.

Conceptually:

```text
Token ID 0 → Vector of 256 values
Token ID 1 → Vector of 256 values
Token ID 2 → Vector of 256 values
...
```

The model does not calculate a semantic vector from the integer's magnitude. It uses the integer as an index into the embedding matrix.

### 10.2 PyTorch implementation

```python
import torch
import torch.nn as nn

vocab_size = 50257
output_dim = 256

token_embedding_layer = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=output_dim
)
```

- `num_embeddings`: number of token IDs the layer can represent.
- `embedding_dim`: length of each embedding vector.

Example input:

```python
input_ids = torch.tensor([
    [2, 3, 5, 1],
    [4, 6, 7, 8]
], dtype=torch.long)

token_embeddings = token_embedding_layer(input_ids)

print(token_embeddings.shape)
```

The input has shape:

\[
(2, 4)
\]

The output has shape:

\[
(2, 4, 256)
\]

Every input token ID has been replaced by a 256-dimensional vector.

### 10.3 The lecture's batch example

The lecture uses:

- Batch size = 8
- Context length = 4
- Embedding dimension = 256

Therefore:

\[
\text{Token embedding shape} = (8, 4, 256)
\]

Interpretation:

- 8: number of sequences in the batch.
- 4: number of tokens in each sequence.
- 256: dimensions in each token vector.

### 10.4 Are embeddings trained?

Yes. The embedding matrix contains learnable parameters.

During model training, gradients update these values so that the representations become useful for the training objective.

---

## 11. Positional Embeddings

Token embeddings represent token identity, but the lecture points out that they do not, by themselves, encode the token's position in the input sequence.

Consider:

```text
The cat sat on the mat.
On the mat the cat sat.
```

The token `cat` has the same token embedding wherever it appears, because the token ID is the same.

But its position in the sequence is different. Word order matters for understanding a sentence.

**Positional embeddings** provide information about the position of each token.

The lecture uses the terms *positional embedding* and *positional encoding* interchangeably in this explanation.

### 11.1 Absolute positional encoding

In absolute positional encoding, each position has its own positional vector.

For example, with four token positions:

```text
Position 1 → positional vector 1
Position 2 → positional vector 2
Position 3 → positional vector 3
Position 4 → positional vector 4
```

The positional vector is added to the token embedding at that position.

Illustrative example:

```text
Token embedding for "cat":       [1, 1, 1]
Position 1 embedding:            [1.1, 1.2, 1.3]
Final input embedding:           [2.1, 2.2, 2.3]
```

The values are only an illustration of addition, not actual trained embedding values.

The positional vector must have the same dimension as the token embedding so that element-wise addition is possible.

The lecture states that GPT uses absolute positional encoding in the approach being taught.

### 11.2 Relative positional encoding

Relative positional encoding focuses on the distance or relative relationship between tokens rather than only their exact absolute positions.

For example, it can represent how far apart two tokens are in a sequence.

The lecture describes relative positioning as useful in settings such as language modeling and long sequences where the same phrase may occur in different parts of the sequence.

### 11.3 Absolute vs relative positional encoding

| Type | Main idea |
|---|---|
| Absolute | Represents the specific position of a token |
| Relative | Represents the distance or relative position between tokens |

The lecture focuses on absolute positional embeddings for the coding demonstration.

---

## 12. Final Input Embeddings

The final step is to add token embeddings and positional embeddings.

The formula is:

\[
\boxed{
\text{Input Embeddings}
=
\text{Token Embeddings}
+
\text{Positional Embeddings}
}
\]

### 12.1 Positional embedding matrix shape

Suppose:

- Context length = 4
- Embedding dimension = 256

We need one 256-dimensional positional vector for each of the four positions.

Therefore, the positional embedding matrix has shape:

\[
(4, 256)
\]

The token embedding tensor for a batch of eight sequences has shape:

\[
(8, 4, 256)
\]

### 12.2 Broadcasting

The positional embedding matrix has shape `(4, 256)`, while the token embedding tensor has shape `(8, 4, 256)`.

When these tensors are added, PyTorch broadcasting makes the positional vectors available to every sequence in the batch.

Conceptually:

```text
Token embeddings:       (8, 4, 256)
Positional embeddings:     (4, 256)
                         -----------
Input embeddings:       (8, 4, 256)
```

The same four position vectors are added to the corresponding positions in each of the eight sequences.

### 12.3 PyTorch implementation

```python
context_length = 4
vocab_size = 50257
output_dim = 256

token_embedding_layer = nn.Embedding(
    vocab_size,
    output_dim
)

pos_embedding_layer = nn.Embedding(
    context_length,
    output_dim
)
```

Create a batch of input IDs:

```python
input_ids = torch.randint(
    low=0,
    high=vocab_size,
    size=(8, context_length)
)

token_embeddings = token_embedding_layer(input_ids)
```

Create position indices:

```python
position_ids = torch.arange(context_length)

print(position_ids)
```

Conceptually:

```text
tensor([0, 1, 2, 3])
```

Look up positional vectors:

```python
positional_embeddings = pos_embedding_layer(position_ids)
```

The shapes are:

```text
token_embeddings:       (8, 4, 256)
positional_embeddings:  (4, 256)
```

Add them:

```python
input_embeddings = (
    token_embeddings + positional_embeddings
)

print(input_embeddings.shape)
```

Output:

```text
torch.Size([8, 4, 256])
```

This is the final input embedding tensor described in the lecture.

### 12.4 Are positional embeddings trained?

In the learned absolute positional embedding approach demonstrated in the lecture, the positional embedding matrix is initialized with learnable values.

Those values are optimized during training, just like token embedding values.

Therefore, both of these contain trainable parameters:

- Token embedding layer
- Positional embedding layer

---

## 13. Complete Pipeline Recap

The entire process covered in the lecture can be summarized as follows.

### Step 1 — Raw text

Start with a document or collection of documents.

```text
Raw text
```

### Step 2 — Tokenization

Split the text into tokens. The lecture first demonstrates word-level tokenization and then introduces subword tokenization using BPE.

```text
"Hello, world!"
        ↓
["Hello", ",", "world", "!"]
```

### Step 3 — Token IDs

Map each token to its integer ID using a vocabulary.

```text
["Hello", ",", "world", "!"]
        ↓
[15496, 11, 995, 0]
```

The numbers above are illustrative; actual IDs depend on the tokenizer.

### Step 4 — Input-target examples

Use a sliding window to create input sequences and next-token targets.

```text
Input:  [10, 20, 30, 40]
Target: [20, 30, 40, 50]
```

### Step 5 — Batches

Use a Dataset and DataLoader to group examples into batches.

```text
Input batch:  (batch_size, context_length)
Target batch: (batch_size, context_length)
```

### Step 6 — Token embeddings

Convert each token ID into a dense vector.

```text
(batch_size, context_length)
             ↓
(batch_size, context_length, embedding_dim)
```

### Step 7 — Positional embeddings

Create a positional vector for each position in the context window.

```text
(context_length, embedding_dim)
```

### Step 8 — Input embeddings

Add token and positional embeddings.

```text
Input embeddings
=
Token embeddings + Positional embeddings
```

The final tensor is ready to be passed into the LLM architecture.

---

## 14. Important Terms

| Term | Meaning |
|---|---|
| Data preprocessing | Preparing raw text for model input |
| Token | A unit produced by a tokenizer |
| Tokenization | Splitting text into tokens |
| Vocabulary | Mapping of unique tokens to IDs |
| Token ID | Integer identifier assigned to a token |
| Encode | Convert text into token IDs |
| Decode | Convert token IDs back into text |
| OOV | Out-of-vocabulary; a token absent from the vocabulary |
| Special token | A reserved token with a specific purpose |
| `<\|unk\|>` | Example unknown-token marker |
| `<\|endoftext\|>` | Example end-of-text marker |
| BPE | Byte Pair Encoding; a subword-tokenization algorithm |
| Context length | Number of tokens in one input context |
| Stride | Number of token positions the sliding window moves |
| Input chunk | A context window of token IDs |
| Target chunk | The input window shifted by one token |
| Batch size | Number of examples grouped into one batch |
| Embedding | Dense vector representation of a token or position |
| Token embedding | Learned vector representing a token ID |
| Positional embedding | Vector representing a token's position |
| Input embedding | Sum of token and positional embeddings |
| Broadcasting | Tensor operation that allows compatible shapes to work together |

---

## 15. Revision Questions

Use these questions to check whether you understand the lecture.

### Conceptual questions

1. Why can't raw PDF or book text be passed directly into an LLM as its numerical input?
2. What are the four main stages in the lecture's data preprocessing pipeline?
3. What is the difference between a token and a token ID?
4. What is a vocabulary, and why are duplicate tokens removed?
5. Why does a word-based tokenizer have an OOV problem?
6. What is the purpose of `<|unk|>`?
7. Why is `<|endoftext|>` useful when combining multiple documents?
8. What are the main advantages and disadvantages of word-based tokenization?
9. Why does character-based tokenization produce longer sequences?
10. How does subword tokenization balance word-based and character-based tokenization?
11. What is the central merging idea behind BPE?
12. Why can BPE represent a word that was not present as a complete vocabulary entry?
13. What is the difference between context length and stride?
14. Why is the target sequence shifted by one token?
15. What does a PyTorch Dataset do?
16. What does a DataLoader do?
17. Why are token IDs not semantic embeddings?
18. Why does one-hot encoding not directly represent semantic similarity?
19. What is an embedding layer?
20. Why are positional embeddings needed?
21. What is the difference between absolute and relative positional encoding?
22. Why must token and positional embeddings have the same final dimension?
23. What does broadcasting do when adding `(8, 4, 256)` and `(4, 256)` tensors?
24. Which embedding parameters are learned during training in the lecture's implementation?

### Shape-based questions

Assume:

- Batch size = 8
- Context length = 4
- Vocabulary size = 50,257
- Embedding dimension = 256

Find the shape of:

1. The input token ID batch.
2. The target token ID batch.
3. The token embedding matrix.
4. The token embeddings for the batch.
5. The positional embedding matrix.
6. The final input embeddings.

**Answers**

| Item | Shape |
|---|---|
| Input token ID batch | `(8, 4)` |
| Target token ID batch | `(8, 4)` |
| Token embedding matrix | `(50257, 256)` |
| Token embeddings | `(8, 4, 256)` |
| Positional embedding matrix | `(4, 256)` |
| Final input embeddings | `(8, 4, 256)` |

### Practical coding exercises

1. Read a text file using Python and print its character count.
2. Use `re.split()` to separate words and punctuation.
3. Build a vocabulary using `set()`, `sorted()`, and `enumerate()`.
4. Implement `encode()` and `decode()` methods.
5. Add an unknown token to a simple tokenizer.
6. Encode a text file with `tiktoken`.
7. Build a sliding-window Dataset with context length 4 and stride 1.
8. Change stride to 2 and compare the number of examples.
9. Create a DataLoader with batch size 8.
10. Use `nn.Embedding` to convert token IDs into vectors.
11. Create positional embeddings using `nn.Embedding`.
12. Add token and positional embeddings and verify the output shape.

---

## Final Takeaway

The central idea of this lecture is that an LLM needs more than raw text or integer token IDs.

The complete pipeline is:

\[
\boxed{
\text{Raw Text}
\rightarrow
\text{Tokens}
\rightarrow
\text{Token IDs}
\rightarrow
\text{Token Embeddings}
+
\text{Positional Embeddings}
\rightarrow
\text{Input Embeddings}
}
\]

The lecture also demonstrates how token IDs are organized into next-token prediction examples using context length, stride, a PyTorch Dataset, and a DataLoader.

Once the final input embeddings are created, the data is in the representation required for the LLM architecture discussed in the subsequent model-building stages.

---

*End of Lecture 12 notes.*
