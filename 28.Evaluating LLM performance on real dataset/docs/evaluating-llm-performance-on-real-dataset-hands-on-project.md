# Evaluating LLM Performance on a Real Dataset

## Table of Contents

- [1. Project Overview](#1-project-overview)
  - [1.1 What This Project Measures](#11-what-this-project-measures)
  - [1.2 Evaluation Is Not Training](#12-evaluation-is-not-training)
- [2. Dataset: The Verdict](#2-dataset-the-verdict)
- [3. Tokenization with Byte Pair Encoding](#3-tokenization-with-byte-pair-encoding)
- [4. Training and Validation Split](#4-training-and-validation-split)
- [5. Creating Next-Token Input-Target Pairs](#5-creating-next-token-input-target-pairs)
  - [5.1 Context Length](#51-context-length)
  - [5.2 Stride](#52-stride)
  - [5.3 Why the Target Is Shifted by One Token](#53-why-the-target-is-shifted-by-one-token)
- [6. Building the PyTorch Dataset](#6-building-the-pytorch-dataset)
- [7. Creating DataLoaders](#7-creating-dataloaders)
  - [7.1 Batch Size and Tensor Shapes](#71-batch-size-and-tensor-shapes)
  - [7.2 Shuffle, Drop Last, and Number of Workers](#72-shuffle-drop-last-and-number-of-workers)
- [8. Passing a Batch Through GPT](#8-passing-a-batch-through-gpt)
  - [8.1 GPT Logits](#81-gpt-logits)
  - [8.2 Expected Tensor Dimensions](#82-expected-tensor-dimensions)
- [9. Calculating Loss for One Batch](#9-calculating-loss-for-one-batch)
  - [9.1 Flattening the Logits and Targets](#91-flattening-the-logits-and-targets)
  - [9.2 Cross-Entropy Loss](#92-cross-entropy-loss)
- [10. Calculating Loss for the Entire DataLoader](#10-calculating-loss-for-the-entire-dataloader)
- [11. Running the Evaluation](#11-running-the-evaluation)
- [12. Understanding the Results](#12-understanding-the-results)
- [13. Important Implementation Details](#13-important-implementation-details)
- [14. Common Mistakes](#14-common-mistakes)
- [15. Complete Data and Evaluation Pipeline](#15-complete-data-and-evaluation-pipeline)
- [16. Key Takeaways](#16-key-takeaways)
- [17. Glossary](#17-glossary)
- [References](#references)

---

## 1. Project Overview

The goal is to evaluate a GPT-style language model on a real text corpus rather than on only a few manually written examples.

The project follows this pipeline:

1. Load a text corpus.
2. Tokenize the text into token IDs.
3. Divide the token sequence into training and validation portions.
4. Create input-target pairs for next-token prediction.
5. Group the pairs into batches with a PyTorch `DataLoader`.
6. Pass each input batch through the GPT model to obtain logits.
7. Compare the logits with the target token IDs using cross-entropy loss.
8. Average the batch losses to obtain training and validation loss.

The same pipeline can be adapted to another suitable text corpus, provided that its tokenizer and vocabulary match the model.

### 1.1 What This Project Measures

A language model predicts the next token from the tokens that came before it. For a sequence such as:

```text
I had always thought Jack
```

the model learns to make predictions such as:

- Given `I`, predict `had`.
- Given `I had`, predict `always`.
- Given `I had always`, predict `thought`.
- Given `I had always thought`, predict `Jack`.

The model produces a probability distribution over its vocabulary at every sequence position. Cross-entropy loss measures how much probability the model assigns to the correct next token. Lower loss means the correct targets receive higher probability, on average.

### 1.2 Evaluation Is Not Training

This project performs a **forward pass and loss calculation**. It does not update the model's parameters.

During this evaluation:

- The model receives input token IDs.
- The model produces logits.
- Cross-entropy compares those logits with the target token IDs.
- The losses are collected and averaged.

There is no optimizer step, parameter update, or backpropagation in this stage. The model's weights remain unchanged.

This distinction matters because a randomly initialized model can produce a loss value, but that value does not mean the model has learned the book's language patterns. It is a baseline measurement before training.

## 2. Dataset: The Verdict

The example corpus is **The Verdict**, a short story by Edith Wharton, published in 1906.

The transcript reports these dataset measurements:

| Measurement | Value |
|---|---:|
| Characters in the text | 20,479 |
| Tokens after GPT-2-style BPE tokenization | 5,145 |
| Training portion | 90% |
| Validation portion | 10% |
| Context length | 256 tokens |
| Stride | 256 tokens |
| Batch size | 2 sequences |

The corpus is intentionally small so the complete evaluation can run quickly on a laptop. It is useful for understanding the workflow, but it is not large enough to represent the scale or diversity of a production language-model training corpus.

Load the text from a local file:

```python
with open("the-verdict.txt", "r", encoding="utf-8") as file:
    text_data = file.read()

# Inspect both ends of the file to check that it loaded correctly.
print(text_data[:100])
print(text_data[-100:])

# Count characters in the loaded text.
print("Character count:", len(text_data))
```

**Why inspect the beginning and end?** A file can load without raising an error and still be incomplete or contain unexpected content. Checking both ends is a quick sanity check.

## 3. Tokenization with Byte Pair Encoding

A language model does not directly process ordinary words or characters. It processes token IDs.

**Byte Pair Encoding (BPE)** is a subword tokenization method. A token may represent a complete word, part of a word, punctuation, whitespace-related text, or a smaller character sequence. Therefore, one word is not necessarily equal to one token.

The pipeline is:

```text
Raw text
   ↓
BPE tokenizer
   ↓
Token IDs
   ↓
Input-target windows
```

Use the `tiktoken` package and the GPT-2 encoding for a GPT-2-compatible vocabulary:

```python
import tiktoken

# The GPT-2 encoding uses the tokenizer vocabulary expected by GPT-2.
tokenizer = tiktoken.get_encoding("gpt2")

# Convert the complete text into integer token IDs.
token_ids = tokenizer.encode(text_data)

print("Token count:", len(token_ids))
print("First 20 token IDs:", token_ids[:20])
```

The reported corpus contains 5,145 tokens after tokenization. This count is specific to this text and tokenizer. Different text and different tokenizers can produce different token counts.

**Vocabulary alignment is essential:** the tokenizer used to create token IDs must match the vocabulary expected by the model. A token ID has meaning only relative to the tokenizer's vocabulary.

## 4. Training and Validation Split

The token sequence is divided in chronological order:

- The first 90% is the training portion.
- The remaining 10% is the validation portion.

For a tokenized sequence of length $N$, the split index is:

$$
\text{split index} = \lfloor 0.90N \rfloor
$$

Implementation:

```python
train_ratio = 0.90
split_index = int(train_ratio * len(token_ids))

train_tokens = token_ids[:split_index]
val_tokens = token_ids[split_index:]

print("Training tokens:", len(train_tokens))
print("Validation tokens:", len(val_tokens))
```

For the reported total of 5,145 tokens, this gives approximately:

- Training: 4,630 tokens.
- Validation: 515 tokens.

### Why keep a validation portion?

Training loss measures how well the model predicts the training text. Validation loss measures how well it predicts a held-out portion that was not used to fit the model's parameters.

Validation loss helps reveal whether a model is learning patterns that generalize beyond its training examples. In this particular project, the model is not trained yet, so the validation loss is only a baseline measurement.

The split is performed before creating windows. This prevents a window from being created across the training-validation boundary.

## 5. Creating Next-Token Input-Target Pairs

For an autoregressive language model, the input and target are made from the same token sequence. The target is the input shifted forward by one token.

Suppose the token sequence is represented by words for easier reading:

```text
I had always thought Jack
```

With a context length of four:

| Input ($X$) | Target ($Y$) |
|---|---|
| I had always thought | had always thought Jack |

The model receives the input and is asked to predict the target token at each position.

### 5.1 Context Length

The **context length** is the maximum number of previous tokens included in one input sequence.

For example:

- Context length 4: the model receives four tokens at a time.
- Context length 256: the model receives 256 tokens at a time.
- Context length 1024: the model receives 1,024 tokens at a time.

The context length controls the sequence dimension of the input tensor. A larger context gives the model more preceding text to use, but also increases memory and computational requirements.

The project uses a context length of 256 for a faster laptop demonstration. A context length of 1,024 is mentioned as an option for matching the GPT-2 context length more closely, at a higher computational cost.

### 5.2 Stride

**Stride** determines how far the starting position moves before the next input-target window is created.

For context length 4, the initial input is:

```text
I had always thought
```

With stride 1, the next input begins one token later:

```text
had always thought Jack
```

The windows overlap.

With stride 4, the next input begins four token positions later:

```text
Jack ...
```

The windows do not overlap, and the sequence is traversed in context-length-sized steps.

The project sets:

$$
\text{stride} = \text{context length} = 256
$$

This produces non-overlapping input windows while advancing through the token sequence without skipping a token position between windows.

### 5.3 Why the Target Is Shifted by One Token

The model is trained for next-token prediction. The token at position $t+1$ is the correct target for the input token at position $t$.

For a context length of four:

```text
Token sequence:  [I, had, always, thought, Jack]

Input:           [I, had, always, thought]
Target:          [had, always, thought, Jack]
```

This creates four prediction positions from one input-target pair:

| Position | Available context | Correct next token |
|---:|---|---|
| 1 | I | had |
| 2 | I, had | always |
| 3 | I, had, always | thought |
| 4 | I, had, always, thought | Jack |

A causal attention mask ensures that a position cannot use future tokens when making its prediction. This keeps the task genuinely autoregressive.

## 6. Building the PyTorch Dataset

A custom `Dataset` stores the input and target windows. Its two essential methods are:

- `__len__`: returns the number of windows.
- `__getitem__`: returns one input window and its matching target window.

The implementation below accepts already-tokenized IDs. Each input has `max_length` tokens, and each target is shifted by one token.

```python
import torch
from torch.utils.data import Dataset


class GPTDatasetV1(Dataset):
    def __init__(self, token_ids, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # Move the window through the token sequence.
        # The final position must leave room for the shifted target.
        for start in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[start : start + max_length]
            target_chunk = token_ids[start + 1 : start + max_length + 1]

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

### Understanding the window loop

```python
for start in range(0, len(token_ids) - max_length, stride):
    input_chunk = token_ids[start : start + max_length]
    target_chunk = token_ids[start + 1 : start + max_length + 1]
```

- `start` is the first token position of the current window.
- `max_length` determines the number of input tokens.
- `stride` determines where the next window begins.
- The upper bound leaves one extra token available for the shifted target.

Both chunks have the same length. The target begins one position after the input.

The tensors use `torch.long` because token IDs are integer class labels and `torch.nn.functional.cross_entropy` expects class-index targets with an integer type such as `torch.long`.

**Minimum-data condition:** to create at least one complete input-target window, the token sequence must contain at least `max_length + 1` tokens. Having exactly `max_length` tokens is not enough because the final next-token target would be missing.

## 7. Creating DataLoaders

A PyTorch `DataLoader` groups dataset samples into batches. This avoids manually collecting individual windows and makes it convenient to process multiple sequences together.

```python
from torch.utils.data import DataLoader


def create_data_loader_v1(
    token_ids,
    max_length,
    stride,
    batch_size,
    shuffle,
    drop_last=True,
    num_workers=0,
):
    dataset = GPTDatasetV1(
        token_ids=token_ids,
        max_length=max_length,
        stride=stride,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
```

Create separate loaders for the two portions:

```python
context_length = 256
batch_size = 2

train_loader = create_data_loader_v1(
    token_ids=train_tokens,
    max_length=context_length,
    stride=context_length,
    batch_size=batch_size,
    shuffle=True,
    drop_last=True,
    num_workers=0,
)

val_loader = create_data_loader_v1(
    token_ids=val_tokens,
    max_length=context_length,
    stride=context_length,
    batch_size=batch_size,
    shuffle=False,
    drop_last=True,
    num_workers=0,
)
```

### 7.1 Batch Size and Tensor Shapes

The batch size is the number of independent sequences processed together.

Here:

- Batch size = 2.
- Context length = 256.

One batch therefore contains two input sequences, each with 256 token IDs, and two target sequences, each with 256 token IDs.

The shapes are:

$$
X \in \mathbb{N}^{2 \times 256}
$$

$$
Y \in \mathbb{N}^{2 \times 256}
$$

In PyTorch:

```python
first_input_batch, first_target_batch = next(iter(train_loader))

print("Input batch shape:", first_input_batch.shape)
print("Target batch shape:", first_target_batch.shape)
```

Expected shapes for the configured example:

```text
Input batch shape:  torch.Size([2, 256])
Target batch shape: torch.Size([2, 256])
```

The first dimension is the batch dimension. The second dimension is the sequence-length dimension.

The transcript reports nine training batches and one validation batch for this configuration. With 18 training windows and two validation windows, batch size 2 produces those counts when incomplete final batches are dropped.

### 7.2 Shuffle, Drop Last, and Number of Workers

| Argument | Purpose | Project setting |
|---|---|---:|
| `shuffle` | Randomizes the order in which dataset windows are returned | `True` for training, `False` for validation |
| `drop_last` | Drops an incomplete final batch if it contains fewer than the requested batch size | `True` |
| `num_workers` | Number of worker processes used to load data | `0` |
| `batch_size` | Number of sequences per batch | `2` |

**Why shuffle training windows?** Shuffling changes the order in which batches are presented. This can help avoid relying on a fixed sample order during model training. The tokens inside each individual window remain in their original order.

**Why use `drop_last=True`?** It ensures that every returned batch has the same number of sequences. This is convenient for consistent batch shapes. The trade-off is that any incomplete final batch is discarded.

**Why use `num_workers=0`?** It loads the data in the main process. For this small dataset, parallel data loading is unnecessary.

For validation, keeping `shuffle=False` makes the evaluation order deterministic. Since the loss is averaged, shuffling validation windows is not required.

## 8. Passing a Batch Through GPT

The GPT model is the architecture implemented earlier in the project. Its relevant behavior here is:

```text
Input token IDs
      ↓
Token embeddings
      ↓
Positional embeddings
      ↓
Dropout
      ↓
Transformer blocks
      ↓
Final normalization and output projection
      ↓
Logits
```

The Transformer blocks use causal multi-head self-attention to build context-aware representations. The output projection converts each position's final representation into a vector with one score for every token in the vocabulary.

The evaluation code assumes that the GPT model class and its 124-million-parameter configuration already exist. They are not redefined in this project section.

### 8.1 GPT Logits

**Logits** are raw, unnormalized scores produced by the model. They are not probabilities and do not need to add up to one.

For every input position, the model returns one score per vocabulary token. If the vocabulary contains 50,257 tokens, each position has 50,257 logits.

A softmax operation can conceptually convert these scores into probabilities:

$$
P_i = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}
$$

where:

- $z_i$ is the logit for vocabulary token $i$.
- $V$ is the vocabulary size.
- $P_i$ is the probability assigned to token $i$.

For the loss calculation, however, do not manually apply softmax. `F.cross_entropy` accepts raw logits and performs the required log-softmax and negative-log-likelihood operations internally.

### 8.2 Expected Tensor Dimensions

Let:

- $B$ = batch size.
- $T$ = context length.
- $V$ = vocabulary size.

The model output has shape:

$$
\text{logits shape} = (B, T, V)
$$

For the project configuration:

$$
(2, 256, 50257)
$$

Meaning:

- 2 input sequences in the batch.
- 256 token positions in each sequence.
- 50,257 vocabulary scores at every position.

The target tensor has shape:

$$
(2, 256)
$$

It contains one correct next-token ID for each sequence position.

## 9. Calculating Loss for One Batch

The loss function compares model predictions with the correct target token IDs.

The steps are:

1. Move the input and targets to the selected device.
2. Pass the input through GPT to obtain logits.
3. Flatten the batch and sequence dimensions of the logits.
4. Flatten the target tensor in the same order.
5. Calculate cross-entropy loss.

### 9.1 Flattening the Logits and Targets

The original logits have shape:

$$
(B, T, V) = (2, 256, 50257)
$$

Merge the first two dimensions:

$$
(B \times T, V) = (512, 50257)
$$

The original targets have shape:

$$
(B, T) = (2, 256)
$$

Flatten them into:

$$
(B \times T) = (512,)
$$

Each of the 512 flattened logit rows is paired with exactly one target token ID.

### 9.2 Cross-Entropy Loss

Use PyTorch's functional cross-entropy:

```python
import torch.nn.functional as F


def calc_loss_batch(input_batch, target_batch, model, device):
    # Move token IDs to the same device as the model.
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # Shape: (batch_size, context_length, vocabulary_size)
    logits = model(input_batch)

    # Merge batch and sequence dimensions.
    # Shape: (B * T, V)
    logits_flat = logits.flatten(0, 1)

    # Merge batch and sequence dimensions of the targets.
    # Shape: (B * T,)
    targets_flat = target_batch.flatten()

    # Cross-entropy expects raw logits and integer class IDs.
    loss = F.cross_entropy(logits_flat, targets_flat)

    return loss
```

**What does `F.cross_entropy` do?** For each row of logits, it computes the log-probability distribution, selects the log-probability of the correct target class, applies the negative sign, and averages the losses.

For target probability $p_{\text{correct}}$, the single-position negative log-likelihood is:

$$
\mathcal{L} = -\log(p_{\text{correct}})
$$

For $M$ token positions, the mean cross-entropy loss is:

$$
\mathcal{L}_{\text{mean}} = -\frac{1}{M}\sum_{i=1}^{M}\log(p_i)
$$

where $p_i$ is the probability assigned to the correct target at position $i$.

The loss is non-negative. Assigning a higher probability to the correct next token reduces its negative log-likelihood.

## 10. Calculating Loss for the Entire DataLoader

A `DataLoader` contains multiple batches. A single call to `calc_loss_batch` measures one batch, so another function is needed to aggregate the losses across the loader.

The following function:

- Returns `NaN` if the loader contains no batches.
- Uses every batch by default.
- Allows a smaller number of batches to be evaluated.
- Prevents the requested number of batches from exceeding the loader length.
- Adds the scalar loss from each batch.
- Divides by the number of evaluated batches.
- Disables gradient calculation because this is evaluation, not training.

```python
def calc_loss_loader(data_loader, model, device, num_batches=None):
    if len(data_loader) == 0:
        return float("nan")

    # Evaluate all batches unless a smaller limit is requested.
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    total_loss = 0.0

    # Save the current mode so it can be restored afterward.
    was_training = model.training
    model.eval()

    try:
        # No gradients are needed when only measuring loss.
        with torch.no_grad():
            for batch_index, (input_batch, target_batch) in enumerate(data_loader):
                if batch_index >= num_batches:
                    break

                loss = calc_loss_batch(
                    input_batch,
                    target_batch,
                    model,
                    device,
                )
                total_loss += loss.item()
    finally:
        # Restore the model's original training/evaluation mode.
        model.train(was_training)

    return total_loss / num_batches
```

### Why use `torch.no_grad()`?

During training, PyTorch records operations so it can calculate gradients during backpropagation. During evaluation, gradients are not needed. `torch.no_grad()` prevents PyTorch from building that gradient-tracking graph, reducing memory use and computation.

### Why use `model.eval()`?

Evaluation mode changes the behavior of certain layers, especially dropout. Dropout should not randomly disable activations while measuring validation loss. The function restores the model's previous mode after evaluation.

### How is the loader loss averaged?

The function computes the mean loss for each batch and then averages those batch losses:

$$
\text{loader loss} = \frac{1}{K}\sum_{k=1}^{K}\text{batch loss}_k
$$

where $K$ is the number of evaluated batches.

Because this project uses `drop_last=True`, every returned batch has the same number of samples and token positions. Therefore, averaging the batch means gives the same weighting to every token position in this fixed-shape setup. With unequal batch sizes, a simple mean of batch means can weight the smaller final batch too heavily; a token-weighted aggregation would then be more precise.

## 11. Running the Evaluation

The project reuses the GPT model implementation and its 124-million-parameter configuration. The following assumes those definitions are already available:

```python
# GPTModel and GPT_CONFIG_124M come from the existing GPT implementation.
model = GPTModel(GPT_CONFIG_124M)

# Select an available device.
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)

train_loss = calc_loss_loader(train_loader, model, device)
val_loss = calc_loss_loader(val_loader, model, device)

print(f"Training loss:   {train_loss:.4f}")
print(f"Validation loss: {val_loss:.4f}")
```

This is an evaluation of the model's current weights. If the model has just been initialized randomly, the output predictions will not yet represent learned language patterns. The loss values are starting measurements, not evidence of a trained model.

The transcript reports that the example evaluation completed in under roughly 30 seconds on the presenter's computer. Actual runtime depends on the computer, device, PyTorch version, and model implementation.

## 12. Understanding the Results

Two values are produced:

- **Training loss:** average loss over batches constructed from the first 90% of the text.
- **Validation loss:** average loss over batches constructed from the final 10% of the text.

The purpose of measuring both is to establish a baseline and later observe how the losses change during training.

Typical interpretations after training begins:

| Training loss | Validation loss | Possible interpretation |
|---|---|---|
| Decreasing | Decreasing | The model is improving on both seen and held-out text. |
| Decreasing | Increasing | The model may be overfitting the training text. |
| High and not improving | High and not improving | The model may not be learning effectively, or the setup may need investigation. |

These are diagnostic patterns, not automatic diagnoses. Dataset size, split quality, model capacity, optimization settings, and training duration all affect the result.

A lower loss is useful only when comparisons use a consistent evaluation setup: same tokenizer, same target construction, same dataset split, and compatible loss calculation.

## 13. Important Implementation Details

### 13.1 The model predicts at every position

For an input tensor of shape `(B, T)`, GPT returns logits for all `T` positions, not just one prediction for the entire sequence. The target tensor also contains `T` next-token labels. The loss therefore includes all positions in the batch.

### 13.2 Token IDs are class labels

Token IDs are integer identifiers for categorical vocabulary entries. The numeric distance between two token IDs does not represent semantic similarity. Cross-entropy treats each target ID as the correct class index.

### 13.3 The tokenizer and model vocabulary must agree

The output layer's vocabulary dimension must match the tokenizer's vocabulary. The example uses 50,257 vocabulary entries, consistent with the GPT-2 tokenizer setup described in the project.

### 13.4 Context length affects both data and model configuration

The DataLoader creates windows of `context_length` tokens. The model configuration must allow at least that sequence length. A DataLoader producing 256-token sequences cannot be passed to a model configured for a smaller maximum context without changing the setup.

### 13.5 The split occurs before window creation

The token stream is first split into training and validation sections. Windows are then created independently within each portion. This avoids constructing a training window whose target tokens cross into the held-out validation section.

### 13.6 Evaluation does not update parameters

The code uses `torch.no_grad()` and does not call `loss.backward()` or an optimizer's `step()` method. It measures the current model; training requires a separate optimization loop.

### 13.7 Small corpus does not mean meaningful general language evaluation

The corpus contains only 5,145 tokens. It is useful for a quick implementation check, but results on one short story should not be treated as a reliable estimate of broad language-model performance.

## 14. Common Mistakes

| Mistake | Why it is a problem | Correct approach |
|---|---|---|
| Using the input as its own target | The model would be rewarded for reproducing the current token rather than predicting the next one. | Shift the target sequence by one token. |
| Forgetting the extra target token | The final input position has no correct next-token label. | Require at least `context_length + 1` tokens for one full window. |
| Using a stride larger than the context length without intending gaps | Some token positions may never appear in an input window. | Use `stride=context_length` for adjacent non-overlapping windows in this setup. |
| Flattening logits but not targets | The number of prediction rows and target labels will not match. | Flatten both consistently across batch and sequence dimensions. |
| Applying softmax before `F.cross_entropy` | Cross-entropy expects raw logits; applying softmax first is unnecessary and can reduce numerical stability. | Pass raw logits directly to `F.cross_entropy`. |
| Passing floating-point target values | Targets represent vocabulary class IDs, not probabilities. | Keep target token IDs as `torch.long`. |
| Confusing batch size with context length | They represent different tensor dimensions. | Batch size counts sequences; context length counts tokens per sequence. |
| Treating evaluation loss as proof that training happened | A forward pass can calculate loss without changing model weights. | Confirm that an optimizer and backpropagation steps are actually part of the code. |
| Comparing losses from incompatible setups | Different tokenizers, splits, or context lengths change the evaluation task. | Keep evaluation conditions consistent when comparing values. |

## 15. Complete Data and Evaluation Pipeline

The following consolidated code brings together the dataset preparation and loss calculation. It assumes that `GPTModel` and `GPT_CONFIG_124M` are defined by the existing GPT implementation. The corpus file must be available locally as `the-verdict.txt`.

```python
import torch
import torch.nn.functional as F
import tiktoken

from torch.utils.data import Dataset, DataLoader


# --------------------------------------------------
# 1. Load the text
# --------------------------------------------------
with open("the-verdict.txt", "r", encoding="utf-8") as file:
    text_data = file.read()

print("Characters:", len(text_data))
print("Beginning:", text_data[:100])
print("Ending:", text_data[-100:])


# --------------------------------------------------
# 2. Tokenize the text
# --------------------------------------------------
tokenizer = tiktoken.get_encoding("gpt2")
token_ids = tokenizer.encode(text_data)

print("Tokens:", len(token_ids))


# --------------------------------------------------
# 3. Split tokens into training and validation
# --------------------------------------------------
train_ratio = 0.90
split_index = int(train_ratio * len(token_ids))

train_tokens = token_ids[:split_index]
val_tokens = token_ids[split_index:]


# --------------------------------------------------
# 4. Create shifted input-target windows
# --------------------------------------------------
class GPTDatasetV1(Dataset):
    def __init__(self, token_ids, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        for start in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[start : start + max_length]
            target_chunk = token_ids[start + 1 : start + max_length + 1]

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


# --------------------------------------------------
# 5. Build a DataLoader
# --------------------------------------------------
def create_data_loader_v1(
    token_ids,
    max_length,
    stride,
    batch_size,
    shuffle,
    drop_last=True,
    num_workers=0,
):
    dataset = GPTDatasetV1(token_ids, max_length, stride)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


context_length = 256
batch_size = 2

train_loader = create_data_loader_v1(
    train_tokens,
    max_length=context_length,
    stride=context_length,
    batch_size=batch_size,
    shuffle=True,
    drop_last=True,
    num_workers=0,
)

val_loader = create_data_loader_v1(
    val_tokens,
    max_length=context_length,
    stride=context_length,
    batch_size=batch_size,
    shuffle=False,
    drop_last=True,
    num_workers=0,
)


# --------------------------------------------------
# 6. Inspect batch shapes
# --------------------------------------------------
input_batch, target_batch = next(iter(train_loader))

print("Input batch:", input_batch.shape)
print("Target batch:", target_batch.shape)
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# --------------------------------------------------
# 7. Calculate loss for one batch
# --------------------------------------------------
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)

    # (B, T, V) -> (B*T, V)
    logits_flat = logits.flatten(0, 1)

    # (B, T) -> (B*T,)
    targets_flat = target_batch.flatten()

    return F.cross_entropy(logits_flat, targets_flat)


# --------------------------------------------------
# 8. Calculate average loss for a DataLoader
# --------------------------------------------------
def calc_loss_loader(data_loader, model, device, num_batches=None):
    if len(data_loader) == 0:
        return float("nan")

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    total_loss = 0.0
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            for batch_index, (input_batch, target_batch) in enumerate(data_loader):
                if batch_index >= num_batches:
                    break

                loss = calc_loss_batch(
                    input_batch,
                    target_batch,
                    model,
                    device,
                )
                total_loss += loss.item()
    finally:
        model.train(was_training)

    return total_loss / num_batches


# --------------------------------------------------
# 9. Evaluate the existing GPT model
# --------------------------------------------------
# GPTModel and GPT_CONFIG_124M must already be defined.
model = GPTModel(GPT_CONFIG_124M)

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)

train_loss = calc_loss_loader(train_loader, model, device)
val_loss = calc_loss_loader(val_loader, model, device)

print(f"Training loss:   {train_loss:.4f}")
print(f"Validation loss: {val_loss:.4f}")
```

**Execution requirement:** the consolidated code is not a complete GPT implementation by itself. It requires the previously built `GPTModel`, its matching `GPT_CONFIG_124M`, and the text file. The data pipeline and loss functions are defined here; the Transformer architecture is reused.

## 16. Key Takeaways

- A language model dataset can create its own next-token targets by shifting the token sequence by one position.
- Context length controls the number of tokens in each sample; stride controls how far the next sample begins.
- A PyTorch `Dataset` creates input-target windows, while a `DataLoader` groups those windows into batches.
- With batch size 2 and context length 256, input and target batches both have shape `(2, 256)`.
- GPT returns logits with shape `(B, T, V)`, one vocabulary-score vector per sequence position.
- Flattening logits to `(B*T, V)` and targets to `(B*T,)` allows cross-entropy to evaluate all positions together.
- `F.cross_entropy` accepts raw logits and integer target IDs. It internally performs the required log-softmax and negative-log-likelihood calculation.
- Training loss and validation loss summarize performance on separate portions of the text.
- This project measures the current model only. Parameter updates and backpropagation belong to the training procedure.

## 17. Glossary

| Term | Meaning |
|---|---|
| Autoregressive model | A model that predicts the next token using preceding tokens. |
| BPE | Byte Pair Encoding; a subword tokenization method. |
| Batch | A group of dataset samples processed together. |
| Batch size | Number of sequences in one batch. |
| Context length | Maximum number of tokens in one input sequence. |
| Cross-entropy loss | A loss function that penalizes low probability assigned to the correct target class. |
| DataLoader | PyTorch utility that batches and iterates over a dataset. |
| Dataset | An object that stores samples and returns them by index. |
| Logits | Raw, unnormalized scores over the vocabulary. |
| Stride | Number of token positions by which the next window start advances. |
| Target | The correct next-token ID at each input position. |
| Token ID | Integer index identifying an entry in a tokenizer vocabulary. |
| Training loss | Average loss measured on the training portion of the data. |
| Validation loss | Average loss measured on held-out validation data. |

## References

- **Evaluating LLM performance on real dataset | Hands on project | Book data** — https://2outube.com/watch?v=zuj_NJNouAA
