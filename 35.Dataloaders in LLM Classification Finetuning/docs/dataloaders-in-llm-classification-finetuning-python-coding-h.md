# Dataloaders in LLM Classification Fine-Tuning

## Table of Contents

- [1. Goal of This Stage](#1-goal-of-this-stage)
- [2. Dataset and Previous Preparation](#2-dataset-and-previous-preparation)
  - [2.1 Ham and spam labels](#21-ham-and-spam-labels)
  - [2.2 Train, validation, and test splits](#22-train-validation-and-test-splits)
- [3. Why a Dataset and DataLoader Are Needed](#3-why-a-dataset-and-dataloader-are-needed)
  - [3.1 Dataset versus DataLoader](#31-dataset-versus-dataloader)
  - [3.2 What one batch should look like](#32-what-one-batch-should-look-like)
- [4. Converting Messages into GPT-2 Token IDs](#4-converting-messages-into-gpt-2-token-ids)
  - [4.1 Byte-pair tokenization](#41-byte-pair-tokenization)
  - [4.2 Why message lengths must match inside a batch](#42-why-message-lengths-must-match-inside-a-batch)
- [5. Padding and Truncation](#5-padding-and-truncation)
  - [5.1 Truncating to the shortest message](#51-truncating-to-the-shortest-message)
  - [5.2 Padding to a common maximum length](#52-padding-to-a-common-maximum-length)
  - [5.3 GPT-2 end-of-text token ID](#53-gpt-2-end-of-text-token-id)
- [6. Implementing the SpamDataset Class](#6-implementing-the-spamdataset-class)
  - [6.1 Dataset implementation](#61-dataset-implementation)
  - [6.2 The Three Dataset Methods](#62-the-three-dataset-methods)
- [7. Creating the Training, Validation, and Test Datasets](#7-creating-the-training-validation-and-test-datasets)
- [8. Creating the DataLoaders](#8-creating-the-dataloaders)
  - [8.1 Training DataLoader](#81-training-dataloader)
  - [8.2 Validation and test DataLoaders](#82-validation-and-test-dataloaders)
  - [8.3 Meaning of DataLoader arguments](#83-meaning-of-dataloader-arguments)
- [9. Inspecting Batch Tensor Shapes](#9-inspecting-batch-tensor-shapes)
  - [9.1 Input and label shapes](#91-input-and-label-shapes)
  - [9.2 Number of batches](#92-number-of-batches)
- [10. Complete Data Preparation Pipeline](#10-complete-data-preparation-pipeline)
- [11. Common Mistakes and Important Clarifications](#11-common-mistakes-and-important-clarifications)
- [12. Key Takeaways](#12-key-takeaways)
- [References](#references)

---

## 1. Goal of This Stage

The goal is to convert the prepared SMS spam dataset into batches that can be passed efficiently to a GPT-2-based classification model.

The dataset contains text messages and one class label per message:

- `0`: ham (not spam)
- `1`: spam

The required pipeline is:

1. Read a CSV split.
2. Tokenize each message into GPT-2 token IDs.
3. Make every message in the split the same token length by padding or truncating.
4. Return the token-ID sequence and its class label from a PyTorch `Dataset`.
5. Use a PyTorch `DataLoader` to group examples into batches.

At the end, one batch should contain an input tensor of shape `(batch_size, sequence_length)` and a label tensor of shape `(batch_size,)`.

**Important distinction:** This is classification fine-tuning. The target is a single class ID (`0` or `1`) for each message. It is not the next-token target sequence used when pre-training a causal language model.

## 2. Dataset and Previous Preparation

The project uses the SMS Spam Collection dataset from the UCI Machine Learning Repository. The transcript reports these original counts:

| Class | Meaning | Original examples |
|---|---|---:|
| Ham | Not spam | 4,825 |
| Spam | Spam | 747 |
| **Total** | | **5,572** |

The original dataset is imbalanced: it contains substantially more ham messages than spam messages.

### 2.1 Ham and spam labels

For the educational experiment, the ham class is down-sampled to 747 examples so that both classes have the same number of examples. The resulting balanced dataset contains:

| Class | Encoded label | Examples after balancing |
|---|---:|---:|
| Ham | `0` | 747 |
| Spam | `1` | 747 |
| **Total** | | **1,494** |

The text labels are converted to integer labels because a classification loss function expects class indices rather than the strings `"ham"` and `"spam"`.

Example mapping:

```python
label_mapping = {"ham": 0, "spam": 1}
df["Label"] = df["Label"].map(label_mapping)
```

### 2.2 Train, validation, and test splits

The balanced dataset is divided into three separate splits:

| Split | Fraction | Approximate examples |
|---|---:|---:|
| Training | 70% | 1,045 |
| Validation | 10% | 149 |
| Test | 20% | 300 |
| **Total** | **100%** | **1,494** |

The training split is used to update model parameters. The validation split is used to monitor performance and make development decisions. The test split is held back for a final evaluation after the model and training choices have been settled.

The transcript saves these splits as separate CSV files, such as `train.csv`, `validation.csv`, and `test.csv`.

## 3. Why a Dataset and DataLoader Are Needed

Messages have different lengths. A PyTorch model processes a batch as a tensor, and a regular tensor requires a consistent size along each dimension. Therefore, messages must be converted to equal-length token sequences before they can be stacked into a batch.

### 3.1 Dataset versus DataLoader

These two PyTorch classes have different responsibilities.

**`Dataset` defines how to access one example.** It knows how to read or store the examples and how to return an input-label pair for a requested index.

**`DataLoader` collects examples into batches.** It asks the dataset for individual samples, groups them according to `batch_size`, and can shuffle the training order or load data with worker processes.

A useful mental model:

- `Dataset`: the recipe for retrieving one prepared message and its label.
- `DataLoader`: the tray that collects several prepared messages into one batch.

### 3.2 What one batch should look like

The demonstration uses a batch size of 8 and a common sequence length of 120 tokens.

```text
Input token IDs                         Labels
(batch_size, sequence_length)           (batch_size,)

        8 × 120                            8

[ message 1: 120 token IDs ]               0
[ message 2: 120 token IDs ]               1
[ message 3: 120 token IDs ]               0
[ message 4: 120 token IDs ]               0
[ message 5: 120 token IDs ]               1
[ message 6: 120 token IDs ]               1
[ message 7: 120 token IDs ]               0
[ message 8: 120 token IDs ]               0
```

The label tensor has one class ID per message. It does not have 120 labels per message.

## 4. Converting Messages into GPT-2 Token IDs

Neural networks do not directly consume ordinary text strings. The text is first tokenized and represented as integer token IDs.

### 4.1 Byte-pair tokenization

The workflow uses the GPT-2 encoding provided by `tiktoken`:

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

message = "Congratulations! You have won a prize."
token_ids = tokenizer.encode(message)

print(token_ids)
```

GPT-2 uses byte-pair encoding (BPE), a subword tokenization method. A word does not necessarily correspond to one token. Depending on the text, a word may be represented by one token or several subword tokens.

The result of `tokenizer.encode()` is a Python list of integer IDs. Different messages normally produce lists of different lengths.

### 4.2 Why message lengths must match inside a batch

Suppose three messages produce these token sequences:

```text
Message A: [101, 205, 88]
Message B: [54, 91, 76, 12, 8]
Message C: [42, 19]
```

Their lengths are 3, 5, and 2. They cannot be stacked directly into one rectangular tensor. They must first be transformed to a common length.

## 5. Padding and Truncation

There are two basic operations for making sequences a common length.

### 5.1 Truncating to the shortest message

One possible approach is to cut every message down to the length of the shortest message.

For example, if the shortest message contains 2 tokens, every longer message would be cut to 2 tokens.

**Problem:** This discards information from longer messages. Important details that appear later in a message may disappear. The transcript therefore uses padding rather than truncating every message to the shortest one.

### 5.2 Padding to a common maximum length

Padding adds a special token ID to shorter sequences until they reach a chosen maximum length.

For example, with a maximum length of 5:

```text
Original A: [101, 205, 88]
Padded A:   [101, 205, 88, PAD, PAD]

Original B: [54, 91, 76, 12, 8]
Padded B:   [54, 91, 76, 12, 8]

Original C: [42, 19]
Padded C:   [42, 19, PAD, PAD, PAD]
```

The sequence lengths now match, so the examples can be stacked into a tensor.

If an explicit maximum length is smaller than a message's token count, that message must be truncated:

```python
token_ids = token_ids[:max_length]
```

If it is shorter, it must be padded:

```python
padding_length = max_length - len(token_ids)
token_ids = token_ids + [pad_token_id] * padding_length
```

### 5.3 GPT-2 end-of-text token ID

The transcript uses GPT-2's end-of-text token as the padding value:

```python
pad_token_id = 50256
```

GPT-2's vocabulary has 50,257 entries, with IDs from `0` through `50256`. Therefore, `50256` is a valid token ID and is the GPT-2 end-of-text token.

**Token-ID clarification:** `50256` is the correct ID used in this workflow. `50257` is the vocabulary size, not a valid token ID in this vocabulary.

The end-of-text token is being repurposed as a padding value for this educational dataset. It is not inherently a dedicated padding token. In a production classification pipeline, padding positions should be handled deliberately—for example, with an attention mask and a pooling operation that does not treat padding as message content.

## 6. Implementing the SpamDataset Class

The custom dataset is responsible for:

1. Reading the CSV file.
2. Encoding every message using the tokenizer.
3. Finding or accepting a maximum sequence length.
4. Truncating sequences that exceed the maximum length.
5. Padding shorter sequences.
6. Returning the encoded sequence and class label for an index.

### 6.1 Dataset implementation

The implementation below expects the CSV to contain columns named `Text` and `Label`. Change these names if your CSV uses different column names.

```python
import pandas as pd
import torch
from torch.utils.data import Dataset


class SpamDataset(Dataset):
    def __init__(
        self,
        csv_file,
        tokenizer,
        max_length=None,
        pad_token_id=50256,
        text_column="Text",
        label_column="Label",
    ):
        self.data = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.pad_token_id = pad_token_id

        # Check that the expected columns are present.
        required_columns = {text_column, label_column}
        missing_columns = required_columns.difference(self.data.columns)
        if missing_columns:
            raise ValueError(
                f"CSV is missing required columns: {sorted(missing_columns)}"
            )

        # Convert every message into a list of GPT-2 token IDs.
        self.encoded_texts = [
            self.tokenizer.encode(str(text))
            for text in self.data[text_column]
        ]

        if not self.encoded_texts:
            raise ValueError(f"The dataset in {csv_file!r} is empty.")

        # Use the longest sequence in this split unless a length is supplied.
        if max_length is None:
            self.max_length = max(
                len(token_ids) for token_ids in self.encoded_texts
            )
        else:
            if max_length <= 0:
                raise ValueError("max_length must be a positive integer.")
            self.max_length = int(max_length)

        # Truncate long sequences, then pad short sequences.
        padded_sequences = []
        for token_ids in self.encoded_texts:
            token_ids = token_ids[: self.max_length]
            padding_length = self.max_length - len(token_ids)
            token_ids = token_ids + [self.pad_token_id] * padding_length
            padded_sequences.append(token_ids)

        # A rectangular integer tensor: (number_of_examples, max_length).
        self.encoded_texts = torch.tensor(
            padded_sequences,
            dtype=torch.long,
        )

        # One integer class label for each message.
        self.labels = torch.tensor(
            self.data[label_column].to_numpy(),
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.labels[index]
        return encoded, label
```

### 6.2 The Three Dataset Methods

| Method | Responsibility | Practical meaning |
|---|---|---|
| `__init__()` | Prepares the dataset | Reads the CSV, tokenizes, pads/truncates, and stores tensors. |
| `__len__()` | Returns the number of examples | Lets PyTorch determine how many samples the dataset contains. |
| `__getitem__(index)` | Returns one example | Gives the token-ID tensor and its class label for the requested row. |

For example:

```python
sample_tokens, sample_label = train_dataset[0]

print(sample_tokens.shape)  # (120,)
print(sample_label.shape)   # () — a scalar label
```

A scalar label has shape `()`. When several labels are grouped into a batch, the label tensor has shape `(batch_size,)`.

## 7. Creating the Training, Validation, and Test Datasets

The maximum length is first determined from the training dataset. The same value is then supplied to the validation and test datasets.

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")
```

```python
train_dataset = SpamDataset(
    csv_file="train.csv",
    tokenizer=tokenizer,
    max_length=None,
)

# Reuse the training maximum length for validation and test.
sequence_length = train_dataset.max_length

val_dataset = SpamDataset(
    csv_file="validation.csv",
    tokenizer=tokenizer,
    max_length=sequence_length,
)

test_dataset = SpamDataset(
    csv_file="test.csv",
    tokenizer=tokenizer,
    max_length=sequence_length,
)

print("Sequence length:", sequence_length)
```

In the transcript's run, the longest training message contains 120 tokens. Therefore, the common sequence length is 120 for all three datasets.

Why reuse the training length?

- All three splits produce compatible input shapes.
- The validation and test sets do not independently choose a different shape.
- Messages in validation or test that exceed the training maximum are truncated to the same maximum length.

The GPT-2 model in this project supports a context length of up to 1,024 tokens. A dataset maximum of 120 is below that architecture limit.

## 8. Creating the DataLoaders

A `DataLoader` consumes a dataset and returns batches of samples.

### 8.1 Training DataLoader

```python
from torch.utils.data import DataLoader

batch_size = 8
num_workers = 0

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    drop_last=True,
)
```

The transcript uses:

- `batch_size=8`: eight messages per full batch.
- `shuffle=True`: changes the order of training examples between iterations.
- `num_workers=0`: loads data in the main process, keeping the example simple.
- `drop_last=True`: drops the final incomplete batch if it contains fewer than eight examples.

### 8.2 Validation and test DataLoaders

```python
val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    drop_last=False,
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    drop_last=False,
)
```

Validation and test loaders keep their final incomplete batch so that every evaluation example is included. This is consistent with the transcript's reported counts of 19 validation batches and 38 test batches.

### 8.3 Meaning of DataLoader arguments

| Argument | Meaning | Why it matters |
|---|---|---|
| `dataset` | Dataset to read examples from | Defines the samples and labels. |
| `batch_size` | Number of examples in a batch | Controls how many examples are processed together. |
| `shuffle` | Randomize sample order | Commonly enabled for training, disabled for evaluation. |
| `num_workers` | Number of worker processes used to load data | More workers can parallelize input loading; `0` is simple for small examples. |
| `drop_last` | Discard a final incomplete batch | Useful when fixed-size training batches are desired; normally disabled for evaluation. |

## 9. Inspecting Batch Tensor Shapes

Always inspect a real batch before passing it into the model. This catches mistakes in tokenization, padding, labels, and batching early.

### 9.1 Input and label shapes

```python
for input_batch, label_batch in train_loader:
    print("Input batch shape:", input_batch.shape)
    print("Label batch shape:", label_batch.shape)
    break
```

Expected shapes from the transcript's configuration:

```text
Input batch shape: torch.Size([8, 120])
Label batch shape: torch.Size([8])
```

Meaning:

- `8`: eight SMS messages in the batch.
- `120`: 120 token IDs per message after padding/truncation.
- The label shape `(8,)`: one class label for each of the eight messages.

The input tensor contains token IDs. The label tensor contains only `0` or `1`.

### 9.2 Number of batches

With 1,045 training examples and a batch size of 8:

- `drop_last=True` gives `floor(1045 / 8) = 130` complete batches.
- Five remaining training examples are dropped in that epoch.

For validation and test, `drop_last=False` retains the final smaller batch:

- Validation: `ceil(149 / 8) = 19` batches.
- Test: `ceil(300 / 8) = 38` batches.

| Split | Examples | Batch size | `drop_last` | Batches |
|---|---:|---:|---|---:|
| Training | 1,045 | 8 | `True` | 130 |
| Validation | 149 | 8 | `False` | 19 |
| Test | 300 | 8 | `False` | 38 |

Check the counts in code:

```python
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))
```

Expected output:

```text
Training batches: 130
Validation batches: 19
Test batches: 38
```

A `DataLoader` is an iterable that yields one batch at a time. `len(train_loader)` reports the number of batches, not the number of messages and not one tensor containing the entire loader.

## 10. Complete Data Preparation Pipeline

The following brings the main steps together. It assumes that the three CSV files have already been created and contain `Text` and `Label` columns.

```python
import tiktoken
from torch.utils.data import DataLoader

# 1. Load the GPT-2 tokenizer.
tokenizer = tiktoken.get_encoding("gpt2")

# 2. Create the training dataset and infer its maximum length.
train_dataset = SpamDataset(
    csv_file="train.csv",
    tokenizer=tokenizer,
    max_length=None,
)

# 3. Use the training maximum length for validation and test.
max_length = train_dataset.max_length

val_dataset = SpamDataset(
    csv_file="validation.csv",
    tokenizer=tokenizer,
    max_length=max_length,
)

test_dataset = SpamDataset(
    csv_file="test.csv",
    tokenizer=tokenizer,
    max_length=max_length,
)

# 4. Create the DataLoaders.
batch_size = 8
num_workers = 0

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    drop_last=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    drop_last=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    drop_last=False,
)

# 5. Inspect the first training batch.
input_batch, label_batch = next(iter(train_loader))

print("Maximum sequence length:", max_length)
print("Input batch shape:", input_batch.shape)
print("Label batch shape:", label_batch.shape)
print("Number of training batches:", len(train_loader))
print("Number of validation batches:", len(val_loader))
print("Number of test batches:", len(test_loader))
```

This code prepares the batches. It does **not** initialize the GPT-2 model, attach a classification head, train the model, or calculate classification metrics. Those steps come later in the project.

## 11. Common Mistakes and Important Clarifications

### Mistake 1: Confusing the vocabulary size with the padding token ID

For GPT-2:

- Vocabulary size: `50257`.
- Valid token IDs: `0` through `50256`.
- End-of-text token ID used here for padding: `50256`.

Using `50257` as a token ID would be out of range for a vocabulary with 50,257 entries.

### Mistake 2: Padding before tokenization

Padding is performed on token-ID sequences, not on raw character strings. The correct order is:

```text
Text -> tokenizer -> token IDs -> truncate/pad -> tensor
```

### Mistake 3: Padding and truncating in the wrong order

First truncate to the maximum length, then calculate how many padding IDs are needed. Otherwise, a long sequence could produce a negative padding length.

### Mistake 4: Computing a different maximum length for every split

The transcript determines the maximum length from the training data and passes that value to validation and test. This keeps the sequence dimension consistent and prevents evaluation splits from determining the training input length.

### Mistake 5: Returning labels as strings or floating-point values

For a conventional two-class `CrossEntropyLoss` classifier, labels should be integer class indices, usually `torch.long`, with values `0` and `1`.

### Mistake 6: Assuming `DataLoader` changes the data itself

The dataset defines how one example is prepared and returned. The DataLoader groups those examples into batches and handles iteration, ordering, and worker processes.

### Important implementation note: using end-of-text as padding

The example uses GPT-2's end-of-text token as a convenient padding ID. However, an end-of-text token and a padding token have different semantic roles. A robust model should receive an attention mask or otherwise exclude padded positions from any sequence pooling or classification computation that should ignore padding.

### Important evaluation note: keep the test set untouched

Use training batches for parameter updates and validation batches for monitoring during development. Do not repeatedly tune the model based on test results; reserve the test split for final evaluation.

## 12. Key Takeaways

1. A PyTorch `Dataset` defines how one message and its label are prepared and retrieved.
2. A PyTorch `DataLoader` groups those samples into batches.
3. GPT-2 BPE tokenization converts each SMS message into a list of token IDs.
4. Padding and truncation make each input sequence the same length so batches can be represented as tensors.
5. This implementation uses GPT-2's end-of-text token ID `50256` as its padding value.
6. Each classification example returns an input sequence and one class label; the target is not a shifted next-token sequence.
7. With batch size 8 and sequence length 120, a full input batch has shape `(8, 120)` and its label batch has shape `(8,)`.
8. Training uses `drop_last=True` in the demonstrated setup, while validation and test retain their final incomplete batches.

The data pipeline is now ready for the next stage: loading the pre-trained GPT-2 weights, adapting the model for classification, and attaching a classification output head.

## References

- Source transcript: “Dataloaders in LLM Classification Finetuning | Python Coding | Hands on LLM project” — https://2outube.com/watch?v=f6zqClXOh7Y
- PyTorch Dataset and DataLoader documentation: https://pytorch.org/docs/stable/data.html
- `tiktoken` repository: https://github.com/openai/tiktoken
- UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
