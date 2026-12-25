# DataLoaders in LLM Instruction Fine-Tuning

## Table of Contents

- [1. Where DataLoaders Fit in Instruction Fine-Tuning](#1-where-dataloaders-fit-in-instruction-fine-tuning)
- [2. Dataset vs. DataLoader](#2-dataset-vs-dataloader)
- [3. What the DataLoader Receives](#3-what-the-dataloader-receives)
- [4. Why a Custom Collation Function Is Needed](#4-why-a-custom-collation-function-is-needed)
- [5. Selecting the Compute Device](#5-selecting-the-compute-device)
- [6. Using `functools.partial`](#6-using-functoolspartial)
- [7. Building the Training, Validation, and Test DataLoaders](#7-building-the-training-validation-and-test-dataloaders)
- [8. Understanding the Batch Tensors](#8-understanding-the-batch-tensors)
- [9. Why Sequence Length Changes Between Batches](#9-why-sequence-length-changes-between-batches)
- [10. Iterating Through a DataLoader](#10-iterating-through-a-dataloader)
- [11. Device Transfer: Important Practical Detail](#11-device-transfer-important-practical-detail)
- [12. Complete Example](#12-complete-example)
- [13. Common Mistakes](#13-common-mistakes)
- [14. Key Takeaways](#14-key-takeaways)
- [15. Glossary](#15-glossary)
- [References](#references)

---

## 1. Where DataLoaders Fit in Instruction Fine-Tuning

Instruction fine-tuning teaches a pre-trained language model to respond to instructions by training it on examples containing an instruction, optional context, and a desired response.

The data preparation pipeline in this project has three stages:

1. **Download and format the dataset.** Each record is converted into the selected prompt template (the previous stage used the Alpaca-style template).
2. **Create tokenized batches.** Text is converted into GPT-2 token IDs, sequences are padded within each batch, targets are shifted for next-token prediction, and padding positions in the targets are ignored by the loss.
3. **Create DataLoaders.** A DataLoader provides those batches one at a time to the training, validation, or testing code.

The dataset described in the source contains 1,100 instruction examples. Its split is 85% training (935 examples), 5% validation (55 examples), and 10% testing (110 examples). The selected batch size is 8.

### Overall data flow

```text
Instruction / input / response records
                  |
                  v
          Prompt formatting
                  |
                  v
             Tokenization
                  |
                  v
         InstructionDataset
                  |
                  v
          PyTorch DataLoader
                  |
                  v
           Custom collate_fn
                  |
      +-----------+-----------+
      |                       |
      v                       v
  Input batch             Target batch
   (B, T)                   (B, T)
      |                       |
      +-----------+-----------+
                  v
          Training or evaluation
```

Here, `B` is the number of examples in a batch and `T` is the padded sequence length for that particular batch.

## 2. Dataset vs. DataLoader

These two PyTorch components have different responsibilities.

### Dataset

A Dataset defines **what one example looks like** and how to retrieve it by index.

In this project, the `InstructionDataset` prepared in the previous stage stores tokenized instruction examples. Conceptually:

```python
sample = dataset[0]
# Example shape at this stage: a one-dimensional list of token IDs
```

The Dataset does not need to combine several examples into a rectangular batch.

### DataLoader

A DataLoader defines **how examples are collected and delivered** during iteration. It can choose the sample order, group samples into batches, and call a custom collation function to combine them.

```python
for input_batch, target_batch in train_loader:
    # Use this batch for one training step
    ...
```

A useful real-world analogy:

- The Dataset is a shelf containing individual prepared items.
- The DataLoader is the process that collects a selected number of items and delivers them together as a batch.

The DataLoader is iterable. Each iteration yields the next batch; the training loop does not need to manually retrieve and combine individual dataset entries.

## 3. What the DataLoader Receives

The DataLoader is created from an `InstructionDataset` instance. That dataset has already:

- combined the instruction and optional input using the chosen prompt template;
- appended the expected response;
- tokenized the complete training text into GPT-2 token IDs.

The custom collation function from the previous batching stage is responsible for assembling the examples in a batch. It performs dynamic padding and creates the shifted targets.

The important distinction is:

- **Dataset item:** one variable-length sequence of token IDs.
- **DataLoader batch:** a pair of two-dimensional tensors, `input_batch` and `target_batch`.

The DataLoader does not itself know the meaning of the instruction or response. It delegates batch construction to `collate_fn`.

## 4. Why a Custom Collation Function Is Needed

Natural-language prompts have different lengths. For example, one prompt might tokenize into 61 tokens while another becomes 76 tokens.

A standard batch tensor must be rectangular. Therefore, examples in the same batch need equal sequence lengths. The custom `collate_fn` used in the project:

1. receives the individual token-ID sequences selected for one batch;
2. finds the longest sequence in that batch;
3. pads shorter sequences with GPT-2's end-of-text token ID, `50256`;
4. constructs targets by shifting the padded sequences one token to the left relative to the inputs (the targets are the next-token labels);
5. replaces extra padding positions in the target tensor with `-100`, so they do not contribute to cross-entropy loss;
6. returns the input and target tensors.

The end-of-text token also serves as the padding token in this specific implementation. It is important to distinguish its two uses:

- One retained end-of-text token is a real sequence-ending target that teaches the model when a completion ends.
- Additional copies inserted only to make batch rows equal length are padding and should be ignored by the loss.

`-100` is not a vocabulary token. It is a target-label sentinel that PyTorch's cross-entropy loss ignores by default (`ignore_index=-100`).

### Dynamic padding happens per batch

Padding is not necessarily performed once for the entire dataset. The collate function calculates the longest sequence in the **current batch**, so each batch can have a different `T`.

For example:

| Batch | Batch size (`B`) | Longest sequence (`T`) | Input shape | Target shape |
|---|---:|---:|---:|---:|
| First batch | 8 | 61 | `(8, 61)` | `(8, 61)` |
| Second batch | 8 | 76 | `(8, 76)` | `(8, 76)` |

The transcript reports these shapes as examples from the run. They are not fixed dimensions guaranteed for every dataset or run.

## 5. Selecting the Compute Device

The source demonstrates CPU execution and mentions CUDA GPUs and Apple's MPS backend as alternatives.

A simple device-selection pattern is:

```python
import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")
```

**Meaning:** A device tells PyTorch where tensors and model computations should run.

**Real example:** If CUDA is available, the model can run on an NVIDIA GPU. Otherwise, this example tries Apple's MPS backend and finally falls back to the CPU.

**How it works:** The checks run in order. The first available backend is selected and represented by a `torch.device` object.

**Why it matters:** A model and the tensors used in its computation generally need to be on compatible devices. A CPU tensor cannot be directly combined with a CUDA model parameter in an ordinary tensor operation.

The transcript's demonstration uses the CPU. The `device` variable is also passed as an argument to the custom collate function in its implementation.

## 6. Using `functools.partial`

The custom collate function needs configuration values such as the target device, the maximum permitted sequence length, the padding token ID, and the loss ignore index. Instead of passing these manually every time, the project uses `partial` to create a configured version of the function.

`partial` comes from Python's standard-library module `functools` (not from PyTorch).

```python
from functools import partial

configured_collate_fn = partial(
    custom_collate_fn,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=1024,
    device="cpu",
)
```

This creates a callable that remembers the supplied keyword arguments. The DataLoader can then call it with the batch alone:

```python
batch = configured_collate_fn(list_of_examples)
```

In the source project, the context length is 1,024 tokens. The collate function uses this limit to keep model inputs within the model's context window.

## 7. Building the Training, Validation, and Test DataLoaders

Create one DataLoader for each split. All three use the same dataset and collation logic, but each receives a different split.

The transcript specifies:

- batch size: `8`;
- allowed maximum sequence length: `1024`;
- CPU as the device used in the demonstrated run;
- the same custom collation procedure for training, validation, and test data.

A readable setup is:

```python
from torch.utils.data import DataLoader
from functools import partial

batch_size = 8

collate_fn = partial(
    custom_collate_fn,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=1024,
    device="cpu",
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    collate_fn=collate_fn,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    collate_fn=collate_fn,
    shuffle=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    collate_fn=collate_fn,
    shuffle=False,
)
```

`train_dataset`, `val_dataset`, and `test_dataset` are assumed to be instances of the `InstructionDataset` class created in the previous stage. The custom collate function is the one built in the preceding batching stage.

### Why shuffle only the training split?

Shuffling training examples changes the order in which the model sees them and helps avoid learning from a fixed ordering of examples. Validation and test data are normally kept in a stable order because their purpose is to measure model performance consistently, not to update model parameters.

The transcript focuses on the DataLoader construction and batch shapes; it does not spell out every optional DataLoader argument. The `shuffle` choices above are the usual training/evaluation configuration rather than a claim that every argument was shown in the source.

### Number of batches

With 935 training examples, 55 validation examples, 110 test examples, and batch size 8, the number of batches depends on `drop_last`:

| Split | Examples | Batches if `drop_last=False` |
|---|---:|---:|
| Training | 935 | 117 |
| Validation | 55 | 7 |
| Testing | 110 | 14 |

With the default `drop_last=False`, the final batch can be smaller than 8. For example, the training split has 116 full batches plus one final batch of 7 examples. Setting `drop_last=True` would discard that incomplete batch; do so only when that behavior is intended.

## 8. Understanding the Batch Tensors

When iterating over the training DataLoader, each yielded item is a pair:

```python
input_batch, target_batch = next(iter(train_loader))

print(input_batch.shape)
print(target_batch.shape)
```

Both tensors have the shape:

```text
(batch_size, sequence_length)
```

For the first batch described in the transcript:

```text
input_batch:  (8, 61)
target_batch: (8, 61)
```

Interpretation:

- `8` is the batch size: eight instruction examples are processed together.
- `61` is the padded token sequence length for that particular batch.
- The target tensor is aligned position-by-position with the input tensor and contains the next-token labels.

For causal language-model training, the model predicts a vocabulary-sized logit vector at each sequence position. The training loss compares those predictions with the corresponding target token IDs. Positions whose target is `-100` are skipped by cross-entropy loss.

### Why does the next batch have a different shape?

The transcript reports a second batch shaped `(8, 76)`. Its eight examples included a longer prompt than the longest prompt in the first batch. The custom collate function padded the second batch to 76 tokens.

This is expected with dynamic per-batch padding. The batch size stays 8, but the sequence dimension can change from batch to batch.

## 9. Why Sequence Length Changes Between Batches

The collate function finds the longest item independently for each batch. It does not need to pad every sample in the entire dataset to the length of the longest sample in the whole dataset.

This reduces unnecessary padding. For example, if one batch has a maximum length of 61 and another has a maximum length of 76, the model processes tensors of `(8, 61)` and `(8, 76)` respectively instead of padding both batches to 76.

The maximum allowed length of 1,024 acts as a cap. Any longer sample must be truncated by the dataset/collate implementation so the model does not receive a sequence beyond its context limit. Truncation can remove content, so the chosen limit should be deliberate.

## 10. Iterating Through a DataLoader

A DataLoader can be used directly in a `for` loop:

```python
for batch_index, (input_batch, target_batch) in enumerate(train_loader):
    print("Batch:", batch_index)
    print("Inputs:", input_batch.shape)
    print("Targets:", target_batch.shape)
```

Each iteration yields the next pair of tensors. In a training loop, the same structure is used, but the tensors are passed through the model and loss function rather than just printed.

To access the second batch:

```python
iterator = iter(train_loader)
first_batch = next(iterator)
second_batch = next(iterator)

input_batch, target_batch = second_batch
```

The row index selects an example within a batch. For example, `input_batch[1]` is the second prompt in that batch, and `target_batch[1]` contains its aligned next-token targets.

## 11. Device Transfer: Important Practical Detail

The transcript places tensor device transfer inside its custom collate function and explains this as a way to keep transfer work outside the model's training step.

There is an important implementation nuance:

- With `num_workers=0` (the default), the collate function runs in the main process. Moving tensors to a GPU there is not automatically a background operation; it can still block the caller.
- With worker processes (`num_workers>0`), collate work can run in worker processes, but returning CUDA tensors from DataLoader workers is generally discouraged and can cause multiprocessing/CUDA problems.

For most GPU training pipelines, a safer and more flexible pattern is to have the collate function return CPU tensors, optionally use pinned memory, and transfer each batch to the selected device in the training process.

For example:

```python
# Configure the collate function to return CPU tensors.
collate_fn = partial(
    custom_collate_fn,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=1024,
    device="cpu",
)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    collate_fn=collate_fn,
    shuffle=True,
    pin_memory=(device.type == "cuda"),
)

for input_batch, target_batch in train_loader:
    input_batch = input_batch.to(device, non_blocking=True)
    target_batch = target_batch.to(device, non_blocking=True)
    # Continue with the model forward pass and loss calculation.
```

`pin_memory=True` can improve host-to-GPU transfer throughput when using CUDA. `non_blocking=True` can enable asynchronous transfer when the source memory and device support it. These options are optimizations, not requirements, and should be measured on the actual hardware.

For a CPU-only run, keep the tensors on CPU and omit the pinned-memory optimization.

## 12. Complete Example

The following compact example shows how the DataLoaders fit together. It assumes the `InstructionDataset` and `custom_collate_fn` implementations from the previous two stages already exist.

```python
import torch
from functools import partial
from torch.utils.data import DataLoader

# Select an available compute device.
if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

batch_size = 8
context_length = 1024

# Keep collation on CPU. The training loop can transfer batches to the device.
collate_fn = partial(
    custom_collate_fn,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=context_length,
    device="cpu",
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    collate_fn=collate_fn,
    shuffle=True,
    pin_memory=(device.type == "cuda"),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    collate_fn=collate_fn,
    shuffle=False,
    pin_memory=(device.type == "cuda"),
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    collate_fn=collate_fn,
    shuffle=False,
    pin_memory=(device.type == "cuda"),
)

# Inspect one batch from the training loader.
input_batch, target_batch = next(iter(train_loader))
print("Device:", device)
print("Input shape:", input_batch.shape)
print("Target shape:", target_batch.shape)
print("Input dtype:", input_batch.dtype)
print("Target dtype:", target_batch.dtype)
```

Expected properties:

- `input_batch` and `target_batch` are two-dimensional integer tensors.
- Both tensors have the same shape.
- The first dimension is at most 8 (the final batch may be smaller).
- The sequence-length dimension can differ between batches, but it must not exceed the configured context limit.
- The targets contain `-100` at padding positions that should not contribute to the loss.

## 13. Common Mistakes

### 1. Confusing Dataset and DataLoader

A Dataset retrieves one example. A DataLoader groups examples and provides batches. They are related, but they are not interchangeable.

### 2. Forgetting the custom collation function

If variable-length token sequences are passed to the default collation function, PyTorch may fail to stack them because their lengths differ. The custom `collate_fn` performs the padding and target construction required by this project.

### 3. Assuming every batch has the same sequence length

Dynamic padding means the sequence length is selected per batch. A batch shaped `(8, 61)` can be followed by `(8, 76)`.

### 4. Treating `50256` and `-100` as the same kind of token

`50256` is a real GPT-2 vocabulary token (end-of-text). `-100` is not a GPT-2 token; it is the loss ignore index used in target labels.

### 5. Masking the real end-of-text target

The intended scheme retains one end-of-text target so the model can learn when a completion ends, while masking additional padding copies. Masking every `50256` target would also remove the end-of-sequence training signal.

### 6. Moving a model and its batches to different devices

The model parameters and input tensors must be on compatible devices when the model runs. Decide where batches are transferred and apply that choice consistently.

### 7. Treating the example shapes as fixed

The `(8, 61)` and `(8, 76)` shapes are observed examples, not guaranteed constants. Different records, tokenizers, batch order, or context limits can produce different sequence lengths.

## 14. Key Takeaways

- A Dataset defines how one prepared example is retrieved; a DataLoader provides batches of examples.
- The project uses a batch size of 8 and a maximum context length of 1,024 tokens.
- A custom `collate_fn` is needed because instruction prompts have different token lengths.
- Padding is performed dynamically within each batch, so sequence lengths can vary across batches.
- Each DataLoader iteration yields an input tensor and a target tensor with matching `(B, T)` shapes.
- Training, validation, and test splits each receive their own DataLoader.
- Device placement should be handled deliberately. For typical GPU training, CPU collation followed by transfer in the training process is a robust default.

## 15. Glossary

| Term | Meaning |
|---|---|
| Dataset | An object that retrieves individual prepared examples. |
| DataLoader | An iterable that groups dataset examples into batches. |
| Batch size | Number of examples collected in one batch. |
| `collate_fn` | A function that combines a list of examples into a batch. |
| Dynamic padding | Padding sequences to the longest sequence in the current batch. |
| Context length | Maximum number of input tokens the model can process in one sequence. |
| Token ID | Integer ID representing a token in the tokenizer vocabulary. |
| `50256` | GPT-2 end-of-text token ID, reused as the padding token in this project. |
| `-100` | Default PyTorch cross-entropy ignore index for target labels. |
| `partial` | A Python helper that creates a callable with some arguments pre-filled. |
| CUDA | NVIDIA's GPU computing platform supported by PyTorch. |
| MPS | Apple's Metal-based acceleration backend supported by PyTorch. |

## References

- Source: “Dataloaders in Instruction Fine-tuning” — https://2outube.com/watch?v=egFqsJQ9kuY
- [PyTorch `DataLoader` documentation](https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader)
- [PyTorch `CrossEntropyLoss` documentation](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [Python `functools.partial` documentation](https://docs.python.org/3/library/functools.html#functools.partial)
