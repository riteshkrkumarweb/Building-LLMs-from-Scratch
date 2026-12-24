# Data Batching in LLM Instruction Fine-Tuning

## Table of Contents

- [1. Overview](#1-overview)
- [2. Where Batching Fits in the Instruction Fine-Tuning Pipeline](#2-where-batching-fits-in-the-instruction-fine-tuning-pipeline)
- [3. Why Batching Is Necessary](#3-why-batching-is-necessary)
- [4. The Five-Step Batching Workflow](#4-the-five-step-batching-workflow)
  - [4.1 Format Each Example with the Alpaca Prompt Template](#41-format-each-example-with-the-alpaca-prompt-template)
  - [4.2 Tokenize the Complete Prompt and Response](#42-tokenize-the-complete-prompt-and-response)
  - [4.3 Dynamically Pad Sequences Within Each Batch](#43-dynamically-pad-sequences-within-each-batch)
  - [4.4 Create Next-Token Targets by Shifting](#44-create-next-token-targets-by-shifting)
  - [4.5 Ignore Extra Padding in the Loss](#45-ignore-extra-padding-in-the-loss)
- [5. Understanding the Input and Target Alignment](#5-understanding-the-input-and-target-alignment)
- [6. Implementation](#6-implementation)
  - [6.1 Imports and Constants](#61-imports-and-constants)
  - [6.2 Alpaca Formatting Function](#62-alpaca-formatting-function)
  - [6.3 Instruction Dataset Class](#63-instruction-dataset-class)
  - [6.4 Custom Collate Function](#64-custom-collate-function)
- [7. Walk-Through with a Small Batch](#7-walk-through-with-a-small-batch)
- [8. Why the Ignore Index Is -100](#8-why-the-ignore-index-is-100)
- [9. Padding Masking vs. Instruction Masking](#9-padding-masking-vs-instruction-masking)
- [10. Tensor Shapes and Data Flow](#10-tensor-shapes-and-data-flow)
- [11. Common Mistakes](#11-common-mistakes)
- [12. Practical Checks](#12-practical-checks)
- [13. Key Takeaways](#13-key-takeaways)
- [14. Glossary](#14-glossary)
- [References](#references)

---

## 1. Overview

Instruction fine-tuning trains a pre-trained language model on examples containing an instruction and a desired response. Before these examples can be processed efficiently in batches, each text example must be converted into token IDs and aligned to a common sequence length.

This note explains how to construct those batches for GPT-2-style causal language-model training. It follows the dataset and Alpaca-format workflow introduced in the previous stage and focuses on the custom batching logic.

The central idea is:

1. Format each record as one complete prompt followed by its expected response.
2. Convert that text into token IDs.
3. Pad examples in the same batch to a common length.
4. Shift the token sequence to create next-token targets.
5. Replace extra padding labels with `-100` so they do not contribute to cross-entropy loss.

The transcript uses the GPT-2 tokenizer and its end-of-text token:

| Item | Value |
|---|---:|
| GPT-2 vocabulary size | `50,257` |
| End-of-text token ID | `50,256` |
| Padding token used in this workflow | `50,256` |
| Cross-entropy ignore index | `-100` |

**Important distinction:** GPT-2 does not have a separate dedicated padding token in this setup. The end-of-text token is reused for padding, while `-100` is used only in the target tensor to mark positions that should be ignored by the loss function.

## 2. Where Batching Fits in the Instruction Fine-Tuning Pipeline

The project uses an instruction dataset containing 1,100 instruction/input/output records. The data was formatted with the Alpaca-style template and split into:

| Split | Fraction | Records |
|---|---:|---:|
| Training | 85% | 935 |
| Testing | 10% | 110 |
| Validation | 5% | 55 |
| **Total** | **100%** | **1,100** |

The batching stage transforms the formatted records into pairs of tensors that a causal language model can consume:

- `input_ids`: tokens supplied to the model.
- `target_ids`: the next-token labels used to calculate the training loss.

The resulting tensors have matching batch and sequence dimensions. The vocabulary dimension appears later in the model's logits, not in the input or target ID tensors.

## 3. Why Batching Is Necessary

A tokenizer converts text into a sequence of integer token IDs. Different prompts and responses contain different numbers of tokens, so their encoded sequences normally have different lengths.

For example:

```text
Example A: [10, 11, 12, 13, 14]  -> 5 tokens
Example B: [20, 21]             -> 2 tokens
Example C: [30, 31, 32]         -> 3 tokens
```

A dense tensor requires each row to contain the same number of elements. These three sequences therefore cannot be stacked directly into one rectangular tensor.

**Padding** solves this problem by appending a chosen token ID to shorter sequences until every sequence in the batch has the same length.

The transcript uses dynamic, per-batch padding:

- Find the longest sequence in the current batch.
- Pad only the shorter sequences in that batch.
- Repeat the process independently for the next batch.

This avoids padding every example in the entire dataset to one global maximum length. It can reduce unnecessary padding, especially when examples vary significantly in length.

## 4. The Five-Step Batching Workflow

### 4.1 Format Each Example with the Alpaca Prompt Template

Each source record contains three fields:

- `instruction`: what the model is being asked to do.
- `input`: optional context for the instruction.
- `output`: the expected response.

An example with an input might look like this:

```python
{
    "instruction": "Translate the following sentence into French.",
    "input": "Where is the nearest restaurant?",
    "output": "Où est le restaurant le plus proche ?"
}
```

An example without a separate input might look like this:

```python
{
    "instruction": "What is the capital of Indonesia?",
    "input": "",
    "output": "The capital of Indonesia is Jakarta."
}
```

The Alpaca-style format places the instruction and optional input inside a consistent prompt template. The expected output is appended after a response marker.

Conceptually, a complete training example has this structure:

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Translate the following sentence into French.

### Input:
Where is the nearest restaurant?

### Response:
Où est le restaurant le plus proche ?
```

When the `input` field is empty, the `### Input:` section is omitted. The instruction and response are still included.

### 4.2 Tokenize the Complete Prompt and Response

The complete formatted text is encoded with the GPT-2 byte-pair encoding tokenizer, accessed through `tiktoken`.

```python
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

text = "Hello, how are you?"
token_ids = tokenizer.encode(text)

print(token_ids)
```

The tokenizer does not return one integer per word. It splits text into tokens according to its learned byte-pair encoding vocabulary. A token may represent a complete word, part of a word, punctuation, whitespace, or another byte sequence.

The dataset class tokenizes the entire formatted text, including the response. This is important: the response is already part of the sequence, and next-token prediction will teach the model to continue from the instruction and input into the response.

### 4.3 Dynamically Pad Sequences Within Each Batch

After tokenization, examples can have different lengths. The collate function finds the longest sequence in the current batch and pads the others with token ID `50256`.

The padding token is GPT-2's end-of-text token:

```python
pad_token_id = 50256
```

The transcript's implementation uses a small extra step: it first appends one `50256` token to every sequence, then pads all sequences to the same total length. This makes it possible to create shifted targets by slicing the padded sequence.

For a sequence of length $L$, the collate function temporarily creates a sequence of length $L+1` before stacking examples. The extra final token provides the target for the last real token in the original sequence.

### 4.4 Create Next-Token Targets by Shifting

A causal language model is trained to predict the next token in a sequence.

If the token sequence is:

```text
Input sequence:  [10, 11, 12, 13, 50256]
```

then the aligned tensors are:

```text
Model input:     [10, 11, 12, 13]
Target sequence: [11, 12, 13, 50256]
```

The model receives the token at each position and is trained to predict the following token. In compact form:

$$
X = [t_0, t_1, \ldots, t_{T-1}]
$$

$$
Y = [t_1, t_2, \ldots, t_T]
$$

The target is therefore the input sequence shifted left by one position relative to the extended sequence. Equivalently, it is often described as creating next-token labels by shifting the sequence by one.

This is the same causal next-token prediction objective used during language-model pre-training. Instruction fine-tuning changes the training examples, not the basic autoregressive prediction mechanism.

**Why is the complete prompt part of the input and target?** The model must learn the sequence structure: after reading the instruction and any context, it should continue by generating the desired response. The response is not supplied as a separate class label; it is the continuation of the same token sequence.

### 4.5 Ignore Extra Padding in the Loss

Because the end-of-text token ID is reused as padding, target rows for shorter examples contain multiple `50256` values:

- The first `50256` after the actual text marks the intended end of the example. It should remain a valid target so the model learns when to stop.
- Any additional `50256` values exist only because the row was padded to match the longest sequence in the batch. They should not affect the loss.

The extra padding labels are replaced with `-100`:

```python
ignore_index = -100
```

PyTorch's cross-entropy loss uses `ignore_index=-100` by default. A target position with this value is excluded from the loss calculation.

The input tensor is not changed by this replacement. Only the target tensor is modified.

## 5. Understanding the Input and Target Alignment

Consider the following sequence:

```text
Token sequence:  A  B  C  D  EOT
```

The training pairs are:

| Position | Context given to the model | Token to predict |
|---:|---|---|
| 1 | `A` | `B` |
| 2 | `A B` | `C` |
| 3 | `A B C` | `D` |
| 4 | `A B C D` | `EOT` |

The model is not trained only on the response string in this baseline approach. It receives the formatted prompt and response as one concatenated sequence. The target tensor is the shifted version of that sequence, so the loss is calculated on the instruction, optional input, response, and the end-of-text marker, except for extra padding positions.

This explains why the target is not simply a separate copy of the response. The model learns the response by learning to predict the next token across the whole concatenated sequence.

## 6. Implementation

The following implementation makes the transcript's workflow explicit and uses a safe tensor-indexing method for identifying padding positions.

### 6.1 Imports and Constants

```python
import torch
from torch.utils.data import Dataset
import tiktoken

PAD_TOKEN_ID = 50256
IGNORE_INDEX = -100
```

- `Dataset` provides the interface for storing and retrieving encoded examples.
- `tiktoken` supplies the GPT-2 tokenizer.
- `PAD_TOKEN_ID` is the GPT-2 end-of-text token reused for padding.
- `IGNORE_INDEX` marks target positions that must not contribute to cross-entropy loss.

### 6.2 Alpaca Formatting Function

```python
def format_input(entry: dict) -> str:
    """Format one instruction record as an Alpaca-style prompt."""

    instruction_text = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )

    input_text = entry.get("input", "")
    if input_text and input_text.strip():
        instruction_text += f"\n\n### Input:\n{input_text}"

    return instruction_text
```

The function always includes the instruction. It includes the separate input section only when the record contains a non-empty input.

### 6.3 Instruction Dataset Class

```python
class InstructionDataset(Dataset):
    """Store complete instruction-plus-response examples as token IDs."""

    def __init__(self, data: list[dict], tokenizer):
        self.encoded_texts = []

        for entry in data:
            prompt = format_input(entry)
            response = f"\n\n### Response:\n{entry['output']}"
            full_text = prompt + response

            token_ids = tokenizer.encode(full_text)
            self.encoded_texts.append(token_ids)

    def __len__(self) -> int:
        return len(self.encoded_texts)

    def __getitem__(self, index: int) -> list[int]:
        return self.encoded_texts[index]
```

**How it works:**

1. The constructor receives a list of instruction records and a tokenizer.
2. Each record is converted into the Alpaca prompt format.
3. The expected response is appended after `### Response:`.
4. The full string is tokenized.
5. The token IDs are stored in `self.encoded_texts`.
6. `__getitem__` returns one variable-length token list. Padding is delayed until a batch is formed.

This class deliberately does not create a rectangular tensor. Different examples can have different lengths until the collate function combines them.

### 6.4 Custom Collate Function

PyTorch's `DataLoader` uses a collate function to combine individual dataset items into a batch. The custom function below performs dynamic padding and creates the shifted target tensor.

```python
def custom_collate_fn(
    batch: list[list[int]],
    pad_token_id: int = PAD_TOKEN_ID,
    ignore_index: int = IGNORE_INDEX,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch, create next-token targets, and mask extra padding labels."""

    if not batch:
        raise ValueError("The batch must contain at least one example.")

    if any(len(token_ids) == 0 for token_ids in batch):
        raise ValueError("Every example must contain at least one token.")

    # Reserve one additional position for the end-of-text target.
    batch_max_length = max(len(token_ids) for token_ids in batch) + 1

    inputs_list = []
    targets_list = []

    for token_ids in batch:
        # Copy the list so the dataset's stored sequence is not modified.
        sequence = list(token_ids)

        # Append one EOT token. This becomes the valid end-of-example target.
        sequence.append(pad_token_id)

        # Pad this sequence to the longest extended sequence in the batch.
        padding_length = batch_max_length - len(sequence)
        padded = sequence + [pad_token_id] * padding_length

        # Shift by one position to construct next-token input/target pairs.
        input_ids = torch.tensor(padded[:-1], dtype=torch.long)
        target_ids = torch.tensor(padded[1:], dtype=torch.long)

        # Find all EOT positions in the target. Keep the first one (the
        # intended end-of-example target) and ignore later padding positions.
        eot_positions = torch.nonzero(
            target_ids == pad_token_id,
            as_tuple=True,
        )[0]

        if eot_positions.numel() > 1:
            target_ids[eot_positions[1:]] = ignore_index

        inputs_list.append(input_ids)
        targets_list.append(target_ids)

    # All rows now have the same length, so they can be stacked.
    inputs_tensor = torch.stack(inputs_list).to(device)
    targets_tensor = torch.stack(targets_list).to(device)

    return inputs_tensor, targets_tensor
```

**Why append one token before padding?** It guarantees that every original sequence has a next-token target for its final real token. The first appended `50256` becomes the end-of-text target. Any further `50256` values are only padding and are ignored in the target tensor.

**Why use `torch.nonzero(..., as_tuple=True)[0]`?** It returns a one-dimensional tensor of matching positions. This avoids a common shape edge case with `.squeeze()`, which can turn a one-element result into a scalar tensor.

**Device note:** Keeping collation on the CPU is a practical default, especially when DataLoader workers are used. The training loop can move each batch to the accelerator with `.to(device)` before the forward pass. The `device` argument is retained here to make the destination explicit, but use CPU collation when using worker processes unless you have a reason to move tensors earlier.

## 7. Walk-Through with a Small Batch

Use three simplified sequences:

```python
batch = [
    [10, 11, 12, 13, 14],
    [20, 21],
    [30, 31, 32],
]
```

The longest original sequence has five tokens. The collate function reserves one extra position, so the padded extended length is six.

### Step 1: Append the end-of-text token and pad

```text
Example A: [10, 11, 12, 13, 14, 50256]
Example B: [20, 21, 50256, 50256, 50256, 50256]
Example C: [30, 31, 32, 50256, 50256, 50256]
```

### Step 2: Split each row into input and target

The input uses every position except the final one. The target uses every position except the first one.

```text
Inputs:
A: [10, 11, 12, 13, 14]
B: [20, 21, 50256, 50256, 50256]
C: [30, 31, 32, 50256, 50256]

Targets before masking:
A: [11, 12, 13, 14, 50256]
B: [21, 50256, 50256, 50256, 50256]
C: [31, 32, 50256, 50256, 50256]
```

### Step 3: Keep the first end token and mask extra padding targets

```text
Targets after masking:
A: [11, 12, 13, 14, 50256]
B: [21, 50256, -100, -100, -100]
C: [31, 32, 50256, -100, -100]
```

The final tensors have these shapes:

```text
inputs_tensor:  (3, 5)
targets_tensor: (3, 5)
```

The first dimension is the batch size. The second dimension is the common sequence length after padding and shifting.

## 8. Why the Ignore Index Is -100

Cross-entropy compares model logits with integer class labels. When a target position is set to the configured ignore index, that position is omitted from the loss calculation.

In this workflow:

- Real next-token IDs remain ordinary vocabulary IDs.
- The first appended `50256` remains a real target because it teaches the model to end the sequence.
- Extra padding positions in the target become `-100`.

The value `-100` is not a GPT-2 token. It is a special target label understood by the loss function.

A simplified example:

```python
import torch.nn.functional as F

# Two classes are shown only to demonstrate the ignore_index behavior.
logits = torch.tensor([
    [2.0, 0.5],
    [0.2, 1.5],
    [1.0, 0.0],
])

targets = torch.tensor([0, 1, -100])

loss = F.cross_entropy(logits, targets, ignore_index=-100)
print(loss)
```

The third prediction does not contribute to the loss because its target is `-100`.

During full language-model training, logits have one class per vocabulary token. A common arrangement is:

- Logits: `(batch_size, sequence_length, vocabulary_size)`
- Targets: `(batch_size, sequence_length)`

For `torch.nn.functional.cross_entropy`, the class dimension must be in the expected position. One common approach is to flatten the batch and sequence dimensions:

```python
loss = F.cross_entropy(
    logits.reshape(-1, logits.size(-1)),
    targets.reshape(-1),
    ignore_index=-100,
)
```

The model's logits are raw scores; do not apply softmax before passing them to `F.cross_entropy`.

**Important:** `ignore_index=-100` masks target positions from the loss. It does not itself create an attention mask or remove padding tokens from the input tensor.

## 9. Padding Masking vs. Instruction Masking

These are two different ideas.

### Padding masking — implemented in this workflow

The target positions added only to make examples the same length are replaced with `-100`. This prevents meaningless padding positions from contributing to the loss.

### Instruction masking — discussed but not implemented here

Some instruction-tuning pipelines also set target positions corresponding to the instruction and input portion to `-100`. Under that approach, the loss is calculated mainly on the response tokens (and often the end-of-text token).

The transcript describes this as an active research/design choice and does not apply instruction masking in its implementation. Its baseline keeps the shifted targets for the entire concatenated prompt and response, while masking only extra padding positions.

The distinction is important:

| Method | What contributes to loss? |
|---|---|
| Full-sequence loss used here | Instruction, optional input, response, and valid end-of-text target |
| Response-only loss | Response tokens and usually the end-of-text target; prompt targets are ignored |

Do not confuse the `-100` padding labels in the implemented function with response-only masking. They serve different purposes.

## 10. Tensor Shapes and Data Flow

Let:

- $B$ = number of examples in one batch.
- $T$ = longest original tokenized sequence length in that batch.
- $V$ = model vocabulary size.

The collate function reserves one extra token before shifting, then returns input and target tensors of matching sequence length $T$:

| Stage | Shape or structure |
|---|---|
| Dataset item | Variable-length list of token IDs |
| Batch before padding | List of $B$ variable-length lists |
| Padded extended batch | `(B, T + 1)` |
| Input IDs after slicing | `(B, T)` |
| Target IDs after shifting | `(B, T)` |
| Model logits | `(B, T, V)` |
| Flattened logits for cross-entropy | `(B × T, V)` |
| Flattened targets | `(B × T)` |

Conceptual data flow:

```text
Instruction / input / expected output
                │
                ▼
        Alpaca prompt format
                │
                ▼
      GPT-2 BPE tokenization
                │
                ▼
     Variable-length token lists
                │
                ▼
   Per-batch dynamic EOT padding
                │
                ▼
     Shift into input and target
                │
                ▼
  Replace extra target padding with -100
                │
                ▼
       Input tensor + target tensor
```

## 11. Common Mistakes

### 1. Trying to stack variable-length sequences directly

`torch.stack()` requires tensors to have matching shapes. Pad the examples in the batch before stacking them.

### 2. Padding every example to an arbitrary global length

The transcript uses dynamic padding to the longest sequence in each batch. This avoids adding unnecessary padding to every example when the current batch contains shorter sequences.

### 3. Forgetting the extra end-of-text token

Without an appended end token, the final real input token would not have a corresponding next-token target. The extra token makes the final prediction target explicit.

### 4. Shifting in the wrong direction

The model input contains the earlier tokens; the target at each position is the next token. Check a tiny example by hand before training.

### 5. Masking every `50256` target

The first appended end-of-text target is meaningful and should be retained. Only additional `50256` values introduced as padding are replaced with `-100`.

### 6. Replacing input token IDs with `-100`

The ignore index belongs in the target labels passed to cross-entropy. It is not a valid GPT-2 input token ID.

### 7. Thinking `-100` is a tokenizer token

It is not part of the GPT-2 vocabulary. It is a sentinel value interpreted by the loss function.

### 8. Assuming padding masking is the same as response-only masking

Padding masking ignores artificial positions. Response-only masking deliberately ignores prompt targets as well. The transcript implements only the first.

### 9. Using `.squeeze()` without checking the output shape

A one-element tensor can become a scalar after `.squeeze()`. Use `torch.nonzero(mask, as_tuple=True)[0]` or another shape-safe method when indexing matching positions.

## 12. Practical Checks

Use a small synthetic batch to confirm the padding and shifting logic before connecting it to a large model.

```python
batch = [
    [10, 11, 12, 13, 14],
    [20, 21],
    [30, 31, 32],
]

inputs, targets = custom_collate_fn(batch)

assert inputs.shape == targets.shape
assert inputs.shape == (3, 5)
assert targets[0].tolist() == [11, 12, 13, 14, 50256]
assert targets[1].tolist() == [21, 50256, -100, -100, -100]
assert targets[2].tolist() == [31, 32, 50256, -100, -100]

print("Input shape:", tuple(inputs.shape))
print("Target shape:", tuple(targets.shape))
print("Targets:\n", targets)
```

Expected shapes:

```text
Input shape:  (3, 5)
Target shape: (3, 5)
```

The assertions verify the essential invariants:

- Inputs and targets have the same shape.
- Every row in the batch has the same sequence length.
- Targets are shifted by one token.
- The first end-of-text target is retained.
- Extra padding targets are ignored with `-100`.

## 13. Key Takeaways

1. Instruction records are formatted into one prompt-plus-response text sequence before tokenization.
2. The GPT-2 tokenizer converts that sequence into token IDs of variable lengths.
3. Dynamic padding makes the sequences in each batch the same length.
4. One additional end-of-text token is appended so the final real token has a next-token target.
5. Targets are formed by shifting the extended sequence by one position.
6. The first appended `50256` target is preserved so the model can learn when a response ends.
7. Additional padding targets are replaced with `-100`, which PyTorch cross-entropy ignores by default.
8. The implementation in this transcript does not mask instruction/input targets; it computes loss across the complete prompt-plus-response sequence, excluding only extra padding positions.
9. The transcript ends after explaining and testing the custom batching logic. Creating the actual `DataLoader` objects is left for the next stage.

## 14. Glossary

| Term | Meaning |
|---|---|
| Instruction fine-tuning | Training a pre-trained model on instruction/response examples so it learns to respond to tasks. |
| Alpaca format | A prompt template with an instruction, optional input context, and a response section. |
| Tokenizer | A tool that converts text into token IDs. |
| BPE | Byte-pair encoding, a subword tokenization method used by GPT-2. |
| Token ID | An integer representing one token in the model vocabulary. |
| Padding | Adding token IDs to shorter sequences so they can be combined into a rectangular batch. |
| Dynamic padding | Padding each batch to that batch's longest sequence rather than to one global maximum. |
| Collate function | A function that combines individual dataset items into a batch. |
| Input IDs | Tokens supplied to the language model. |
| Target IDs | The expected next-token IDs used to calculate the loss. |
| Causal language modeling | Predicting the next token using only the current and previous context. |
| End-of-text token | GPT-2 token ID `50256`, used here to mark the end of an example and also as the padding value. |
| Ignore index | A target value, here `-100`, that tells cross-entropy to skip that position. |
| Instruction masking | Ignoring prompt-token targets so the loss focuses on response tokens. |

## References

- [Data Batching in LLM Instruction Fine-Tuning — Hands-On Project](https://2outube.com/watch?v=bkUkcyL_Xxc)
