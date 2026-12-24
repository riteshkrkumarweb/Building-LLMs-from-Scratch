# Coding the Model Architecture for LLM Classification Fine-Tuning

## Table of Contents

- [1. Overview](#1-overview)
- [2. The Classification Problem](#2-the-classification-problem)
- [3. Data Pipeline Recap](#3-data-pipeline-recap)
- [4. GPT-2 Small Architecture](#4-gpt-2-small-architecture)
  - [4.1 Configuration](#41-configuration)
  - [4.2 Loading the Pre-trained Weights](#42-loading-the-pre-trained-weights)
  - [4.3 What Pre-training Alone Does Not Guarantee](#43-what-pre-training-alone-does-not-guarantee)
- [5. Replacing the Language-Model Head](#5-replacing-the-language-model-head)
  - [5.1 Original Language-Model Head](#51-original-language-model-head)
  - [5.2 Classification Head](#52-classification-head)
- [6. Freezing and Unfreezing Parameters](#6-freezing-and-unfreezing-parameters)
  - [6.1 Freeze the Entire Model](#61-freeze-the-entire-model)
  - [6.2 Make Selected Layers Trainable](#62-make-selected-layers-trainable)
  - [6.3 Why Fine-Tune Only the Final Layers](#63-why-fine-tune-only-the-final-layers)
- [7. Using the Last Token for Classification](#7-using-the-last-token-for-classification)
  - [7.1 Why the Last Token Is Useful](#71-why-the-last-token-is-useful)
  - [7.2 Tensor Shapes](#72-tensor-shapes)
  - [7.3 Important Padding Caveat](#73-important-padding-caveat)
- [8. Complete Model-Preparation Code](#8-complete-model-preparation-code)
- [9. Inspecting Trainable Parameters](#9-inspecting-trainable-parameters)
- [10. Common Mistakes](#10-common-mistakes)
- [11. What This Stage Has and Has Not Completed](#11-what-this-stage-has-and-has-not-completed)
- [12. Key Takeaways](#12-key-takeaways)
- [13. Glossary](#13-glossary)
- [References](#references)

---

## 1. Overview

A pre-trained GPT model is originally designed for **next-token prediction**. In this project, the same GPT-2 model is adapted to perform **binary text classification**: determine whether an SMS message is spam or ham (not spam).

The main architectural changes are:

1. Load the pre-trained GPT-2 Small parameters into the GPT architecture.
2. Replace the original vocabulary prediction layer with a classification head.
3. Freeze most of the pre-trained parameters.
4. Unfreeze the final Transformer block and final LayerNorm, along with the new classification head.
5. Use the output associated with the final sequence position to produce a class prediction.

This stage prepares the model architecture. It does **not** yet train the classifier or measure its final accuracy; the loss, training loop, and evaluation are handled later.

## 2. The Classification Problem

The task is to classify SMS messages into two classes:

| Label | Meaning | Encoded value |
|---|---|---:|
| Ham | Not spam | `0` |
| Spam | Spam | `1` |

For example, a message advertising a cash prize may be spam, while an ordinary personal message may be ham.

The model receives token IDs representing the message and produces two class scores:

- Class `0`: ham.
- Class `1`: spam.

The predicted class is the index of the larger score.

```python
predicted_class = torch.argmax(class_logits, dim=-1)
```

`argmax` returns the position of the largest score. It does not itself calculate a probability. A softmax can be applied when class probabilities are specifically needed, but raw logits are normally passed to `torch.nn.CrossEntropyLoss` during training.

## 3. Data Pipeline Recap

The project uses the SMS Spam Collection dataset from the UCI Machine Learning Repository.

The original class counts described in the project are:

| Class | Original messages |
|---|---:|
| Ham | 4,825 |
| Spam | 747 |
| **Total** | **5,572** |

The dataset is imbalanced because ham messages are much more common. For this educational experiment, 747 ham messages are randomly sampled so that the balanced dataset contains:

| Class | Balanced messages |
|---|---:|
| Ham | 747 |
| Spam | 747 |
| **Total** | **1,494** |

The balanced data is divided into training, validation, and test subsets:

| Split | Fraction | Approximate number of examples |
|---|---:|---:|
| Training | 70% | 1,045 |
| Validation | 10% | 149 |
| Test | 20% | 300 |
| **Total** | **100%** | **1,494** |

The text messages are tokenized with the GPT-2 byte-pair encoding tokenizer. In the data preparation stage, messages are padded or truncated to a common length of 120 tokens. The resulting input batch has shape:

```text
(batch_size, sequence_length) = (8, 120)
```

The label batch has shape:

```text
(batch_size,) = (8,)
```

The labels contain integers `0` or `1`, not next-token IDs.

**Padding detail:** the earlier data pipeline reuses GPT-2's end-of-text token ID `50256` as a padding value. It is not a dedicated padding token in the original GPT-2 vocabulary. This matters when selecting the final meaningful token, as discussed in Section 7.3.

## 4. GPT-2 Small Architecture

The project uses the GPT-2 Small model, whose pre-trained weights are publicly available. The pre-trained model provides language representations learned from a large text corpus. Fine-tuning adapts these representations to the SMS classification task.

### 4.1 Configuration

The configuration used in this stage matches the GPT-2 Small architecture:

| Setting | Value | Purpose |
|---|---:|---|
| Vocabulary size | `50,257` | Number of token IDs in the GPT-2 vocabulary |
| Context length | `1,024` | Maximum sequence length supported by this GPT-2 configuration |
| Embedding dimension | `768` | Hidden representation size for each token |
| Attention heads | `12` | Number of attention heads in each Transformer block |
| Transformer blocks | `12` | Number of stacked Transformer blocks |
| Dropout | `0.0` | Dropout setting used when matching the released GPT-2 weights |
| QKV bias | `True` | Includes bias parameters in query, key, and value projections |

The earlier educational pre-training experiment used a shorter context length. Here, the context length is set to GPT-2's original value of 1,024 so the architecture matches the pre-trained checkpoint.

The maximum length used by the SMS dataset must not exceed the model's context length:

```python
max_length = min(max_length, model_config["context_length"])
```

### 4.2 Loading the Pre-trained Weights

The model architecture is initialized first. The downloaded GPT-2 parameters are then assigned to the corresponding layers.

The project uses helper functions developed in the earlier GPT-2 weight-loading stage:

- `download_and_load_gpt2(...)` downloads the released checkpoint and returns its settings and parameter dictionary.
- `load_weights_into_gpt(...)` maps the checkpoint tensors into the custom PyTorch GPT model.

```python
import torch

# These are project-defined components from the earlier GPT-2 implementation.
# They must be available in your project before running this example.
from gpt_model import GPTModel
from gpt_download import download_and_load_gpt2
from weight_loader import load_weights_into_gpt

BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

CHOOSE_MODEL = "gpt2-small (124M)"

# Create the model architecture with the GPT-2 Small configuration.
model_config = BASE_CONFIG.copy()

# Download the checkpoint and convert its parameters into the expected format.
settings, params = download_and_load_gpt2(
    model_size=CHOOSE_MODEL,
    models_dir="gpt2",
)

# Initialize the custom GPT model and populate it with pre-trained parameters.
model = GPTModel(model_config)
load_weights_into_gpt(model, params)
```

The import paths above are illustrative project module names. Use the actual module names in which the GPT model, download helper, and weight-loading helper are defined in your own project.

The important sequence is:

```text
GPT-2 configuration
       ↓
Initialize the GPT architecture
       ↓
Download/read the GPT-2 checkpoint
       ↓
Convert checkpoint tensors into the expected parameter structure
       ↓
Assign pre-trained tensors to the PyTorch model
```

The `load_weights_into_gpt` step is not training. It copies learned parameter values from the checkpoint into the model.

### 4.3 What Pre-training Alone Does Not Guarantee

After loading the weights, the model can generate coherent text because it has learned next-token patterns during pre-training.

However, a base GPT-2 model is not automatically a reliable instruction-following classifier. The transcript demonstrates this by prompting it with a request such as:

```text
Is the following text spam? Answer with yes or no:
You are a winner. You have been selected to receive a cash reward.
```

The base model continues text rather than reliably returning the requested class. This is expected: next-token pre-training and task-specific classification fine-tuning are different objectives.

## 5. Replacing the Language-Model Head

The key architectural change is to replace the original GPT-2 output layer with a classification head.

### 5.1 Original Language-Model Head

GPT-2 produces a hidden representation of size 768 for every input token. Its original output head maps this representation to one score for every token in the vocabulary.

The original mapping is:

$$
768 \longrightarrow 50,257
$$

For a sequence containing `T` tokens, the output logits have shape:

$$
(B, T, 50,257)
$$

where:

- `B` is the batch size.
- `T` is the number of tokens in each input sequence.
- `50,257` is the vocabulary size.

This output is appropriate for next-token prediction, but it is not the desired output for spam classification.

### 5.2 Classification Head

The classification task has two classes, so the output head is changed to:

$$
768 \longrightarrow 2
$$

The two output units correspond to:

- Output index `0`: ham.
- Output index `1`: spam.

The number of output units should be based on the number of classes instead of being hard-coded for a particular dataset. That makes the same pattern usable for tasks with more than two classes.

```python
import torch.nn as nn

num_classes = 2

model.out_head = nn.Linear(
    in_features=model_config["emb_dim"],
    out_features=num_classes,
)
```

`nn.Linear(768, 2)` creates a new trainable linear layer. Its weights and bias are initialized by PyTorch, so the classification head starts with newly initialized parameters and must be trained on the classification dataset.

The Transformer backbone retains its pre-trained language representations; only the task-specific output mapping is replaced.

## 6. Freezing and Unfreezing Parameters

Fine-tuning does not always require updating every parameter in a pre-trained model. This project uses selective fine-tuning: most of GPT-2 is frozen, while a smaller group of layers remains trainable.

### 6.1 Freeze the Entire Model

In PyTorch, `requires_grad` controls whether autograd calculates gradients for a parameter.

```python
for param in model.parameters():
    param.requires_grad = False
```

Setting `requires_grad=False` freezes the parameter. It remains part of the forward computation, but its value will not be updated by gradient-based optimization.

Freezing most parameters reduces the number of values that need gradients and optimizer updates.

### 6.2 Make Selected Layers Trainable

The transcript selects three parts of the architecture for fine-tuning:

1. The new classification head.
2. The final Transformer block (block index `-1`, or the 12th block).
3. The final LayerNorm module.

The new classification head is created after freezing the original model, so its new parameters have `requires_grad=True` by default. The final Transformer block and final normalization are explicitly unfrozen:

```python
# The classification head was created after the original model was frozen.
# Explicitly set its parameters to trainable for clarity.
for param in model.out_head.parameters():
    param.requires_grad = True

# Unfreeze only the final Transformer block.
for param in model.trf_blocks[-1].parameters():
    param.requires_grad = True

# Unfreeze the final LayerNorm module.
for param in model.final_norm.parameters():
    param.requires_grad = True
```

The intended trainability pattern is:

| Model component | Trainable? | Reason |
|---|---|---|
| Token embeddings | No | Reuse pre-trained token representations |
| Positional embeddings | No | Reuse pre-trained position representations |
| Transformer blocks 1–11 | No | Retain most pre-trained language features |
| Transformer block 12 | Yes | Allow final contextual features to adapt to classification |
| Final LayerNorm | Yes | Allow the final representation to adapt |
| New classification head | Yes | Learn the mapping to ham/spam classes |

The exact attribute names depend on the custom GPT implementation. In the architecture used in this project, the relevant modules are named `trf_blocks`, `final_norm`, and `out_head`.

### 6.3 Why Fine-Tune Only the Final Layers

The rationale is that early and middle layers of a pre-trained language model already contain useful general language representations. Updating every layer may be unnecessary for a small task-specific dataset.

The final Transformer block and final normalization are closer to the output and can adapt the model's final representations to the classification objective. The newly added head learns how those representations map to the target classes.

This is a practical trade-off, not a universal rule. The best number of trainable layers depends on the dataset, task, model, and available compute. It is possible to experiment with unfreezing more Transformer blocks or the entire model and compare validation performance.

## 7. Using the Last Token for Classification

After the GPT model processes the sequence, the model returns an output for every token position. The classifier needs one representation for the whole message.

The approach shown in the transcript uses the output at the final sequence position.

### 7.1 Why the Last Token Is Useful

GPT-2 uses causal (masked) self-attention. A token can attend to itself and earlier tokens, but not to future tokens.

Therefore, the hidden representation at the final real token position can contain contextual information from the whole preceding message. Earlier positions cannot see all later tokens.

For a message with tokens:

```text
Do | you | have | time
```

The final token position (`time`) can use information from:

```text
Do, you, have, time
```

The project therefore selects the final position's class scores to make one prediction for the entire message.

### 7.2 Tensor Shapes

Suppose:

- Batch size: `B = 8`
- Sequence length: `T = 120`
- Hidden dimension: `D = 768`
- Number of classes: `C = 2`

The input token IDs have shape:

$$
X \in \mathbb{N}^{8 \times 120}
$$

The GPT Transformer produces hidden states conceptually shaped:

$$
H \in \mathbb{R}^{8 \times 120 \times 768}
$$

The classification head is applied at every sequence position, giving:

$$
Z \in \mathbb{R}^{8 \times 120 \times 2}
$$

Selecting the last position gives:

$$
Z_{last} \in \mathbb{R}^{8 \times 2}
$$

In PyTorch:

```python
# input_batch shape: (batch_size, sequence_length)
outputs = model(input_batch)

# outputs shape: (batch_size, sequence_length, num_classes)
last_token_logits = outputs[:, -1, :]

# last_token_logits shape: (batch_size, num_classes)
predicted_classes = torch.argmax(last_token_logits, dim=-1)
```

The indexing expression means:

- `:` before the first comma: keep every sample in the batch.
- `-1` in the sequence dimension: select the final position.
- `:` after the second comma: keep both class scores.

For one message, the model output shape is `(1, 120, 2)` and the selected final-position logits have shape `(1, 2)`.

### 7.3 Important Padding Caveat

The transcript's data pipeline pads shorter messages on the **right** using token ID `50256`, and the demonstrated classification code selects `outputs[:, -1, :]`.

These two choices need to be considered together:

- If a message is shorter than 120 tokens, its final array position is a padding position, not its final real text token.
- Selecting `outputs[:, -1, :]` therefore selects the representation at the final padding position for such a message.
- GPT-2's causal attention prevents earlier real tokens from attending to later padding positions, but the padding positions themselves still form part of the sequence presented to the model.

For a more careful implementation, select the output at each example's final **non-padding** token. Given right-padded input IDs and the padding ID `50256`, the final valid positions can be found as follows:

```python
pad_token_id = 50256

# input_batch: (batch_size, sequence_length)
# model_outputs: (batch_size, sequence_length, num_classes)
model_outputs = model(input_batch)

# Count non-padding tokens in each right-padded sequence.
valid_lengths = (input_batch != pad_token_id).sum(dim=1)
last_valid_positions = valid_lengths - 1

# Select the final non-padding output for each sample.
batch_indices = torch.arange(input_batch.size(0), device=input_batch.device)
last_valid_logits = model_outputs[batch_indices, last_valid_positions]

# Shape: (batch_size, num_classes)
predicted_classes = torch.argmax(last_valid_logits, dim=-1)
```

This assumes every message contains at least one non-padding token and that padding is on the right. In a production implementation, use an explicit attention mask and a well-defined padding strategy consistently across the dataset, model, and evaluation pipeline.

The source's `outputs[:, -1, :]` selection is easy to understand and matches the illustrated fixed-length tensor. The non-padding selection above is a practical safeguard for variable-length messages padded to a common length.

## 8. Complete Model-Preparation Code

The following code brings together the architecture changes described in this stage. It assumes that the custom `GPTModel`, GPT-2 download helper, and weight-assignment helper from earlier parts of the project are already available.

```python
import torch
import torch.nn as nn

# Project-defined components from the earlier GPT-2 implementation.
from gpt_model import GPTModel
from gpt_download import download_and_load_gpt2
from weight_loader import load_weights_into_gpt

# GPT-2 Small configuration.
BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

CHOOSE_MODEL = "gpt2-small (124M)"
NUM_CLASSES = 2

# 1. Initialize the architecture.
model_config = BASE_CONFIG.copy()
model = GPTModel(model_config)

# 2. Download and load the GPT-2 Small pre-trained parameters.
settings, params = download_and_load_gpt2(
    model_size=CHOOSE_MODEL,
    models_dir="gpt2",
)
load_weights_into_gpt(model, params)

# 3. Freeze all parameters inherited from the pre-trained GPT model.
for param in model.parameters():
    param.requires_grad = False

# 4. Replace the language-model head with a classification head.
model.out_head = nn.Linear(
    in_features=model_config["emb_dim"],
    out_features=NUM_CLASSES,
)

# 5. Unfreeze the final Transformer block.
for param in model.trf_blocks[-1].parameters():
    param.requires_grad = True

# 6. Unfreeze the final LayerNorm.
for param in model.final_norm.parameters():
    param.requires_grad = True

# The classification head is newly created and trainable by default.
# The model is now prepared for the classification training stage.
```

**Integration note:** In a real project, keep one authoritative configuration for both model construction and checkpoint loading. Do not silently change architecture dimensions after loading weights. The model's module names and parameter shapes must match the weight-loading function.

## 9. Inspecting Trainable Parameters

Before creating an optimizer, inspect which parameters are trainable. This catches accidental freezing or unfreezing.

```python
trainable_count = 0
frozen_count = 0

for name, param in model.named_parameters():
    if param.requires_grad:
        trainable_count += param.numel()
        print(f"TRAINABLE: {name} | shape={tuple(param.shape)}")
    else:
        frozen_count += param.numel()

print(f"Trainable parameters: {trainable_count:,}")
print(f"Frozen parameters: {frozen_count:,}")
print(f"Total parameters: {trainable_count + frozen_count:,}")
```

`param.numel()` returns the number of scalar values in a tensor. Summing it across parameters gives the parameter count for each group.

Expected trainable groups in this project:

- The new `out_head` classification layer.
- All parameters in `trf_blocks[-1]`.
- The scale and shift parameters in `final_norm`.

The exact trainable parameter count depends on the implementation details of the GPT model and its layer dimensions.

## 10. Common Mistakes

### Mistake 1: Keeping the vocabulary-sized output head

The original output head produces 50,257 scores per token because it predicts vocabulary tokens. A two-class task needs a classification head with two outputs.

### Mistake 2: Replacing the head before loading the pre-trained weights

The checkpoint loader expects the original GPT-2 model structure and parameter shapes. Load the pre-trained GPT-2 weights first, then replace the output head for classification.

### Mistake 3: Freezing the new classification head

If the entire model is frozen and the new head is also frozen, the model cannot learn the mapping from hidden representations to class labels. Ensure the new head has `requires_grad=True`.

### Mistake 4: Unfreezing the wrong Transformer block

For a Python list-like collection of Transformer blocks, `trf_blocks[-1]` refers to the final block. `trf_blocks[0]` refers to the first block.

### Mistake 5: Using all token outputs as separate message predictions

The task has one label per message. The output should be reduced to one two-class score vector per message, such as by selecting the final valid token position.

### Mistake 6: Confusing logits with probabilities

The classification head returns raw scores (logits). Use `argmax` to select the largest score, or use softmax to display probabilities. For training with `CrossEntropyLoss`, pass raw logits and integer class labels; do not apply softmax before the loss.

### Mistake 7: Ignoring padding positions

When right-padding variable-length messages, the final array position may be padding. Selecting the last non-padding token avoids using the wrong sequence position as the message representation.

### Mistake 8: Assuming architecture modification means the model has been fine-tuned

Loading pre-trained weights and changing the output head only prepares the classifier. The model becomes fine-tuned only after training on labeled examples and updating the trainable parameters.

## 11. What This Stage Has and Has Not Completed

| Completed in this stage | Not completed yet |
|---|---|
| Loaded GPT-2 Small pre-trained weights | Classification training loop |
| Replaced the vocabulary head with a two-class head | Classification loss calculation |
| Froze most pre-trained parameters | Backpropagation on the SMS dataset |
| Unfroze the final Transformer block | Optimizer updates |
| Unfroze the final LayerNorm | Validation and test accuracy |
| Selected a sequence output for classification | Evaluation on new messages |

The model is now structurally ready for classification fine-tuning. It has not yet learned the spam/ham decision boundary from the SMS labels.

## 12. Key Takeaways

1. A pre-trained GPT model can be adapted to classification by replacing its vocabulary prediction head with a task-specific head.
2. GPT-2 Small maps a 768-dimensional hidden representation to 50,257 vocabulary scores for language modeling; the SMS task uses a `768 → 2` classification head.
3. The project freezes most pre-trained parameters and trains the new head, final Transformer block, and final LayerNorm.
4. The final token's causal representation can summarize the preceding sequence, making it a useful classification representation.
5. With right-padded inputs, select the last non-padding position rather than assuming the final array position always contains real text.
6. Architecture preparation is not the same as fine-tuning. Training requires a classification loss, backward pass, and optimizer updates.

## 13. Glossary

| Term | Meaning |
|---|---|
| Pre-trained model | A model whose parameters were learned from an earlier, usually large-scale training process |
| Fine-tuning | Additional training that adapts a pre-trained model to a specific task or dataset |
| Classification head | A task-specific output layer that maps hidden representations to class scores |
| Logits | Raw, unnormalized scores produced by a model before softmax |
| Freeze | Prevent a parameter from receiving gradients and being updated by the optimizer |
| Unfreeze | Allow a parameter to receive gradients and be updated during training |
| `requires_grad` | PyTorch tensor property controlling gradient calculation for that tensor |
| Causal attention | Attention in which a token can use current and earlier tokens, but not future tokens |
| Padding | Extra token IDs added so variable-length sequences can be combined into rectangular batches |
| `argmax` | Operation returning the index of the largest value along a selected dimension |

## References

- Source: *Coding the model architecture for LLM classification fine-tuning* — https://2outube.com/watch?v=izyxvl-2JlM
