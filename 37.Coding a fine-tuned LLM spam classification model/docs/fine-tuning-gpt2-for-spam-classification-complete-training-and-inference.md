# Fine-Tuning GPT-2 for Spam Classification: Training, Evaluation, and Inference

This guide completes a supervised classification project using a pre-trained GPT-2 model. It explains how to turn token-level model outputs into spam/ham predictions, calculate classification accuracy and cross-entropy loss, fine-tune the model, evaluate it, classify new messages, and save the trained weights.

The implementation patterns below follow the workflow and configuration described in the source transcript. They are written as reusable PyTorch examples, not as a verbatim copy of an unavailable notebook. They assume that the dataset, tokenizer, GPT-2 architecture, pre-trained weights, and classification head have already been prepared.

## Table of Contents

- [1. Project Goal and Complete Workflow](#1-project-goal-and-complete-workflow)
- [2. Recap: Dataset and Model](#2-recap-dataset-and-model)
  - [2.1 Dataset preparation](#21-dataset-preparation)
  - [2.2 Model architecture](#22-model-architecture)
  - [2.3 Tensor shapes](#23-tensor-shapes)
- [3. From Logits to Class Predictions](#3-from-logits-to-class-predictions)
  - [3.1 Softmax and argmax](#31-softmax-and-argmax)
  - [3.2 Why argmax can be applied directly to logits](#32-why-argmax-can-be-applied-directly-to-logits)
- [4. Classification Accuracy](#4-classification-accuracy)
  - [4.1 Accuracy formula](#41-accuracy-formula)
  - [4.2 Selecting the final valid token](#42-selecting-the-final-valid-token)
  - [4.3 Accuracy over a DataLoader](#43-accuracy-over-a-dataloader)
- [5. Classification Loss: Cross-Entropy](#5-classification-loss-cross-entropy)
  - [5.1 What cross-entropy measures](#51-what-cross-entropy-measures)
  - [5.2 A numerical example](#52-a-numerical-example)
  - [5.3 Why accuracy is not the training loss](#53-why-accuracy-is-not-the-training-loss)
  - [5.4 Cross-entropy in PyTorch](#54-cross-entropy-in-pytorch)
  - [5.5 Average loss over a DataLoader](#55-average-loss-over-a-dataloader)
- [6. Fine-Tuning the Model](#6-fine-tuning-the-model)
  - [6.1 What is actually being trained](#61-what-is-actually-being-trained)
  - [6.2 The training loop, step by step](#62-the-training-loop-step-by-step)
  - [6.3 AdamW optimizer](#63-adamw-optimizer)
  - [6.4 A reusable training function](#64-a-reusable-training-function)
  - [6.5 Running the training process](#65-running-the-training-process)
- [7. Monitoring Training and Evaluating Performance](#7-monitoring-training-and-evaluating-performance)
  - [7.1 Evaluation frequency and evaluation iterations](#71-evaluation-frequency-and-evaluation-iterations)
  - [7.2 Interpreting loss curves](#72-interpreting-loss-curves)
  - [7.3 Interpreting the reported results](#73-interpreting-the-reported-results)
  - [7.4 Practical experiments](#74-practical-experiments)
- [8. Classifying New Text Messages](#8-classifying-new-text-messages)
  - [8.1 Inference pipeline](#81-inference-pipeline)
  - [8.2 Inference function](#82-inference-function)
  - [8.3 Example predictions](#83-example-predictions)
- [9. Saving and Loading the Fine-Tuned Model](#9-saving-and-loading-the-fine-tuned-model)
- [10. Important Implementation Details and Common Mistakes](#10-important-implementation-details-and-common-mistakes)
- [11. Complete Project Flow](#11-complete-project-flow)
- [12. Key Takeaways](#12-key-takeaways)
- [13. Glossary](#13-glossary)
- [References](#references)

---

## 1. Project Goal and Complete Workflow

The goal is to adapt a pre-trained GPT-2 language model to a binary text-classification task:

- **Class `0`:** not spam (ham)
- **Class `1`:** spam

The original GPT-2 model predicts the next token from a vocabulary. A classification model instead needs to produce two class scores for each message.

The project uses a pre-trained GPT-2 model as the starting point, adds a classification head, and then trains selected parameters on labeled SMS messages.

### Complete workflow

1. Download the SMS Spam Collection dataset.
2. Balance the classes.
3. Split the data into training, validation, and test sets.
4. Tokenize messages and create fixed-length batches.
5. Load the GPT-2 architecture and pre-trained weights.
6. Replace the language-model output head with a two-class classification head.
7. Calculate predictions, accuracy, and cross-entropy loss.
8. Fine-tune the selected model parameters.
9. Monitor training and validation performance.
10. Evaluate the complete training, validation, and test splits.
11. Use the trained model on previously unseen messages.
12. Save the model weights for later use.

The current stage focuses on steps 7–12.

### What fine-tuning means here

**Pre-training** teaches GPT-2 general language patterns using a large text corpus. **Fine-tuning** continues training with a smaller, task-specific labeled dataset.

In this project, the extra training teaches the model to use its learned text representations to distinguish spam from non-spam messages.

---

## 2. Recap: Dataset and Model

### 2.1 Dataset preparation

The source describes the SMS Spam Collection dataset as initially imbalanced:

| Category | Approximate number of messages |
|---|---:|
| Not spam | 4,800 |
| Spam | 747 |

To balance the dataset, the non-spam class is reduced to 747 examples. The resulting balanced dataset therefore contains approximately:

| Category | Number of messages |
|---|---:|
| Not spam | 747 |
| Spam | 747 |
| **Total** | **1,494** |

The balanced data is split approximately as follows:

| Split | Share | Approximate examples |
|---|---:|---:|
| Training | 70% | 1,045 |
| Validation | 10% | 149 |
| Testing | 20% | 300 |

The exact counts can vary slightly because of rounding and the data-splitting implementation.

**Why balance the classes?** With the original distribution, a model could achieve apparently high accuracy by predicting the majority class too often. Balancing makes the two classes equally represented in this experiment. It does not automatically guarantee good performance on real-world messages, where spam prevalence may be different.

### 2.2 Model architecture

The original GPT-2 language-model head maps the hidden representation to vocabulary scores:

$$
768 \rightarrow 50{,}257
$$

For binary classification, the language-model output head is replaced with a classification head:

$$
768 \rightarrow 2
$$

The two output values are the logits for the two classes.

The preceding model-architecture stage uses pre-trained GPT-2 weights and freezes most of the original model. The trainable parts are:

- The new classification head.
- The final Transformer block (the 12th block in GPT-2 Small).
- The final normalization layer.

This is a form of partial fine-tuning: most of the pre-trained model remains unchanged, while selected layers adapt to the classification task.

### 2.3 Tensor shapes

Assume a batch contains eight messages and each message has been padded or truncated to 120 token IDs.

| Tensor | Shape | Meaning |
|---|---|---|
| Input token IDs | `(8, 120)` | 8 messages, each with 120 token positions |
| Target labels | `(8,)` | One class label per message |
| Model output | `(8, 120, 2)` | Two class logits at every token position |
| Selected message logits | `(8, 2)` | Two logits for each complete message |
| Predicted labels | `(8,)` | One predicted class per message |

The source reports approximately 130 training batches, 19 validation batches, and 38 test batches, with a batch size of eight. The exact number depends on the split sizes and whether each DataLoader uses `drop_last=True` or `False`; check `len(train_loader)`, `len(val_loader)`, and `len(test_loader)` rather than hardcoding these counts.

The GPT-2 model produces a pair of class logits at every token position. For message classification, the project uses the representation at the final meaningful token of each message.

The source illustrates this with the example:

```text
Input:  "Do you have time"
Tokens:  Do | you | have | time
Output: 2 logits per token
```

The final token's representation contains information from earlier tokens through causal self-attention. For a batch, the selected logits therefore have shape `(batch_size, 2)`.

**Padding detail:** The source pads shorter messages with GPT-2's end-of-text token ID `50256`. When messages have different original lengths, the final array position is a padding position for shorter messages. The safer implementation is to select the last non-padding position, as shown in the next section.

---

## 3. From Logits to Class Predictions

### 3.1 Softmax and argmax

A classification head returns logits. Logits are raw scores; they are not probabilities.

Softmax converts a vector of logits into a probability distribution:

$$
P(y=i \mid x) =
\frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}
$$

Where:

- $z_i$ is the logit for class $i$.
- $C$ is the number of classes.
- The resulting probabilities sum to 1.

For this binary classifier:

- Index `0` represents not spam.
- Index `1` represents spam.

Example:

```text
Softmax probabilities:
Class 0 (not spam): 0.99
Class 1 (spam):     0.01

Predicted class: 0
```

Another example:

```text
Softmax probabilities:
Class 0 (not spam): 0.01
Class 1 (spam):     0.99

Predicted class: 1
```

### 3.2 Why argmax can be applied directly to logits

The predicted class is the index of the largest score:

$$
\hat{y} = \operatorname{argmax}_i z_i
$$

Softmax preserves the ordering of logits. Therefore:

$$
\operatorname{argmax}(z)
=
\operatorname{argmax}(\operatorname{softmax}(z))
$$

This means that applying softmax is unnecessary when the only goal is to select the class with the largest score.

```python
# logits has shape (batch_size, 2)
predicted_labels = torch.argmax(logits, dim=-1)
```

**How it works:**

- `dim=-1` means operate along the last dimension: the two class scores.
- `argmax` returns the index of the largest score.
- The returned tensor has one class index per message.

For a single message, a result of `0` means not spam and a result of `1` means spam.

---

## 4. Classification Accuracy

### 4.1 Accuracy formula

Accuracy measures the fraction of examples classified correctly:

$$
\text{Accuracy} =
\frac{\text{Number of correct predictions}}
{\text{Total number of predictions}}
$$

To express it as a percentage:

$$
\text{Accuracy (\%)} =
\text{Accuracy} \times 100
$$

Example:

- Total messages: 1,000
- Correct predictions: 950

$$
\text{Accuracy} = \frac{950}{1000} = 0.95 = 95\%
$$

A prediction is correct when the predicted class equals the true label.

### 4.2 Selecting the final valid token

The model returns logits for every token position. For message-level classification, select the logits at the last real token of each message.

The following helper handles right-padded batches that use token ID `50256` as padding:

```python
import torch


def select_last_valid_logits(logits, input_ids, pad_token_id=50256):
    """
    logits:
        Shape (batch_size, sequence_length, num_classes)

    input_ids:
        Shape (batch_size, sequence_length)

    Returns:
        Shape (batch_size, num_classes)
    """

    # Count non-padding tokens in each sequence.
    lengths = (input_ids != pad_token_id).sum(dim=1)

    # Convert lengths into zero-based final token positions.
    last_positions = (lengths - 1).clamp(min=0)

    # Create one row index for each item in the batch.
    batch_indices = torch.arange(
        input_ids.size(0),
        device=input_ids.device
    )

    # Select the class logits at each message's last valid token.
    return logits[batch_indices, last_positions]
```

**Why this matters:** Suppose a message contains 50 tokens and is padded to 120 positions. Its last meaningful token is at position 49, not position 119. Selecting position 119 would use a padded position.

This approach assumes that `50256` is reserved for padding and does not appear as an ordinary token inside the message. A more general production pipeline can store each message's original token length or carry an explicit attention mask.

### 4.3 Accuracy over a DataLoader

The accuracy function processes batches, predicts their labels, compares those predictions with the true labels, and counts the correct results.

```python
def calc_accuracy_loader(
    data_loader,
    model,
    device,
    num_batches=None,
    pad_token_id=50256
):
    """
    Calculate classification accuracy over a DataLoader.

    If num_batches is specified, only that many batches are evaluated.
    """

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    was_training = model.training
    model.eval()

    correct_predictions = 0
    num_examples = 0

    try:
        with torch.inference_mode():
            for batch_index, (input_batch, target_batch) in enumerate(data_loader):
                if batch_index >= num_batches:
                    break

                input_batch = input_batch.to(device)
                target_batch = target_batch.to(device)

                # Forward pass: (B, T, 2)
                logits = model(input_batch)

                # Select one pair of logits per message: (B, 2)
                message_logits = select_last_valid_logits(
                    logits,
                    input_batch,
                    pad_token_id
                )

                # Convert class scores into class IDs: (B,)
                predicted_labels = torch.argmax(message_logits, dim=-1)

                # Count the correct predictions.
                correct_predictions += (
                    predicted_labels == target_batch
                ).sum().item()

                # Count actual examples, not tokens.
                num_examples += target_batch.size(0)

    finally:
        # Restore the model's previous mode.
        model.train(was_training)

    if num_examples == 0:
        return float("nan")

    return correct_predictions / num_examples
```

**Important parts:**

- `model.eval()` disables training-specific behavior such as dropout.
- `torch.inference_mode()` avoids building a gradient graph during evaluation.
- `torch.argmax(..., dim=-1)` selects the predicted class.
- The comparison with `target_batch` produces a Boolean tensor.
- `.sum().item()` counts the correct predictions.
- The model's previous training/evaluation mode is restored afterward.

To calculate accuracy using the full training, validation, and test loaders:

```python
train_accuracy = calc_accuracy_loader(
    train_loader, model, device
)

val_accuracy = calc_accuracy_loader(
    val_loader, model, device
)

test_accuracy = calc_accuracy_loader(
    test_loader, model, device
)

print(f"Training accuracy:   {train_accuracy * 100:.2f}%")
print(f"Validation accuracy: {val_accuracy * 100:.2f}%")
print(f"Test accuracy:       {test_accuracy * 100:.2f}%")
```

For a quick check, pass a small `num_batches` value. For a final metric, evaluate the complete split.

---

## 5. Classification Loss: Cross-Entropy

### 5.1 What cross-entropy measures

Accuracy tells us whether the predicted class is correct. It does not tell us how confident the model was.

Cross-entropy measures how strongly the model disagrees with the correct labels. It gives a larger penalty when the model assigns a low probability to the correct class.

For one-hot targets, categorical cross-entropy is:

$$
L = -\sum_{i=1}^{C} y_i \log(p_i)
$$

Where:

- $y_i$ is the one-hot target value for class $i$.
- $p_i$ is the predicted probability for class $i$.
- $C$ is the number of classes.

For a single example with true class $c$, this simplifies to:

$$
L = -\log(p_c)
$$

The loss is small when the model assigns a probability close to 1 to the correct class.

### 5.2 A numerical example

Suppose the true label is not spam:

```text
Target (one-hot):       [1, 0]
Predicted probabilities:[0.8, 0.2]
```

The cross-entropy loss is:

$$
L = -[1\log(0.8) + 0\log(0.2)]
$$

$$
L = -\log(0.8) \approx 0.2231
$$

If the model predicts the correct class with probability 1:

$$
L = -\log(1) = 0
$$

If it assigns a very small probability to the true class, the loss becomes large.

### 5.3 Why accuracy is not the training loss

Accuracy is based on `argmax`. It changes only when the identity of the highest-scoring class changes. Small changes to the logits often do not change accuracy at all.

That makes accuracy unsuitable as the ordinary differentiable objective for gradient-based learning.

Cross-entropy, by contrast, changes smoothly with the predicted class scores and provides useful gradients for backpropagation.

A practical distinction:

| Metric | Main purpose | Used for gradient training? |
|---|---|---|
| Accuracy | Measures the fraction of correct labels | No |
| Cross-entropy loss | Measures the quality of class probabilities | Yes |

A lower cross-entropy loss often accompanies higher accuracy, but minimizing loss does not mathematically guarantee that accuracy will always increase at every update.

### 5.4 Cross-entropy in PyTorch

PyTorch provides:

```python
import torch.nn.functional as F

loss = F.cross_entropy(logits, target_batch)
```

For this classifier, the expected shapes are:

| Argument | Shape | Data type |
|---|---|---|
| `logits` | `(batch_size, 2)` | Floating point |
| `target_batch` | `(batch_size,)` | Integer class IDs, usually `torch.long` |

The model's output for the full sequence has shape `(B, T, 2)`. Select the final valid token first:

```python
def calc_loss_batch(
    input_batch,
    target_batch,
    model,
    device,
    pad_token_id=50256
):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # Obtain logits for every token.
    logits = model(input_batch)

    # Keep only one pair of class logits per message.
    message_logits = select_last_valid_logits(
        logits,
        input_batch,
        pad_token_id
    )

    # Cross-entropy receives raw logits and integer class labels.
    loss = F.cross_entropy(message_logits, target_batch)

    return loss
```

**Important PyTorch detail:** `F.cross_entropy` expects raw, unnormalized logits. Do not apply softmax before passing the predictions to this function. PyTorch internally combines the appropriate log-softmax and negative log-likelihood operations in a numerically stable way.

The one-hot equation explains the mathematics. The PyTorch implementation normally uses integer class IDs instead of one-hot target vectors.

### 5.5 Average loss over a DataLoader

The next function calculates the average loss across a selected number of batches.

```python
def calc_loss_loader(
    data_loader,
    model,
    device,
    num_batches=None,
    pad_token_id=50256
):
    if len(data_loader) == 0:
        return float("nan")

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_examples = 0

    try:
        with torch.inference_mode():
            for batch_index, (input_batch, target_batch) in enumerate(data_loader):
                if batch_index >= num_batches:
                    break

                loss = calc_loss_batch(
                    input_batch,
                    target_batch,
                    model,
                    device,
                    pad_token_id
                )

                batch_size = target_batch.size(0)

                # Weight each batch loss by its number of examples.
                total_loss += loss.item() * batch_size
                total_examples += batch_size

    finally:
        model.train(was_training)

    if total_examples == 0:
        return float("nan")

    return total_loss / total_examples
```

The source describes adding the batch losses and dividing by the number of batches. The implementation above uses a sample-weighted average. This matters when the final batch is smaller than the others: a small final batch should not receive the same total weight as a full batch when calculating the average loss over examples.

Example:

```python
train_loss = calc_loss_loader(train_loader, model, device)
val_loss = calc_loss_loader(val_loader, model, device)
test_loss = calc_loss_loader(test_loader, model, device)

print(f"Training loss:   {train_loss:.4f}")
print(f"Validation loss: {val_loss:.4f}")
print(f"Test loss:       {test_loss:.4f}")
```

---

## 6. Fine-Tuning the Model

### 6.1 What is actually being trained

The model begins with pre-trained GPT-2 parameters. The project does not need to update every parameter.

The trainable parameters in the described setup are:

1. The new two-class output head.
2. The final Transformer block.
3. The final normalization layer.

The earlier GPT-2 layers remain frozen.

This reduces the number of parameters that need gradient updates compared with full fine-tuning. It can also reduce training cost, although the model still needs to run its forward pass.

You can inspect the trainable parameters:

```python
for name, parameter in model.named_parameters():
    if parameter.requires_grad:
        print(name)
```

`requires_grad=True` means PyTorch will calculate gradients for that parameter during backpropagation.

### 6.2 The training loop, step by step

One **epoch** means one complete pass through the training DataLoader.

For every batch, the training process follows this sequence:

1. Set the model to training mode.
2. Reset gradients from the previous batch.
3. Run a forward pass.
4. Calculate the classification loss.
5. Run backpropagation with `loss.backward()`.
6. Update parameters with `optimizer.step()`.
7. Count the examples processed and increment the global step.
8. Periodically evaluate training and validation loss.

The central learning operation is:

$$
\theta_{\text{new}}
=
\theta_{\text{old}}
-
\alpha \nabla_{\theta} L
$$

Where:

- $\theta$ represents trainable model parameters.
- $\alpha$ is the learning rate.
- $L$ is the loss.
- $\nabla_{\theta}L$ is the gradient of the loss with respect to the parameters.

The optimizer determines how gradients are used to update the parameters.

### 6.3 AdamW optimizer

The project uses AdamW.

AdamW is an adaptive optimizer that maintains moving estimates related to gradients and squared gradients. It also applies weight decay in a decoupled way.

A typical setup is:

```python
trainable_parameters = [
    parameter
    for parameter in model.parameters()
    if parameter.requires_grad
]

optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=learning_rate,
    weight_decay=weight_decay
)
```

Here, `learning_rate` and `weight_decay` should be set to the values chosen for the experiment. The transcript discusses experimenting with these settings but does not provide enough reliable information to reproduce exact values from the spoken material alone.

**Why pass only trainable parameters?** Frozen parameters do not need optimizer updates. Passing only parameters with `requires_grad=True` makes the intention explicit and avoids keeping unnecessary parameters in the optimizer.

AdamW can help make optimization more stable and practical. It does **not** guarantee that the model will avoid local minima or that it will always converge faster than every alternative optimizer.

### 6.4 A reusable training function

The following implementation combines the steps described in the project. It assumes:

- `model(input_batch)` returns logits with shape `(B, T, 2)`.
- Labels are integer class IDs: `0` for not spam and `1` for spam.
- Inputs are right-padded with `pad_token_id`.
- The optimizer contains the trainable parameters.

```python
def train_classifier_simple(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs,
    eval_freq=50,
    eval_iter=5,
    pad_token_id=50256
):
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    examples_seen_history = []

    examples_seen = 0
    global_step = 0

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)

            # 1. Clear gradients left over from the previous batch.
            optimizer.zero_grad(set_to_none=True)

            # 2. Forward pass.
            logits = model(input_batch)

            # 3. Select the final valid token's class logits.
            message_logits = select_last_valid_logits(
                logits,
                input_batch,
                pad_token_id
            )

            # 4. Calculate the classification loss.
            loss = F.cross_entropy(message_logits, target_batch)

            # 5. Backpropagation: calculate gradients.
            loss.backward()

            # 6. Update trainable parameters.
            optimizer.step()

            # Count messages, not tokens.
            batch_size = input_batch.size(0)
            examples_seen += batch_size
            global_step += 1

            # Periodically evaluate a small number of batches.
            if global_step % eval_freq == 0:
                train_loss = calc_loss_loader(
                    train_loader,
                    model,
                    device,
                    num_batches=eval_iter,
                    pad_token_id=pad_token_id
                )

                val_loss = calc_loss_loader(
                    val_loader,
                    model,
                    device,
                    num_batches=eval_iter,
                    pad_token_id=pad_token_id
                )

                train_losses.append(train_loss)
                val_losses.append(val_loss)
                examples_seen_history.append(examples_seen)

                print(
                    f"Epoch {epoch + 1} | "
                    f"Step {global_step} | "
                    f"Examples seen {examples_seen} | "
                    f"Train loss {train_loss:.4f} | "
                    f"Validation loss {val_loss:.4f}"
                )

        # Accuracy is checked after each epoch.
        # eval_iter keeps this quick; use None for the full split.
        train_accuracy = calc_accuracy_loader(
            train_loader,
            model,
            device,
            num_batches=eval_iter,
            pad_token_id=pad_token_id
        )

        val_accuracy = calc_accuracy_loader(
            val_loader,
            model,
            device,
            num_batches=eval_iter,
            pad_token_id=pad_token_id
        )

        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)

        print(
            f"Epoch {epoch + 1} complete | "
            f"Train accuracy {train_accuracy * 100:.2f}% | "
            f"Validation accuracy {val_accuracy * 100:.2f}%"
        )

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies,
        "examples_seen": examples_seen_history
    }
```

#### Understanding the most important lines

| Code | Meaning |
|---|---|
| `model.train()` | Enables training behavior such as dropout |
| `optimizer.zero_grad(...)` | Clears gradients from the previous batch |
| `logits = model(input_batch)` | Runs the batch through GPT-2 and the classification head |
| `F.cross_entropy(...)` | Measures classification error |
| `loss.backward()` | Computes gradients for trainable parameters |
| `optimizer.step()` | Updates parameters using the optimizer |
| `examples_seen += batch_size` | Counts text messages processed |
| `global_step += 1` | Counts completed training batches |

Gradients accumulate by default in PyTorch. That is why they must be cleared before processing the next batch in this ordinary one-update-per-batch training loop.

### 6.5 Running the training process

Choose the device and training settings:

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)

num_epochs = 5  # Example value; choose based on validation performance.
learning_rate = 5e-5  # Example starting value, not a transcript-reported value.
weight_decay = 0.1     # Example starting value, not a transcript-reported value.

trainable_parameters = [
    parameter
    for parameter in model.parameters()
    if parameter.requires_grad
]

optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=learning_rate,
    weight_decay=weight_decay
)

history = train_classifier_simple(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    device=device,
    num_epochs=num_epochs,
    eval_freq=50,
    eval_iter=5,
    pad_token_id=50256
)
```

The values of `num_epochs`, `learning_rate`, and `weight_decay` above are illustrative starting values for showing how to call the function. They are not asserted to be the exact settings from the transcript. Select them using validation performance and the compute available to you.

---

## 7. Monitoring Training and Evaluating Performance

### 7.1 Evaluation frequency and evaluation iterations

Two settings control how often and how much evaluation is performed.

**Evaluation frequency (`eval_freq`)**

This controls how many training batches are processed before the training and validation losses are reported.

For example, with:

```python
eval_freq = 50
```

the function reports the losses after every 50 training batches.

If an epoch contains 130 batches, this produces evaluations around batch 50 and batch 100 during that epoch.

**Evaluation iterations (`eval_iter`)**

This controls how many batches are used for each quick evaluation.

For example:

```python
eval_iter = 5
```

means that each quick loss or accuracy calculation uses only five batches.

This makes monitoring faster. However, a five-batch measurement is only a partial estimate of the split's performance.

For final reporting, evaluate the complete training, validation, and test DataLoaders by leaving `num_batches=None`.

### 7.2 Interpreting loss curves

During successful learning, the training loss should generally decrease.

The validation loss helps indicate whether the model is learning patterns that generalize beyond the training examples.

Typical patterns:

| Training loss | Validation loss | Possible interpretation |
|---|---|---|
| Decreasing | Decreasing | The model is learning and validation performance is improving |
| Decreasing | Increasing | Possible overfitting |
| High and flat | High and flat | Possible underfitting, optimization problems, or a learning rate issue |
| Decreasing | Much lower than training | Possible regularization effects or differences between the splits; investigate the setup |

A widening gap where training loss keeps falling while validation loss rises is a common sign of overfitting.

Do not diagnose overfitting from a single measurement. Look at the trend across multiple evaluation points.

### 7.3 Interpreting the reported results

The transcript reports several distinct measurements. They should not be mixed together.

#### Before fine-tuning

The model is evaluated before backpropagation has trained the classification setup. The reported quick accuracy measurements are approximately:

| Split | Initial accuracy |
|---|---:|
| Training | 46% |
| Validation | 45% |
| Testing | 48% |

These are reported using only a limited number of batches, not necessarily the complete splits. They illustrate that the unoptimized classifier is performing poorly.

#### During fine-tuning

The transcript reports an intermediate run with:

- Training loss around `0.083`.
- Validation loss around `0.074`.
- Training accuracy around `100%`.
- Validation accuracy around `97.5%`.

The transcript explicitly notes that the quick evaluation plots use only five batches. These values should therefore not be treated as full-dataset metrics.

#### After evaluating complete splits

The transcript later reports the following accuracy measurements using the complete DataLoaders:

| Split | Reported accuracy |
|---|---:|
| Training | 97% |
| Validation | 97% |
| Testing | 95% |

The full test accuracy is the most relevant of these three for estimating performance on held-out examples, provided that the test split was not used to make tuning decisions.

A small training–test gap can be consistent with some overfitting, but accuracy alone does not establish the cause. The loss curves, confusion matrix, and class-specific precision and recall provide additional information.

### 7.4 Practical experiments

The transcript suggests experimenting with:

- Learning rate.
- Weight decay.
- Dropout rate.
- How many Transformer blocks are unfrozen.
- Whether more of the pre-trained model should be fine-tuned.

Change one factor at a time where possible, and compare validation performance. Keep the test set for the final evaluation rather than repeatedly selecting settings based on test results.

For a spam classifier, accuracy is not the only useful metric. Also inspect:

- **Precision:** Of messages predicted as spam, how many are actually spam?
- **Recall:** Of all actual spam messages, how many did the model detect?
- **F1 score:** A combined measure of precision and recall.

This is useful because a false positive can incorrectly send a legitimate message to spam, while a false negative can allow a spam message through.

---

## 8. Classifying New Text Messages

### 8.1 Inference pipeline

After training, a new message can be classified without repeating the training process.

The inference pipeline is:

1. Receive a text message.
2. Encode it into GPT-2 token IDs.
3. Determine the fixed input length used by the training pipeline.
4. Truncate messages that exceed that length.
5. Pad shorter messages with the configured padding token.
6. Add a batch dimension.
7. Pass the tensor through the fine-tuned model.
8. Select the logits at the last valid token.
9. Apply `argmax` to obtain the predicted class.
10. Convert the class ID into a readable label.

The tokenizer and preprocessing rules used at inference must match those used during training.

### 8.2 Inference function

The source uses GPT-2's byte-pair tokenizer and the model's positional-embedding table to determine the supported context length. GPT-2 Small has a context length of 1,024 positions.

The project's training messages were padded to a maximum sequence length of approximately 120 tokens. The inference function should use the same training sequence length, while never exceeding the model's context length.

```python
import torch


def classify_text(
    text,
    model,
    tokenizer,
    device,
    max_length,
    pad_token_id=50256
):
    """
    Predict whether a text message is spam or not spam.

    max_length should match the sequence length used during training.
    """

    # 1. Tokenize the input message.
    token_ids = tokenizer.encode(text)

    if len(token_ids) == 0:
        raise ValueError("The input message must contain at least one token.")

    if max_length < 1:
        raise ValueError("max_length must be at least 1.")

    # 2. Truncate inputs that are longer than the training sequence length.
    token_ids = token_ids[:max_length]

    # Record the actual message length before right-padding.
    valid_length = len(token_ids)

    # 3. Right-pad the message to the fixed training length.
    token_ids += [pad_token_id] * (max_length - valid_length)

    # 4. Convert token IDs to a tensor and add the batch dimension.
    input_tensor = torch.tensor(
        token_ids,
        dtype=torch.long
    ).unsqueeze(0).to(device)

    was_training = model.training
    model.eval()

    try:
        with torch.inference_mode():
            # 5. Obtain model logits: (1, sequence_length, 2).
            logits = model(input_tensor)

            # 6. Select the last real token, not the final padding position.
            message_logits = logits[:, valid_length - 1, :]

            # 7. Select the class with the highest logit.
            predicted_class = torch.argmax(
                message_logits,
                dim=-1
            ).item()

    finally:
        model.train(was_training)

    # 8. Convert the class ID to a readable label.
    class_names = {
        0: "Not spam",
        1: "Spam"
    }

    return class_names[predicted_class]
```

Example call:

```python
message = "You have won a cash reward. Claim your prize now!"

prediction = classify_text(
    text=message,
    model=model,
    tokenizer=tokenizer,
    device=device,
    max_length=120
)

print(prediction)
```

**Why does `valid_length - 1` matter?** The input is right-padded. The actual message may end well before the fixed tensor length. Selecting the last real token ensures that the classifier uses the message's final content position rather than a padding position.

If your training data stores each original sequence length or uses an attention mask, use that information consistently rather than trying to infer lengths from token values.

### 8.3 Example predictions

The transcript demonstrates the classifier with two examples:

| Example message | Expected class |
|---|---|
| A message claiming the recipient has won a cash reward | Spam |
| “Hey, just wanted to check if we are still on for dinner tonight. Let me know.” | Not spam |

These examples illustrate the inference call. A couple of successful examples do not establish real-world reliability; performance should be measured on a representative held-out dataset.

---

## 9. Saving and Loading the Fine-Tuned Model

Fine-tuning can take time. Saving the trained parameters allows the model to be reused without repeating the entire training process.

### Save the model weights

```python
torch.save(
    model.state_dict(),
    "gpt2_spam_classifier.pth"
)
```

`state_dict()` contains the model's learned parameters and registered buffers.

### Load the saved weights

First, recreate the exact same model architecture, including the two-class classification head. Then load the saved state dictionary:

```python
model = GPTModel(cfg)
model.load_state_dict(
    torch.load(
        "gpt2_spam_classifier.pth",
        map_location=device
    )
)

model.to(device)
model.eval()
```

`GPTModel(cfg)` is a placeholder for the same model class and configuration used during training. The architecture must match the saved parameter names and tensor shapes.

### What else should be saved?

For a reproducible project, also keep the information needed to recreate preprocessing and inference:

- Model configuration.
- Tokenizer identity or configuration.
- Class mapping (`0 = not spam`, `1 = spam`).
- Maximum sequence length.
- Padding token ID.
- Training configuration.

To resume training rather than only perform inference, also save the optimizer state and relevant training progress:

```python
checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "epoch": epoch,
    "config": cfg
}

torch.save(checkpoint, "gpt2_spam_checkpoint.pth")
```

The model architecture must still be recreated before loading these states. Only load checkpoint files from sources you trust.

---

## 10. Important Implementation Details and Common Mistakes

### 1. Applying softmax before `argmax` is optional

Use `argmax` directly on logits when only the predicted class is needed. Softmax is useful when actual probability values are required.

### 2. Do not apply softmax before `F.cross_entropy`

Pass raw logits and integer class labels to `F.cross_entropy`. Applying softmax first is unnecessary and changes the input expected by the loss function.

### 3. Match the output and target shapes

For a batch of messages:

- Selected logits: `(B, 2)`
- Target labels: `(B,)`

Do not pass all token-level logits `(B, T, 2)` directly to this message-level loss function.

### 4. Select the last real token, not automatically the last tensor position

Right-padding means that `logits[:, -1, :]` may refer to a padding token. Use stored sequence lengths, an attention mask, or a carefully defined padding-token convention to select each message's final valid token.

### 5. Clear gradients before each update

PyTorch accumulates gradients. For the ordinary one-update-per-batch loop, call `optimizer.zero_grad()` before `loss.backward()`.

### 6. Use the correct model mode

- `model.train()` for training.
- `model.eval()` for evaluation and inference.

Evaluation should also disable gradient tracking, for example with `torch.inference_mode()`.

### 7. Distinguish quick evaluation from full evaluation

A measurement based on five batches is useful for monitoring but is not the same as a metric calculated over the entire split.

### 8. Track examples, not tokens, for this task

The training loop counts text messages with `input_batch.size(0)`. This differs from next-token pre-training, where the number of target tokens is often tracked.

### 9. AdamW does not guarantee avoidance of local minima

AdamW is an adaptive optimizer with decoupled weight decay. It is not a guarantee that optimization will avoid local minima or that a particular run will converge to the global minimum.

### 10. Do not interpret accuracy as the complete evaluation

Also examine precision, recall, F1 score, and a confusion matrix, particularly when false spam detections and missed spam messages have different costs.

### 11. Preserve the train/validation/test separation

Use the training split to update parameters, the validation split to make model-development decisions, and the test split for final held-out evaluation.

### 12. Keep inference preprocessing identical to training

Use the same tokenizer, tokenization rules, truncation length, padding convention, and class mapping. A mismatch can make predictions unreliable even if the model loaded successfully.

---

## 11. Complete Project Flow

```mermaid
flowchart TD
    A[SMS Spam Collection] --> B[Balance the classes]
    B --> C[Train / Validation / Test split]
    C --> D[Tokenize messages]
    D --> E[Pad or truncate to fixed length]
    E --> F[DataLoaders]
    F --> G[Pre-trained GPT-2]
    G --> H[Replace vocabulary head with 2-class head]
    H --> I[Select trainable parameters]
    I --> J[Forward pass]
    J --> K[Select last valid token logits]
    K --> L[Cross-entropy loss]
    L --> M[Backpropagation]
    M --> N[AdamW parameter update]
    N --> O{More batches / epochs?}
    O -- Yes --> J
    O -- No --> P[Full train and validation evaluation]
    P --> Q[Final test evaluation]
    Q --> R[Classify unseen messages]
    R --> S[Save model weights and configuration]
```

The key distinction is that fine-tuning is still a training process. Pre-trained weights provide a useful starting point, but the task-specific labels are needed to adapt the model for spam classification.

---

## 12. Key Takeaways

- GPT-2 can be adapted for classification by replacing its vocabulary prediction head with a task-specific classification head.
- In this project, the classifier produces two logits: class `0` for not spam and class `1` for spam.
- `argmax` converts class scores into predicted class IDs.
- Accuracy measures the percentage of correct predictions.
- Cross-entropy is differentiable and provides the training signal for backpropagation.
- The training loop performs a forward pass, calculates loss, computes gradients, and updates trainable parameters.
- AdamW is used as the optimizer in the described experiment.
- Quick evaluation on a few batches is useful for monitoring, but final metrics should use complete splits.
- Inference repeats the training-time tokenization and sequence preparation steps.
- Save the fine-tuned parameters so the model can be reused without training again.
- The same general structure can be adapted to other supervised text-classification datasets, provided the labels, data preparation, output head, and evaluation are changed appropriately.

The next conceptual stage after classification fine-tuning is instruction fine-tuning, where a model is trained to respond to structured instructions rather than only predict a fixed class label.

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **Logits** | Raw class scores produced by the model before softmax |
| **Softmax** | Converts logits into a probability distribution |
| **Argmax** | Returns the index of the largest value |
| **Target label** | The correct class provided by the dataset |
| **Predicted label** | The class selected by the model |
| **Accuracy** | Fraction of examples predicted correctly |
| **Cross-entropy** | A differentiable loss that penalizes low probability assigned to the correct class |
| **Backpropagation** | Computes gradients of the loss with respect to model parameters |
| **Gradient** | Indicates how the loss changes with a parameter |
| **Optimizer** | Uses gradients to update trainable parameters |
| **AdamW** | Adaptive optimizer with decoupled weight decay |
| **Epoch** | One complete pass through the training dataset |
| **Batch** | A group of examples processed together |
| **Global step** | Number of training batches processed |
| **Validation set** | Data used to monitor and tune a model during development |
| **Test set** | Held-out data used for final evaluation |
| **Inference** | Using a trained model to make predictions |
| **Fine-tuning** | Further training a pre-trained model on a task-specific dataset |
| **Padding** | Adding token IDs so sequences in a batch have equal length |
| **Truncation** | Removing tokens beyond a specified maximum sequence length |
| **State dictionary** | A mapping of a PyTorch model's parameter and buffer names to tensors |

---

## References

- Source: *Coding a fine-tuned LLM spam classification model | From Scratch*
- [Original source](https://2outube.com/watch?v=0PpxZ3kNPWo)
