# Saving and Loading LLM Model Weights Using PyTorch

## Table of Contents

- [1. Why Saving and Loading Model Weights Matters](#1-why-saving-and-loading-model-weights-matters)
- [2. Model Architecture vs. Model Weights](#2-model-architecture-vs-model-weights)
- [3. Understanding `state_dict()`](#3-understanding-state_dict)
  - [3.1 What a model state dictionary contains](#31-what-a-model-state-dictionary-contains)
  - [3.2 Inspecting the state dictionary](#32-inspecting-the-state-dictionary)
- [4. Saving Model Weights](#4-saving-model-weights)
- [5. Loading Model Weights](#5-loading-model-weights)
  - [5.1 Recreate the same model architecture](#51-recreate-the-same-model-architecture)
  - [5.2 Load the saved weights](#52-load-the-saved-weights)
  - [5.3 Check the model's mode](#53-check-the-models-mode)
- [6. Why Saving Only Model Weights Is Not Enough to Resume Training](#6-why-saving-only-model-weights-is-not-enough-to-resume-training)
- [7. Understanding the Optimizer State Dictionary](#7-understanding-the-optimizer-state-dictionary)
- [8. Saving a Training Checkpoint](#8-saving-a-training-checkpoint)
- [9. Loading a Checkpoint and Resuming Training](#9-loading-a-checkpoint-and-resuming-training)
- [10. A Complete Save-and-Resume Example](#10-a-complete-save-and-resume-example)
- [11. Important Concepts and Common Mistakes](#11-important-concepts-and-common-mistakes)
- [12. Practical Checklist](#12-practical-checklist)
- [13. Key Takeaways](#13-key-takeaways)
- [References](#references)

---

## 1. Why Saving and Loading Model Weights Matters

Training a large language model can require substantial computation. A GPT-style model may contain millions or billions of trainable parameters. Repeating the entire training process every time a Python session closes would waste time and compute.

Saving a model allows you to preserve its learned parameters and reuse them later. Loading restores those parameters into a newly created model with a compatible architecture.

**Practical example:** Imagine training a model for several hours in a notebook. You save its weights before closing the notebook. The next day, you recreate the model architecture, load the weights, and continue using the model without starting from random initialization.

There are two related but different goals:

- **Inference or generation:** Load the learned model weights so the model can make predictions.
- **Resuming training:** Restore both the model weights and the optimizer state so optimization can continue from its previous state.

---

## 2. Model Architecture vs. Model Weights

A model has two important parts:

| Part | Meaning | Example |
|---|---|---|
| Architecture | The structure and operations defined by the model class | Embedding layers, attention blocks, feed-forward layers, output head |
| Weights | The learned numerical values used by those operations | Matrices and bias vectors learned during training |

The model class defines *how computation happens*. The weights determine *what the model has learned*.

A state-dictionary file normally stores the model's state, not the Python source code that defines its architecture. Therefore, you must define or import a compatible model class before loading its state dictionary.

**Analogy:** The architecture is like the design of a machine; the weights are the calibrated settings installed inside that machine. Saving the settings does not recreate the machine's design.

---

## 3. Understanding `state_dict()`

PyTorch modules provide the `state_dict()` method:

```python
model_state = model.state_dict()
```

It returns a mapping from names to tensors representing the module's state. This commonly includes:

- Learnable parameters, such as weights and biases.
- Persistent buffers maintained by modules, such as BatchNorm running statistics when such layers are present.

For a GPT-style model, the state dictionary can contain tensors for token embeddings, positional embeddings, attention projections, feed-forward layers, normalization parameters, and the output projection.

### 3.1 What a model state dictionary contains

A simplified state dictionary might look conceptually like this:

```python
{
    "token_embedding.weight": tensor(...),
    "position_embedding.weight": tensor(...),
    "transformer_blocks.0.attention.query.weight": tensor(...),
    "transformer_blocks.0.feed_forward.weight": tensor(...),
    "final_norm.weight": tensor(...),
}
```

The exact names depend on how the model class and its submodules are defined. The example above is illustrative; it is not a guaranteed naming scheme for every GPT implementation.

### 3.2 Inspecting the state dictionary

```python
# Get the dictionary containing the model's state.
state_dict = model.state_dict()

# Print each entry's name and tensor shape.
for name, tensor in state_dict.items():
    print(name, tensor.shape)
```

This is useful when checking whether a checkpoint contains the tensors you expect or diagnosing a loading mismatch.

---

## 4. Saving Model Weights

Use `torch.save()` to serialize the model's state dictionary to a file.

```python
import torch

# Save only the model's learned state.
torch.save(model.state_dict(), "model.pth")
```

### How this works

1. `model.state_dict()` collects the model's named state tensors.
2. `torch.save()` writes that state to the specified file.
3. The file can later be loaded into a compatible model instance.

The `.pth` extension is a common naming convention for PyTorch files. It is not a special requirement; the important part is that the file contains data that your loading code understands.

**When to use this:** Saving only the model state is often enough when you want to run inference or generate text later.

---

## 5. Loading Model Weights

Loading model weights requires two main steps: recreate the architecture and load the saved state into it.

### 5.1 Recreate the same model architecture

```python
# GPTModel and GPT_CONFIG must be defined or imported first.
model = GPTModel(GPT_CONFIG)
```

The model must be compatible with the saved state. In practice, its parameter names and tensor shapes must match the checkpoint. A different architecture, vocabulary size, embedding dimension, or number of layers can cause loading errors.

### 5.2 Load the saved weights

```python
import torch

# Select the device where the model should be loaded.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Read the saved state dictionary and map its tensors to the selected device.
state_dict = torch.load(
    "model.pth",
    map_location=device,
    weights_only=True,
)

# Copy the saved values into the model's corresponding parameters and buffers.
model.load_state_dict(state_dict)

# Move the model itself to the selected device.
model.to(device)

# Use inference behavior for prediction or text generation.
model.eval()
```

`map_location` controls where tensors are loaded. It is helpful when a checkpoint was saved on a different device from the one currently available.

`weights_only=True` is appropriate for a state dictionary containing tensors and supported basic types. It also avoids unrestricted object unpickling. Only load files from sources you trust, and consult the PyTorch serialization documentation when loading more complex checkpoint objects.

### 5.3 Check the model's mode

These two methods serve different purposes:

```python
model.eval()   # Evaluation/inference behavior.
model.train()  # Training behavior.
```

Calling `model.eval()` does not train the model. Calling `model.train()` also does not start training by itself. These methods switch the behavior of certain layers, especially Dropout and BatchNorm.

For inference, use evaluation mode and disable gradient tracking:

```python
model.eval()

with torch.inference_mode():
    logits = model(input_ids)
```

The exact shape of `logits` depends on the model's forward method. For a GPT language model, it is commonly `(batch_size, sequence_length, vocabulary_size)`.

---

## 6. Why Saving Only Model Weights Is Not Enough to Resume Training

Saving model weights preserves the model's current learned state. However, many optimizers maintain their own internal state while training.

For example, Adam and AdamW maintain running estimates related to gradients and squared gradients. These values influence future parameter updates.

Suppose training proceeds as follows:

1. The model completes several batches.
2. AdamW updates its internal moving averages.
3. You save only the model weights.
4. You close the session and later create a new optimizer.

The model can recover its learned weights, but the newly created optimizer does not automatically recover the previous optimizer history. Training can continue, but it is not an exact continuation of the earlier optimizer state.

For a more faithful training restart, save both:

- `model.state_dict()`
- `optimizer.state_dict()`

A complete training workflow may also save the epoch, global step, learning-rate scheduler, mixed-precision scaler, random-number generator states, and relevant configuration.

---

## 7. Understanding the Optimizer State Dictionary

An optimizer also provides a `state_dict()` method:

```python
optimizer_state = optimizer.state_dict()
```

For AdamW, its state can include information such as:

- Per-parameter optimization state, including running gradient statistics.
- The optimizer's parameter groups.
- Hyperparameters such as learning rate and weight decay.
- Step counters used by the optimizer.

The exact contents depend on the optimizer and its configuration.

The optimizer state is separate from the model state:

| State dictionary | What it preserves | Main purpose |
|---|---|---|
| `model.state_dict()` | Model parameters and persistent buffers | Reuse learned model state |
| `optimizer.state_dict()` | Optimizer state and parameter-group settings | Continue optimization with its prior history |

---

## 8. Saving a Training Checkpoint

A checkpoint can be a dictionary containing both state dictionaries.

```python
import torch

checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
}

torch.save(checkpoint, "model_and_optimizer.pth")
```

This follows the central pattern from the source material: save the model state and optimizer state together in one file.

For a more useful training checkpoint, include progress information as well:

```python
checkpoint = {
    "epoch": epoch,
    "global_step": global_step,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "config": GPT_CONFIG,
}

torch.save(checkpoint, "training_checkpoint.pth")
```

Here, `epoch`, `global_step`, and `GPT_CONFIG` must be variables already defined in your training code. This extended format is a practical addition for tracking progress; the essential model-and-optimizer pattern is unchanged.

---

## 9. Loading a Checkpoint and Resuming Training

To restore a checkpoint, recreate the model and optimizer first, then load their saved states.

```python
import torch

# Select the device used for the resumed run.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Recreate the model architecture.
model = GPTModel(GPT_CONFIG).to(device)

# Recreate the optimizer with the same model parameters.
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=4e-4,
    weight_decay=0.1,
)

# Load the checkpoint tensors onto the selected device.
checkpoint = torch.load(
    "training_checkpoint.pth",
    map_location=device,
    weights_only=True,
)

# Restore the model's parameters and persistent buffers.
model.load_state_dict(checkpoint["model_state_dict"])

# Restore the optimizer's internal state and parameter groups.
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

# Recover progress metadata if it was saved.
start_epoch = checkpoint["epoch"] + 1
global_step = checkpoint["global_step"]

# Switch to training behavior before continuing the training loop.
model.train()
```

### Why initialize the optimizer before loading its state?

The optimizer needs references to the model's parameters. Therefore:

1. Create the model.
2. Create the optimizer using `model.parameters()`.
3. Load the model state.
4. Load the optimizer state.
5. Continue the training loop.

When resuming, use compatible model and optimizer definitions. If you intentionally change parameter groups or optimizer settings, understand how those changes interact with the saved optimizer state.

> **Note:** The example above assumes the checkpoint was saved with the shown keys and contains only tensors and basic supported values. If you save custom Python objects, the safer `weights_only=True` loading path may reject them. Prefer storing simple metadata and tensors, or follow the official PyTorch guidance for trusted custom checkpoints.

---

## 10. A Complete Save-and-Resume Example

The following small example demonstrates the checkpoint workflow with a simple neural network. It is intentionally smaller than a GPT model so the saving and loading logic is easy to see.

```python
import torch
from torch import nn

# A small model used only to demonstrate checkpoint saving.
class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        )

    def forward(self, x):
        return self.layers(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SmallModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# One illustrative training update.
features = torch.randn(8, 4, device=device)
labels = torch.randint(0, 2, (8,), device=device)

model.train()
optimizer.zero_grad(set_to_none=True)
logits = model(features)
loss = loss_fn(logits, labels)
loss.backward()
optimizer.step()

# Save model state and optimizer state together.
checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "completed_steps": 1,
}
torch.save(checkpoint, "small_model_checkpoint.pth")

# Create fresh model and optimizer objects, as after restarting a session.
restored_model = SmallModel().to(device)
restored_optimizer = torch.optim.AdamW(
    restored_model.parameters(),
    lr=1e-3,
)

# Restore the saved training state.
restored_checkpoint = torch.load(
    "small_model_checkpoint.pth",
    map_location=device,
    weights_only=True,
)
restored_model.load_state_dict(restored_checkpoint["model_state_dict"])
restored_optimizer.load_state_dict(
    restored_checkpoint["optimizer_state_dict"]
)

print("Restored completed steps:", restored_checkpoint["completed_steps"])
```

This example demonstrates the state restoration sequence. It is not a full language-model training script, and the single update is only there to create a non-initial model state before saving.

---

## 11. Important Concepts and Common Mistakes

### 11.1 Confusing `state_dict()` with the model object

`model.state_dict()` returns the model's state mapping. It is not the model architecture or the complete Python model object.

### 11.2 Forgetting to recreate the architecture

A state dictionary cannot automatically reconstruct a custom `GPTModel` class. Define the matching model architecture before calling `load_state_dict()`.

### 11.3 Loading into an incompatible architecture

Parameter names and tensor shapes must match. Changing the vocabulary size, embedding dimension, number of layers, or other architectural settings may make a checkpoint incompatible.

### 11.4 Saving model weights but forgetting optimizer state

This is sufficient for many inference use cases, but it discards optimizer history needed for a faithful training restart.

### 11.5 Thinking `model.train()` starts training

It only changes the behavior of layers that distinguish training from evaluation. A training loop still needs a forward pass, loss calculation, backward pass, and optimizer step.

### 11.6 Forgetting device placement

A checkpoint may have been saved on a different device. Use `map_location` to control where its tensors are loaded, then ensure the model and input tensors are on compatible devices.

### 11.7 Loading untrusted checkpoint files

PyTorch checkpoint loading uses serialization mechanisms that can involve Python object reconstruction. Do not load arbitrary checkpoint files from unknown sources. Prefer state dictionaries and `weights_only=True` when the saved structure supports it.

### 11.8 Assuming model plus optimizer state is every possible training detail

For exact or highly reproducible continuation, other state may matter, including scheduler state, mixed-precision scaler state, random-number generator states, data-sampler progress, and the training configuration. Save the extra state required by your training setup.

---

## 12. Practical Checklist

### Saving for inference

- [ ] Save `model.state_dict()`.
- [ ] Keep the model configuration and architecture definition.
- [ ] Recreate a compatible model before loading.
- [ ] Load using an appropriate `map_location`.
- [ ] Call `model.eval()` before inference.

### Saving for continued training

- [ ] Save `model.state_dict()`.
- [ ] Save `optimizer.state_dict()`.
- [ ] Save the current epoch and global step.
- [ ] Save scheduler/scaler/RNG/sampler states when your setup uses them.
- [ ] Restore the model and optimizer before continuing the loop.
- [ ] Call `model.train()` before the next training update.

---

## 13. Key Takeaways

1. `model.state_dict()` provides the model's parameters and persistent buffers.
2. `torch.save()` can write a state dictionary to a checkpoint file.
3. `model.load_state_dict()` restores that state into a compatible model architecture.
4. Saving only model weights is usually enough for inference, but not for restoring the optimizer's training history.
5. `optimizer.state_dict()` preserves optimizer state such as AdamW's running statistics and parameter-group settings.
6. A training checkpoint should preserve the additional progress and training state needed by the particular training setup.
7. `model.eval()` and `model.train()` switch model behavior; neither method performs a training step by itself.

---

## References

- Source: “Saving and loading LLM model weights using PyTorch” — [Transcript source](https://2outube.com/watch?v=Bc-9sf0VihQ)
- PyTorch documentation: [Saving and Loading Models](https://pytorch.org/tutorials/beginner/saving_loading_models.html)
- PyTorch documentation: [Serialization semantics](https://pytorch.org/docs/stable/notes/serialization.html)
