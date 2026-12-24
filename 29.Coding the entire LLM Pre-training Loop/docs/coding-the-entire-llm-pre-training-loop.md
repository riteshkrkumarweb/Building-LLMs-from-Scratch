# Coding the Entire LLM Pre-Training Loop

## Table of Contents

- [1. Overview](#1-overview)
- [2. What Pre-Training Actually Does](#2-what-pre-training-actually-does)
- [3. Dataset and Model Setup](#3-dataset-and-model-setup)
  - [3.1 The text dataset](#31-the-text-dataset)
  - [3.2 Training and validation split](#32-training-and-validation-split)
  - [3.3 Input-target pairs](#33-input-target-pairs)
  - [3.4 Batch and tensor dimensions](#34-batch-and-tensor-dimensions)
- [4. Forward Pass: From Tokens to Logits](#4-forward-pass-from-tokens-to-logits)
- [5. Cross-Entropy Loss](#5-cross-entropy-loss)
- [6. Backpropagation and Gradient Descent](#6-backpropagation-and-gradient-descent)
  - [6.1 What `loss.backward()` does](#61-what-lossbackward-does)
  - [6.2 Why gradients must be cleared](#62-why-gradients-must-be-cleared)
  - [6.3 What `optimizer.step()` does](#63-what-optimizerstep-does)
- [7. AdamW Optimizer](#7-adamw-optimizer)
- [8. The Complete Training Loop](#8-the-complete-training-loop)
  - [8.1 Calculate the loss for one batch](#81-calculate-the-loss-for-one-batch)
  - [8.2 Calculate loss over a data loader](#82-calculate-loss-over-a-data-loader)
  - [8.3 Evaluate the model](#83-evaluate-the-model)
  - [8.4 Generate a sample after each epoch](#84-generate-a-sample-after-each-epoch)
  - [8.5 Train the model](#85-train-the-model)
- [9. Training Configuration](#9-training-configuration)
- [10. Understanding the Model Parameter Count](#10-understanding-the-model-parameter-count)
- [11. Reading the Training Results](#11-reading-the-training-results)
  - [11.1 Training loss versus validation loss](#111-training-loss-versus-validation-loss)
  - [11.2 What generated text tells us](#112-what-generated-text-tells-us)
  - [11.3 Why the model overfits](#113-why-the-model-overfits)
- [12. Important PyTorch Modes](#12-important-pytorch-modes)
- [13. Common Mistakes](#13-common-mistakes)
- [14. Complete Workflow at a Glance](#14-complete-workflow-at-a-glance)
- [15. Key Takeaways](#15-key-takeaways)
- [16. Glossary](#16-glossary)
- [References](#references)

---

## 1. Overview

A language model can produce logits and a loss value during a forward pass, but that alone does not train the model. Training requires a repeated process:

1. Take a batch of token sequences and their next-token targets.
2. Pass the inputs through the GPT model to obtain logits.
3. Calculate cross-entropy loss against the targets.
4. Backpropagate the loss to calculate gradients.
5. Update the model parameters using an optimizer.
6. Repeat for the remaining batches and for multiple epochs.
7. Periodically measure training and validation loss.

The central idea is that **the model learns by changing its parameters so that its next-token predictions become more likely to match the targets**.

This note follows the small-book experiment described in the source. It focuses on the training procedure rather than rebuilding the GPT architecture, tokenizer, or dataset classes from scratch. Those components are assumed to have been defined in the preceding implementation work.

### The complete training cycle

```text
Input token batch + target token batch
                 |
                 v
             GPT model
                 |
                 v
              Logits
                 |
                 v
       Cross-entropy loss
                 |
                 v
          loss.backward()
                 |
                 v
       Gradients on parameters
                 |
                 v
        optimizer.step()
                 |
                 v
       Updated model parameters
                 |
                 v
       Process the next batch
```

Validation and text generation are additional checks. They help us inspect progress, but they do not update the model parameters.

## 2. What Pre-Training Actually Does

Pre-training is the process of learning model parameters from a large collection of text. In an autoregressive language model, the learning objective is next-token prediction.

For example, consider this token sequence:

```text
Input:  I       had      always     thought
Target: had     always   thought    Jack
```

Each position supplies a prediction task:

| Context available to the model | Correct next token |
|---|---|
| `I` | `had` |
| `I had` | `always` |
| `I had always` | `thought` |
| `I had always thought` | `Jack` |

The model is not given manually created labels like a conventional image-classification dataset. The text itself supplies the targets: shift the token sequence by one position.

The model initially has randomly initialized or otherwise untrained parameters. Its predictions are therefore not expected to match the targets. The training loop measures the prediction error and uses gradients to improve the parameters.

### Training versus inference

| Activity | What happens? | Are parameters updated? |
|---|---|---:|
| Training | Forward pass, loss, backward pass, optimizer update | Yes |
| Validation | Forward pass and loss calculation | No |
| Text generation | Repeatedly predict and append the next token | No |

A forward pass is required in all three activities, but only the training phase performs backpropagation and optimizer updates.

## 3. Dataset and Model Setup

### 3.1 The text dataset

The experiment uses *The Verdict*, a short story by Edith Wharton. It is selected because it is small enough to make the example practical on a personal computer.

The source describes the dataset approximately as:

- Around 20,000 characters.
- Around 5,000 tokens after tokenization.
- GPT-2-style byte-pair encoding (BPE) tokenization.

The important point is that a word is not necessarily one token. A tokenizer can represent a word as one token, multiple subword tokens, or smaller byte-level pieces.

**Why tokenize the text?** Neural networks operate on numerical tensors. Tokenization converts text into token IDs, which can then be used to look up embeddings and passed through the model.

### 3.2 Training and validation split

The source uses a 90/10 split:

- The first 90% of the tokenized text is reserved for training.
- The remaining 10% is reserved for validation.

For a text stream, a contiguous split is a useful way to hold out a later section of text. The model is trained on the earlier section and evaluated on text that was not included in its training windows.

Conceptual example:

```text
Complete token sequence
|--------------------------------------------------|
|                Training: 90%       | Validation |
|                                     |    10%     |
|--------------------------------------------------|
```

The split should be performed before constructing the training and validation windows. This keeps the held-out validation section separate from the training examples.

**Why use validation data?** A low training loss only tells us that the model is fitting the training examples. Validation loss gives us evidence about how well it predicts text that was withheld from training.

### 3.3 Input-target pairs

For an autoregressive language model, targets are produced by shifting the input sequence one token to the left relative to the input window.

Suppose the token stream is:

```text
A, B, C, D, E, F, G, H
```

With a context length of four and a stride of four, the windows can be:

| Sample | Input | Target |
|---|---|---|
| 1 | `A B C D` | `B C D E` |
| 2 | `E F G H` | `F G H ...` |

The final target window requires one token beyond the final input token. A dataset implementation must avoid creating a window when it cannot create a complete target of the required length. The example above is only a simplified illustration of the shifting operation.

For a real text sequence, token IDs—not words—are used. The input and target tensors have matching shapes.

#### Context length

The **context length** is the maximum number of preceding tokens supplied to the model for one prediction window.

In the implementation described here:

```python
context_length = 256
```

Each sample contains 256 input token IDs and 256 target token IDs.

#### Stride

The **stride** is the number of token positions by which the window moves before the next input-target pair is created.

- `stride = 1`: windows overlap heavily and produce many training examples.
- `stride = context_length`: windows do not overlap, while moving through the token stream in context-sized steps.

The experiment uses a stride equal to the context length for the illustrated data-loader setup.

### 3.4 Batch and tensor dimensions

The source uses a batch size of two and a context length of 256.

For one batch:

```text
Input batch:  (2, 256)
Target batch: (2, 256)
```

Interpretation:

- `2` is the batch size: two independent token windows are processed together.
- `256` is the number of token positions in each window.

The model returns a vocabulary-sized prediction vector for every token position:

```text
Logits: (2, 256, 50257)
```

Here, `50257` is the vocabulary size used in the GPT-2 tokenizer/model configuration.

The batch dimension is not the same thing as the sequence length. Keeping the dimensions clear is essential when calculating the loss.

## 4. Forward Pass: From Tokens to Logits

The input token IDs pass through the GPT architecture. The high-level flow is:

1. Token embeddings convert token IDs into vectors.
2. Positional embeddings add information about token positions.
3. Dropout is applied during training.
4. Transformer blocks process the sequence using causal self-attention and feed-forward layers.
5. A final normalization and output projection produce vocabulary logits.

The output is a three-dimensional tensor:

$$
\text{logits shape} = (B, T, V)
$$

where:

- $B$ = batch size.
- $T$ = sequence length or context length.
- $V$ = vocabulary size.

For this experiment:

$$
(B, T, V) = (2, 256, 50257)
$$

At each of the 256 sequence positions, the model produces 50,257 scores. Each score corresponds to one possible next token in the vocabulary.

### What is a logit?

A logit is an unnormalized score. It is not itself a probability and does not need to be between zero and one.

A softmax operation can transform a vocabulary logit vector into probabilities whose values sum to one. However, when using PyTorch's `torch.nn.functional.cross_entropy`, pass the raw logits directly. The loss function performs the required log-softmax calculation internally.

**Important:** Do not apply `softmax` before `F.cross_entropy` in the usual classification/next-token training path.

## 5. Cross-Entropy Loss

Cross-entropy measures how much probability the model assigns to the correct target token.

For one prediction position, let $p$ be the model's predicted probability for the correct target token. The negative log-likelihood contribution is:

$$
\mathcal{L} = -\log(p)
$$

Examples:

| Probability assigned to the correct token | Negative log-likelihood |
|---:|---:|
| 0.90 | Low loss |
| 0.50 | Higher loss |
| 0.01 | Very high loss |

The model is encouraged to assign higher probability to the correct next token. Cross-entropy aggregates the prediction errors across token positions and examples in the batch.

For a batch of next-token predictions, PyTorch expects:

- Logits shaped `(B, T, V)` or flattened to `(B*T, V)`.
- Integer target token IDs shaped `(B, T)` or flattened to `(B*T,)`.
- Target IDs with an integer type such as `torch.long`.

The flattened form makes each token position one classification example:

$$
(B, T, V) \rightarrow (B \times T, V)
$$

$$
(B, T) \rightarrow (B \times T)
$$

For the experiment's batch:

```text
Logits before flattening: (2, 256, 50257)
Logits after flattening:  (512, 50257)

Targets before flattening: (2, 256)
Targets after flattening:  (512,)
```

The number of prediction rows is $2 \times 256 = 512$.

The mean loss is calculated over these token positions. The training objective is to reduce this loss, but a low training loss alone does not guarantee good performance on unseen text.

## 6. Backpropagation and Gradient Descent

Calculating the loss tells us how poorly the current model predicts the targets. To improve the model, we need to determine how each trainable parameter contributed to that loss.

A **gradient** is a derivative that describes how a quantity changes when a parameter changes. For a model parameter $\theta$, the relevant gradient is:

$$
\frac{\partial \mathcal{L}}{\partial \theta}
$$

The optimizer uses these gradients to adjust the parameter values.

### 6.1 What `loss.backward()` does

In PyTorch:

```python
loss.backward()
```

This asks autograd to traverse the computation graph in reverse and calculate gradients for the trainable tensors that contributed to the loss.

For example, if the loss depends on a weight matrix named `weight`, after backpropagation its gradient is available in:

```python
weight.grad
```

For an `nn.Module`, parameters are accessible through the model, for example:

```python
model.some_layer.weight.grad
```

The exact layer name depends on the model implementation.

`loss.backward()` **calculates gradients; it does not update the parameters by itself**.

### 6.2 Why gradients must be cleared

PyTorch accumulates gradients in parameter `.grad` attributes. A new backward pass adds to the existing gradient unless the gradients are cleared first.

That is why each training iteration starts with:

```python
optimizer.zero_grad(set_to_none=True)
```

The sequence is:

```text
Batch 1: clear gradients -> backward -> gradients for batch 1
Batch 2: clear gradients -> backward -> gradients for batch 2
Batch 3: clear gradients -> backward -> gradients for batch 3
```

Without clearing, gradients from earlier batches would be added to the gradients from the current batch. That may be intentional in gradient accumulation, but it is not the ordinary one-update-per-batch procedure shown here.

### 6.3 What `optimizer.step()` does

After gradients are calculated, call:

```python
optimizer.step()
```

The optimizer reads the gradients and updates the model parameters.

A basic gradient-descent update is:

$$
\theta_{\text{new}} = \theta_{\text{old}} - \eta \frac{\partial \mathcal{L}}{\partial \theta}
$$

where $\eta$ is the learning rate.

The learning rate controls the size of the update. A learning rate that is too large can make optimization unstable; one that is too small can make learning slow.

In this implementation, the optimizer is AdamW rather than plain gradient descent. The equation above gives the basic idea of using gradients to improve parameters; AdamW uses adaptive moment estimates and decoupled weight decay.

## 7. AdamW Optimizer

AdamW is an adaptive optimizer that builds on Adam and applies weight decay in a decoupled way.

It requires hyperparameters such as:

- **Learning rate:** controls the scale of parameter updates.
- **Weight decay:** regularizes parameter values and can help limit overfitting.

An illustrative setup is:

```python
import torch

learning_rate = 5e-4  # Example value, not a value specified in the transcript.
weight_decay = 0.1    # Example value, not a value specified in the transcript.

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay,
)
```

The source identifies AdamW as the optimizer used in the experiment and says the learning rate and weight decay are values to tune. The numerical values above are illustrative placeholders for a runnable example; they should not be mistaken for reported experiment settings.

**Why does the optimizer need `model.parameters()`?** This gives the optimizer access to the model's trainable parameters so it can update them after gradients have been calculated.

## 8. The Complete Training Loop

The training loop has two nested levels:

- The **epoch loop** repeats training over the dataset.
- The **batch loop** processes one mini-batch at a time inside each epoch.

One epoch means one pass through all batches in the training data loader.

For each batch, the core sequence is:

```python
optimizer.zero_grad()
logits = model(input_batch)
loss = calculate_loss(logits, target_batch)
loss.backward()
optimizer.step()
```

The source also includes periodic evaluation and sample generation. These operations help inspect learning progress.

### 8.1 Calculate the loss for one batch

The following helper follows the tensor shapes and cross-entropy process described above.

```python
import torch
import torch.nn.functional as F


def calc_loss_batch(input_batch, target_batch, model, device):
    """Calculate next-token cross-entropy loss for one batch."""
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # Model output: (batch_size, context_length, vocabulary_size)
    logits = model(input_batch)

    # Merge batch and sequence dimensions.
    # (B, T, V) -> (B*T, V)
    logits_flat = logits.flatten(0, 1)

    # (B, T) -> (B*T,)
    targets_flat = target_batch.flatten()

    # Pass raw logits; CrossEntropyLoss applies log-softmax internally.
    loss = F.cross_entropy(logits_flat, targets_flat)
    return loss
```

Line-by-line meaning:

1. Move the input and targets to the selected device so they are on the same device as the model.
2. Run the model to obtain logits for every token position.
3. Flatten the batch and sequence dimensions so every position becomes one prediction row.
4. Flatten the target IDs to match those rows.
5. Calculate the mean cross-entropy loss.

### 8.2 Calculate loss over a data loader

A data loader yields multiple batches. The helper below calculates a loss for each selected batch and returns the mean batch loss.

```python
def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Calculate mean loss over a data loader."""
    total_loss = 0.0
    batches_seen = 0

    for batch_index, (input_batch, target_batch) in enumerate(data_loader):
        if num_batches is not None and batch_index >= num_batches:
            break

        loss = calc_loss_batch(input_batch, target_batch, model, device)
        total_loss += loss.item()
        batches_seen += 1

    if batches_seen == 0:
        return float("nan")

    return total_loss / batches_seen
```

The source describes calculating loss over the training and validation loaders. The optional `num_batches` argument allows evaluation to be limited when a full pass is too expensive. Leave it as `None` to use every batch.

This implementation averages batch means. When all batches contain the same number of target tokens—as in a loader configured to drop incomplete final batches—this gives the same weighting to each token. If batch sizes differ, a token-weighted average is more exact.

### 8.3 Evaluate the model

Evaluation calculates training and validation losses without updating parameters.

```python
def evaluate_model(model, train_loader, val_loader, device):
    """Measure training and validation loss without updating weights."""
    was_training = model.training
    model.eval()

    with torch.inference_mode():
        train_loss = calc_loss_loader(train_loader, model, device)
        val_loss = calc_loss_loader(val_loader, model, device)

    if was_training:
        model.train()

    return train_loss, val_loss
```

Two separate actions matter here:

- `model.eval()` switches modules such as dropout into evaluation behavior.
- `torch.inference_mode()` disables gradient tracking for this evaluation computation.

They solve different problems; `model.eval()` alone does not disable autograd.

The function restores training mode if the model was in training mode before evaluation. This allows the training loop to continue with dropout enabled.

### 8.4 Generate a sample after each epoch

The source generates approximately 50 new tokens from a fixed starting prompt after each epoch. The prompt is:

```text
every effort moves you
```

The purpose is to inspect how the model's output changes as training progresses. Sample generation is not part of the loss calculation and does not update parameters.

A simple greedy generation helper is shown below. It selects the token with the largest logit at each step. This keeps the example focused on the training loop; more advanced decoding methods are a separate topic.

```python
@torch.inference_mode()
def generate_text_simple(model, token_ids, max_new_tokens, context_size):
    """Generate tokens by repeatedly choosing the highest-scoring next token."""
    model.eval()

    for _ in range(max_new_tokens):
        # Keep only the most recent tokens that fit in the context window.
        token_ids_cond = token_ids[:, -context_size:]

        # Logits: (B, T, V). We need the final position only.
        logits = model(token_ids_cond)
        next_token_logits = logits[:, -1, :]

        # Greedy choice: select the vocabulary index with the largest logit.
        next_token = torch.argmax(
            next_token_logits,
            dim=-1,
            keepdim=True,
        )

        # Append the predicted token to the sequence.
        token_ids = torch.cat((token_ids, next_token), dim=1)

    return token_ids
```

A convenience function can encode the starting text, generate tokens, and decode them. The tokenizer is expected to provide `encode()` and `decode()` methods.

```python
def generate_and_print_sample(
    model,
    tokenizer,
    device,
    start_context,
    max_new_tokens=50,
    context_size=256,
):
    """Generate and print a text sample from a starting prompt."""
    was_training = model.training
    model.eval()

    encoded = tokenizer.encode(start_context)
    token_ids = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0)

    generated_ids = generate_text_simple(
        model,
        token_ids,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
    )

    generated_text = tokenizer.decode(generated_ids.squeeze(0).tolist())
    print(generated_text)

    if was_training:
        model.train()
```

This sample helper is an illustrative implementation of the source's described generation check. It assumes the same GPT model, tokenizer, and context configuration used by the rest of the project.

### 8.5 Train the model

The following loop assembles the main operations. It assumes that:

- `model` is an already-created GPT model.
- `train_loader` and `val_loader` yield `(input_batch, target_batch)` pairs.
- `optimizer` is an AdamW optimizer attached to `model.parameters()`.
- `tokenizer` is the tokenizer used for the dataset.

```python
def train_model_simple(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs,
    eval_freq,
    tokenizer,
    start_context,
    context_size,
):
    """Train a GPT model and record evaluation metrics."""
    train_losses = []
    val_losses = []
    tokens_seen = []

    global_step = 0
    tokens_seen_total = 0

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)

            # 1. Clear gradients left by the previous batch.
            optimizer.zero_grad(set_to_none=True)

            # 2. Forward pass and loss calculation.
            logits = model(input_batch)
            logits_flat = logits.flatten(0, 1)
            targets_flat = target_batch.flatten()
            loss = F.cross_entropy(logits_flat, targets_flat)

            # 3. Backward pass: calculate gradients.
            loss.backward()

            # 4. Optimizer update: change model parameters.
            optimizer.step()

            # Count input tokens processed so far.
            tokens_seen_total += input_batch.numel()
            global_step += 1

            # Evaluate after every eval_freq training batches.
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model,
                    train_loader,
                    val_loader,
                    device,
                )

                train_losses.append(train_loss)
                val_losses.append(val_loss)
                tokens_seen.append(tokens_seen_total)

                print(
                    f"Epoch {epoch + 1} | Step {global_step:06d} | "
                    f"Train loss {train_loss:.3f} | "
                    f"Val loss {val_loss:.3f}"
                )

        # Inspect generated text after the complete epoch.
        print(f"\nSample after epoch {epoch + 1}:")
        generate_and_print_sample(
            model=model,
            tokenizer=tokenizer,
            device=device,
            start_context=start_context,
            max_new_tokens=50,
            context_size=context_size,
        )
        print("-" * 60)

    return train_losses, val_losses, tokens_seen
```

The most important sequence in the code is:

```python
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
```

The forward pass and loss calculation happen between clearing the gradients and calling `backward()`.

**Why evaluate every five batches?** The source uses an evaluation frequency of five. This means the model's training and validation losses are printed after every five training batches, rather than after every single update. This makes progress easier to inspect without running evaluation after every update.

**Why generate only after an epoch?** Generating text can be more expensive than calculating one batch's loss. Running it after a full pass through the training data gives a periodic qualitative view of the model.

## 9. Training Configuration

The source describes the following GPT-2-style configuration for the experiment:

| Setting | Value | Meaning |
|---|---:|---|
| Vocabulary size | 50,257 | Number of possible token IDs |
| Context length | 256 | Maximum tokens in each training window for this run |
| Embedding dimension | 768 | Width of each token representation |
| Attention heads | 12 | Number of attention heads |
| Transformer blocks | 12 | Number of stacked Transformer blocks |
| Dropout | 0.1 | Dropout rate used during training |
| QKV bias | `False` | Query, key, and value projections omit bias terms |
| Batch size | 2 | Number of token windows per batch |
| Number of epochs | 10 | Number of passes through the training loader |
| Evaluation frequency | 5 | Evaluate after every five training batches |
| Sample generation | 50 tokens | New tokens generated for qualitative inspection |
| Optimizer | AdamW | Optimizer used to update the parameters |

The native context length of GPT-2 Small is 1,024 tokens. The experiment uses 256 to reduce memory and computation requirements. Reducing the context length for this run does not change the general structure of the training loop.

The source does not provide reliable numeric values for the learning rate and weight decay in the spoken transcript. Treat those as configurable hyperparameters rather than copying an assumed value.

## 10. Understanding the Model Parameter Count

The source describes a model with approximately 160–162 million trainable parameters in its implementation, and contrasts this with GPT-2 Small's commonly cited 124-million parameter size.

The key explanation is **weight tying**.

### Main parameter groups

For an embedding dimension $d = 768$ and vocabulary size $V = 50,257$:

**Token embedding matrix**

$$
V \times d = 50,257 \times 768
$$

This is approximately 38.6 million parameters.

**Position embedding matrix**

$$
\text{context length} \times d
$$

At a context length of 256, this matrix contains:

$$
256 \times 768 = 196,608
$$

parameters.

**Attention projections**

Query, key, and value projections are learned, along with an attention output projection. Ignoring small bias and normalization terms, the four square projection matrices account for approximately:

$$
4 \times 768 \times 768 \approx 2.36\text{ million}
$$

parameters per Transformer block.

**Feed-forward network**

The feed-forward network expands the embedding width from 768 to 3,072 and projects it back to 768:

$$
768 \times 3072 + 3072 \times 768
$$

This is approximately 4.72 million weight parameters per block, before biases.

Together, attention and feed-forward weights contribute roughly 7.08 million parameters per block. Across 12 blocks, that is roughly 85 million parameters, before the smaller normalization and bias terms.

### Why the count can be about 124M or about 160M

The token embedding matrix maps token IDs to vectors. The output projection maps the model's final vectors back to vocabulary scores. These two matrices can share the same weights; this is called **weight tying**.

- With separate input-embedding and output-projection matrices, the output projection adds approximately another 38.6 million parameters.
- With tied weights, that extra matrix is not stored as an independent trainable parameter.

That difference is large enough to explain why an untied implementation can be around 160 million parameters while the tied GPT-2 Small configuration is around 124 million.

Exact counts depend on implementation details such as weight tying, biases, normalization parameters, and context length. Do not treat the approximate arithmetic above as a precise parameter-count report.

## 11. Reading the Training Results

The source trains for 10 epochs and reports that the model completes the run in approximately 6.6 minutes on the machine used in the demonstration. That runtime is hardware- and implementation-dependent; it is not a performance guarantee for another computer.

### 11.1 Training loss versus validation loss

The reported behavior is approximately:

- Training loss starts around 9.78 and decreases substantially, to roughly 3.91 in the run described.
- Validation loss starts around 9.93, decreases at first, and then stagnates around 6.37.

The transcript's spoken-number transcription is imperfect in places, so these values should be read as approximate reported results rather than exact reproducible benchmarks.

The important pattern is the gap:

```text
Training loss:     continues to decrease
Validation loss:   decreases early, then levels off
                  ---------------------------->
                         training progresses
```

At first, both losses improve. Later, the training loss continues to fall while the validation loss stops improving. This divergence is a common sign of overfitting.

### 11.2 What generated text tells us

The source inspects a 50-token continuation after each epoch. Its qualitative observations are:

- Early epochs: the output is mostly repeated punctuation or very weak fragments.
- Middle epochs: the output begins to contain words and phrases resembling the training text.
- Later epochs: some generated sentences become more grammatical and coherent.
- Later output also contains passages that can be found in the training text.

This is useful evidence that the model's behavior is changing during training. However, grammatical-looking output does not prove that the model has learned robust language understanding or generalizes to unseen material.

### 11.3 Why the model overfits

The training corpus is extremely small for a language model—only about 5,000 tokens in the described experiment. The model has vastly more capacity than is justified by such a small amount of text.

As training continues, the model can reduce training loss by memorizing sequences and phrases from the training portion instead of learning patterns that transfer well to unseen text.

The source identifies two clues:

1. Training loss keeps decreasing while validation loss stagnates.
2. Generated text begins reproducing phrases present in the training data.

Together, these are consistent with overfitting.

A larger and more varied training corpus can provide more examples of language patterns. Hyperparameters such as learning rate, weight decay, and number of epochs can also affect the degree of overfitting. Adjusting them does not replace the need for sufficient, representative data.

**Important distinction:** Overfitting is a training/generalization issue. Decoding controls—such as temperature—change how next-token probabilities are used during generation. A decoding strategy can change the output, but it does not undo memorization already present in the model's learned parameters.

## 12. Important PyTorch Modes

PyTorch has separate mechanisms for changing module behavior and for enabling/disabling gradient recording.

| Operation | Main effect | Typical use |
|---|---|---|
| `model.train()` | Enables training behavior such as dropout | Before training batches |
| `model.eval()` | Switches modules such as dropout to evaluation behavior | Before validation or generation |
| `torch.no_grad()` | Disables gradient recording in a code block | Evaluation or inference |
| `torch.inference_mode()` | Disables autograd recording with additional inference optimizations | Evaluation or generation |
| `optimizer.zero_grad()` | Clears stored gradients | Before each new training backward pass |
| `loss.backward()` | Calculates gradients | During training |
| `optimizer.step()` | Updates parameters using gradients | During training |

Do not confuse `model.eval()` with `torch.no_grad()` or `torch.inference_mode()`. One changes module behavior; the others control gradient recording.

## 13. Common Mistakes

### 1. Applying softmax before cross-entropy

Incorrect for the usual PyTorch cross-entropy path:

```python
probabilities = torch.softmax(logits, dim=-1)
loss = F.cross_entropy(probabilities, targets)
```

Correct:

```python
loss = F.cross_entropy(logits_flat, targets_flat)
```

`F.cross_entropy` expects raw logits and performs the log-softmax operation internally.

### 2. Forgetting to flatten compatible dimensions

The output and target tensors must represent the same number of token positions. For `(B, T, V)` logits and `(B, T)` targets, flatten them to `(B*T, V)` and `(B*T,)`.

### 3. Forgetting to clear gradients

If you do not call `optimizer.zero_grad()` before the next backward pass, gradients accumulate from previous iterations.

### 4. Assuming `loss.backward()` updates weights

It only computes gradients. `optimizer.step()` performs the parameter update.

### 5. Updating the model during validation

Validation should measure the model, not train it. Do not call `loss.backward()` or `optimizer.step()` in the validation pass.

### 6. Using `model.eval()` without disabling gradient tracking

`model.eval()` changes dropout and other train/evaluation-specific behavior, but does not by itself stop autograd from recording operations. Use `torch.inference_mode()` or `torch.no_grad()` for evaluation.

### 7. Forgetting to restore training mode

After evaluation or sample generation, ensure the model returns to training mode before processing the next training batch. Otherwise, dropout may remain disabled.

### 8. Judging performance only by training loss

A falling training loss can coexist with poor generalization. Always compare training and validation loss.

### 9. Treating fluent sample output as proof of generalization

A model can produce grammatical-looking text by copying or recombining training phrases. Inspect validation loss and test on genuinely unseen text.

### 10. Confusing model size with the number of parameters in every implementation

Weight tying and implementation details affect the parameter count. A roughly 160M untied model is not the same parameterization as GPT-2 Small with tied token embeddings and output weights.

## 14. Complete Workflow at a Glance

```text
1. Load text
      |
      v
2. Tokenize text into token IDs
      |
      v
3. Split tokens into training and validation sections
      |
      v
4. Build shifted input-target windows
      |
      v
5. Group windows into batches
      |
      v
6. Initialize GPT model and AdamW optimizer
      |
      v
7. For each epoch:
      |
      +--> For each training batch:
      |       |
      |       +--> Clear old gradients
      |       +--> Forward pass -> logits
      |       +--> Cross-entropy loss
      |       +--> Backward pass -> gradients
      |       +--> Optimizer step -> updated weights
      |       +--> Update global step and token count
      |
      +--> At the configured interval:
      |       +--> Evaluate training loss
      |       +--> Evaluate validation loss
      |
      +--> At the end of the epoch:
              +--> Generate a sample for inspection
              +--> Continue to the next epoch
```

The optimizer update is the step that changes the model. Evaluation and sample generation are monitoring operations.

## 15. Key Takeaways

- Pre-training repeatedly teaches an autoregressive model to predict the next token.
- The input and target sequences come from the same text, with the target shifted by one token.
- A batch with shape `(B, T)` produces logits with shape `(B, T, V)`.
- Cross-entropy compares raw logits with integer target token IDs.
- `loss.backward()` calculates gradients; it does not update model weights.
- `optimizer.step()` uses the gradients to update model weights.
- Gradients must normally be cleared before each new batch with `optimizer.zero_grad()`.
- An epoch is one pass through all batches in the training loader.
- Validation measures performance without updating parameters.
- Training loss decreasing while validation loss stagnates is a warning sign of overfitting.
- Generated text is useful for qualitative inspection, but it cannot replace validation metrics.
- The small book corpus is a demonstration dataset, not enough data to train a capable general-purpose LLM.

## 16. Glossary

| Term | Meaning |
|---|---|
| Pre-training | Learning model parameters from a text corpus using a prediction objective |
| Autoregressive model | A model that predicts the next token using previous context |
| Token ID | Integer that identifies a token in the tokenizer vocabulary |
| Context length | Maximum number of input tokens in one model sequence |
| Stride | Number of token positions moved when creating the next window |
| Batch | Group of training examples processed together |
| Logit | Unnormalized score for a possible next token |
| Cross-entropy loss | Loss that penalizes low probability assigned to the correct target |
| Gradient | Derivative of the loss with respect to a model parameter |
| Backpropagation | Reverse-mode calculation of gradients through the computation graph |
| Optimizer | Algorithm that updates model parameters using gradients |
| AdamW | Adaptive optimizer with decoupled weight decay |
| Epoch | One complete pass through the training data loader |
| Global step | Count of training-batch updates performed so far |
| Tokens seen | Count of input token positions processed during training |
| Validation loss | Loss measured on held-out data without parameter updates |
| Overfitting | When a model fits training data better than it generalizes to unseen data |
| Weight tying | Sharing the token embedding matrix with the output projection weights |

## References

- Source: “Coding the entire LLM Pre-training Loop” — https://2outube.com/watch?v=Zxf-34voZss
- Dataset discussed: *The Verdict* by Edith Wharton.
