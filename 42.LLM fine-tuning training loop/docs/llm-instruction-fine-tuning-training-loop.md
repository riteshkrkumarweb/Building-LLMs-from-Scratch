# LLM Instruction Fine-Tuning: The Training Loop from Scratch

This guide explains how to fine-tune a pre-trained GPT-2 model on instruction–input–response examples. It focuses on the training loop, cross-entropy loss, validation, AdamW, loss monitoring, and inspecting generated responses.

The implementation follows the workflow in the source material, while making the tensor handling and evaluation code explicit and robust.

## Table of Contents

- [1. Where This Step Fits in Instruction Fine-Tuning](#1-where-this-step-fits-in-instruction-fine-tuning)
  - [1.1 The three stages](#11-the-three-stages)
  - [1.2 Why fine-tune a pre-trained model?](#12-why-fine-tune-a-pre-trained-model)
- [2. What the Training Loop Must Learn](#2-what-the-training-loop-must-learn)
  - [2.1 Input and target token IDs](#21-input-and-target-token-ids)
  - [2.2 Next-token prediction](#22-next-token-prediction)
  - [2.3 Cross-entropy loss](#23-cross-entropy-loss)
- [3. Calculate Loss for One Batch](#3-calculate-loss-for-one-batch)
  - [3.1 Model output and tensor shapes](#31-model-output-and-tensor-shapes)
  - [3.2 The `-100` ignore index](#32-the--100-ignore-index)
- [4. Calculate Loss Across a DataLoader](#4-calculate-loss-across-a-dataloader)
  - [4.1 Why token-weighted averaging matters](#41-why-token-weighted-averaging-matters)
  - [4.2 Evaluation mode and gradient tracking](#42-evaluation-mode-and-gradient-tracking)
- [5. The Training Loop](#5-the-training-loop)
  - [5.1 AdamW optimizer](#51-adamw-optimizer)
  - [5.2 One training step](#52-one-training-step)
  - [5.3 Evaluating at intervals](#53-evaluating-at-intervals)
  - [5.4 Full training function](#54-full-training-function)
- [6. Inspect Generated Responses During Training](#6-inspect-generated-responses-during-training)
- [7. Understanding the Training Results](#7-understanding-the-training-results)
  - [7.1 Initial and final losses](#71-initial-and-final-losses)
  - [7.2 Reading training and validation curves](#72-reading-training-and-validation-curves)
  - [7.3 Why lower loss is not the whole story](#73-why-lower-loss-is-not-the-whole-story)
- [8. Important Hyperparameters and Practical Considerations](#8-important-hyperparameters-and-practical-considerations)
- [9. Common Mistakes](#9-common-mistakes)
- [10. End-to-End Workflow Summary](#10-end-to-end-workflow-summary)
- [11. Key Terms](#11-key-terms)
- [12. References](#12-references)

---

## 1. Where This Step Fits in Instruction Fine-Tuning

Instruction fine-tuning teaches a language model to respond to a task described in natural language. The model already has language patterns learned during pre-training. Fine-tuning adjusts its parameters using examples that show an instruction, optional context, and a desired response.

### 1.1 The three stages

The project is organized into three broad stages:

| Stage | Work performed | Result |
|---|---|---|
| 1. Prepare the dataset | Download instruction records, format them as prompts, tokenize, pad, create shifted targets, and build DataLoaders | Batches of input and target token IDs |
| 2. Fine-tune the model | Load GPT-2 pretrained weights, calculate loss, backpropagate gradients, and update parameters | A model adapted to the instruction dataset |
| 3. Evaluate the model | Generate responses for held-out examples and evaluate their quality | Evidence about how well the model follows instructions |

This guide focuses on Stage 2. It assumes that the model architecture, pretrained GPT-2 weights, tokenizer, and DataLoaders have already been prepared.

### 1.2 Why fine-tune a pre-trained model?

Training a large language model from random initialization requires a very large dataset and substantial compute. A pretrained model already contains useful language representations and next-token prediction capability.

Fine-tuning starts from those learned weights and adapts them to a more specific task.

**Real example**

Instruction:

> Convert the active sentence to passive voice.

Input sentence:

> The chef cooks the meal every day.

Desired response:

> The meal is cooked by the chef every day.

A base language model may continue the text without reliably following the transformation request. Instruction fine-tuning uses many instruction/response examples to encourage the model to produce the requested kind of response.

## 2. What the Training Loop Must Learn

The training loop repeatedly compares the model's predictions with the correct next tokens. It then uses the loss to calculate gradients and update the model's trainable parameters.

### 2.1 Input and target token IDs

The previous data-preparation stage converts each full Alpaca-style example into GPT-2 token IDs. The target sequence is created by shifting the input sequence one position to the left in the usual next-token training arrangement: each input position is trained to predict the token that follows it.

For example, if the padded input is:

```text
Input:  [A, B, C, D, E]
Target: [B, C, D, E, EOS]
```

The model sees the prefix available at each position and learns to predict the next token. During training, the model is not asked to generate the whole answer in one operation. Instead, all next-token prediction positions are scored in parallel using the causal language-model output.

The Alpaca prompt contains the instruction and optional input before the desired response. With ordinary next-token loss over the full sequence, the model is trained on the prompt tokens as well as the response tokens, except positions deliberately ignored by the target mask.

### 2.2 Next-token prediction

For a sequence of tokens $x_1, x_2, \ldots, x_T$, a causal language model learns conditional probabilities such as:

$$
P(x_{t+1} \mid x_1, x_2, \ldots, x_t)
$$

The model predicts the next token at every position. During instruction fine-tuning, the desired answer is part of the same sequence, so the model learns to continue from the instruction and context into the response.

### 2.3 Cross-entropy loss

The model returns a vector of raw scores called **logits** for every position and vocabulary token. Cross-entropy measures how much probability the model assigns to the correct target token.

For one target token with correct class $y$, cross-entropy is:

$$
L = -\log(p_y)
$$

where $p_y$ is the model's softmax probability for the correct token.

- A high probability for the correct token gives a lower loss.
- A low probability for the correct token gives a higher loss.
- Training tries to reduce the average loss over valid target positions.

In PyTorch, `torch.nn.functional.cross_entropy` expects raw logits. Do not apply softmax before passing them to this function.

## 3. Calculate Loss for One Batch

A batch from the DataLoader contains two tensors:

- `input_batch`: token IDs passed into the model.
- `target_batch`: the token IDs the model should predict at each position.

### 3.1 Model output and tensor shapes

Suppose:

- batch size is $B = 8$;
- padded sequence length for this batch is $T = 61$;
- GPT-2 vocabulary size is $V = 50,257$.

The shapes are:

| Tensor | Shape | Meaning |
|---|---:|---|
| `input_batch` | `(8, 61)` | Eight sequences, each with 61 token positions |
| `target_batch` | `(8, 61)` | One target token for each input position |
| `logits` | `(8, 61, 50257)` | Vocabulary scores for every position |

Cross-entropy expects a two-dimensional logits tensor with shape `(number_of_positions, vocabulary_size)` and a one-dimensional target tensor. Flatten the batch and sequence dimensions:

- logits: `(B, T, V)` → `(B × T, V)`
- targets: `(B, T)` → `(B × T)`

```python
import torch
import torch.nn.functional as F


def calc_loss_batch(input_batch, target_batch, model, device):
    """Calculate next-token cross-entropy loss for one batch."""
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # GPT returns one vocabulary-logit vector per sequence position.
    logits = model(input_batch)

    # Combine batch and sequence dimensions for cross-entropy.
    logits = logits.reshape(-1, logits.size(-1))
    targets = target_batch.reshape(-1)

    loss = F.cross_entropy(
        logits,
        targets,
        ignore_index=-100,
    )
    return loss
```

**Why this function matters:** it converts a complete batch of next-token predictions into one scalar loss value. That scalar is what PyTorch differentiates during backpropagation.

### 3.2 The `-100` ignore index

The previous batching stage used GPT-2's end-of-text token ID `50256` as the padding value. Padding is needed because sequences in one batch must have equal lengths. However, artificial padding positions should not contribute to the training objective.

The target tensor therefore replaces padding-only target positions with `-100`. PyTorch cross-entropy uses `ignore_index=-100` by default, so these positions are skipped when the loss is calculated.

Important distinction:

- The **input tensor** still uses the actual token ID `50256` for padding.
- The **target tensor** uses `-100` at target positions that should be ignored.
- A genuine end-of-text target should remain `50256` when the training design intends the model to learn when a response ends.

`-100` is not a token in GPT-2's vocabulary. It is a special target label understood by the loss function. Do not send `-100` as an input token ID to GPT-2.

## 4. Calculate Loss Across a DataLoader

A DataLoader yields multiple batches. To estimate the loss for a dataset split, calculate the loss for each batch and combine the results.

### 4.1 Why token-weighted averaging matters

The transcript describes summing batch losses and dividing by the number of batches. That is a simple approximation when batches contain comparable numbers of valid target tokens. However, dynamic padding and ignored targets can cause batches to have different counts of valid tokens.

A more precise dataset-level mean is:

$$
L_{\text{mean}} = \frac{\text{sum of loss over all valid target tokens}}{\text{number of valid target tokens}}
$$

The implementation below uses `reduction="sum"` and divides by the total number of non-ignored target tokens. This prevents a short batch and a long batch from automatically receiving equal weight when they contain different numbers of valid targets.

```python
import torch.nn.functional as F


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Return token-weighted mean loss for a DataLoader."""
    total_loss = 0.0
    total_valid_tokens = 0

    for batch_idx, (input_batch, target_batch) in enumerate(data_loader):
        if num_batches is not None and batch_idx >= num_batches:
            break

        input_batch = input_batch.to(device)
        target_batch = target_batch.to(device)

        logits = model(input_batch)
        logits = logits.reshape(-1, logits.size(-1))
        targets = target_batch.reshape(-1)

        # Sum the loss over valid target positions only.
        batch_loss_sum = F.cross_entropy(
            logits,
            targets,
            ignore_index=-100,
            reduction="sum",
        )

        total_loss += batch_loss_sum.item()
        total_valid_tokens += (targets != -100).sum().item()

    if total_valid_tokens == 0:
        raise ValueError("No valid target tokens were found in the DataLoader.")

    return total_loss / total_valid_tokens
```

`num_batches` lets you evaluate only the first few batches during training. For example, `num_batches=5` means that the metric is estimated from at most five batches, not the entire split.

### 4.2 Evaluation mode and gradient tracking

During validation, weights must not be updated. Use both:

- `model.eval()` to switch modules such as dropout into evaluation behavior.
- `torch.no_grad()` to avoid building a computation graph and storing gradients.

A reusable evaluation function can calculate a small estimate of training and validation loss without changing the model's previous train/eval state:

```python

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """Evaluate a limited number of train and validation batches."""
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            train_loss = calc_loss_loader(
                train_loader, model, device, num_batches=eval_iter
            )
            val_loss = calc_loss_loader(
                val_loader, model, device, num_batches=eval_iter
            )
    finally:
        # Restore whichever mode the model was using before evaluation.
        model.train(was_training)

    return train_loss, val_loss
```

Restoring the original mode matters: the training loop must continue with `model.train()` behavior after validation.

## 5. The Training Loop

The training loop repeats the same sequence for every batch:

1. Fetch a batch of input and target token IDs.
2. Clear old gradients.
3. Run the model forward.
4. Calculate cross-entropy loss.
5. Backpropagate the loss to compute gradients.
6. Update parameters with the optimizer.
7. Periodically measure training and validation loss.

### 5.1 AdamW optimizer

The transcript uses AdamW, an adaptive optimizer with decoupled weight decay.

Adam maintains moving averages of gradients and squared gradients to adapt parameter updates. AdamW applies weight decay separately from the gradient-based update. It does not guarantee that the optimizer will avoid every local minimum, and it does not replace careful learning-rate selection.

The source transcript reports the following settings:

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.005,
    weight_decay=0.1,
)
```

**Important hyperparameter check:** the spoken transcript transcribes the learning rate as `0.005`. This is an aggressive value for full fine-tuning a 355-million-parameter GPT-2 model. Check the original notebook/code before copying it; a value such as `5e-5` is 100 times smaller. Do not assume that the transcribed value is suitable for a different setup.

### 5.2 One training step

```python
# One optimization step for a single batch.
model.train()
optimizer.zero_grad(set_to_none=True)

loss = calc_loss_batch(input_batch, target_batch, model, device)
loss.backward()

# Optional but often useful for stabilizing Transformer fine-tuning.
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

optimizer.step()
```

What each line does:

| Operation | Meaning | Why it is needed |
|---|---|---|
| `model.train()` | Enables training behavior such as dropout | Ensures the model is in training mode |
| `zero_grad(...)` | Clears gradients from the previous batch | Prevents unwanted gradient accumulation |
| Forward pass | Computes logits and loss | Measures current prediction error |
| `loss.backward()` | Computes gradients with the chain rule | Determines how each parameter contributed to the loss |
| `clip_grad_norm_` | Caps the global gradient norm | Helps guard against unusually large gradients |
| `optimizer.step()` | Updates trainable parameters | Makes the model better at the training objective |

Gradient clipping is an optional addition to the source workflow. If you use it, record that choice so experiments can be compared fairly.

### 5.3 Evaluating at intervals

Two settings control evaluation:

- `eval_freq`: how many training steps occur between evaluation checkpoints.
- `eval_iter`: how many batches from each DataLoader are used to estimate the loss at a checkpoint.

For example, `eval_freq=5` and `eval_iter=5` means:

- after every five training batches, pause the update loop;
- estimate training loss using up to five training batches;
- estimate validation loss using up to five validation batches;
- print and store those values;
- return to training.

These settings do different jobs. `eval_freq` controls *when* evaluation happens; `eval_iter` controls *how much data* is used for each estimate.

### 5.4 Full training function

This implementation provides an explicit version of the training workflow. It assumes that `calc_loss_batch`, `evaluate_model`, and the DataLoaders have already been defined.

```python

def train_model_simple(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs,
    eval_freq,
    eval_iter,
):
    """Fine-tune a causal language model and track loss estimates."""
    train_losses = []
    val_losses = []
    tokens_seen = []

    global_step = 0
    total_tokens_seen = 0

    # Record a baseline before any instruction fine-tuning updates.
    initial_train_loss, initial_val_loss = evaluate_model(
        model, train_loader, val_loader, device, eval_iter
    )
    train_losses.append(initial_train_loss)
    val_losses.append(initial_val_loss)
    tokens_seen.append(total_tokens_seen)

    print(
        f"Before training | train loss: {initial_train_loss:.4f} "
        f"| validation loss: {initial_val_loss:.4f}"
    )

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad(set_to_none=True)

            loss = calc_loss_batch(
                input_batch, target_batch, model, device
            )
            loss.backward()

            # Optional gradient clipping. Remove this line only when
            # intentionally testing a run without gradient clipping.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()

            # Count target positions that contribute to the objective.
            total_tokens_seen += (target_batch != -100).sum().item()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model,
                    train_loader,
                    val_loader,
                    device,
                    eval_iter,
                )

                train_losses.append(train_loss)
                val_losses.append(val_loss)
                tokens_seen.append(total_tokens_seen)

                print(
                    f"Epoch {epoch + 1} | step {global_step:>4} | "
                    f"train loss: {train_loss:.4f} | "
                    f"validation loss: {val_loss:.4f}"
                )

        # Ensure there is an evaluation point at the end of every epoch.
        if global_step % eval_freq != 0:
            train_loss, val_loss = evaluate_model(
                model,
                train_loader,
                val_loader,
                device,
                eval_iter,
            )
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            tokens_seen.append(total_tokens_seen)

            print(
                f"Epoch {epoch + 1} complete | step {global_step} | "
                f"train loss: {train_loss:.4f} | "
                f"validation loss: {val_loss:.4f}"
            )

    return train_losses, val_losses, tokens_seen
```

**Note:** the periodic losses above are estimates based on the first `eval_iter` batches. For final reporting, evaluate over the complete training and validation DataLoaders. Keep the test set separate until model selection and tuning are complete.

## 6. Inspect Generated Responses During Training

Loss tells us how well the model predicts target tokens, but it is also useful to inspect what the model actually generates for a fixed instruction.

The source workflow uses the first validation example as a fixed `start_context`. This makes it easier to compare outputs at different points in training because the prompt remains unchanged.

The following helper assumes that the earlier GPT-2 `generate` function and a GPT-2 tokenizer are already available. It decodes only tokens generated after the prompt, rather than printing the prompt again.

```python

def generate_response_suffix(
    model,
    start_context,
    tokenizer,
    device,
    context_size,
    max_new_tokens=50,
):
    """Generate and decode only the newly produced tokens."""
    was_training = model.training
    model.eval()

    try:
        input_ids = tokenizer.encode(start_context)
        input_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            generated_ids = generate(
                model,
                input_tensor,
                max_new_tokens=max_new_tokens,
                context_size=context_size,
            )

        new_token_ids = generated_ids[0, input_tensor.shape[1]:].tolist()
        return tokenizer.decode(new_token_ids)
    finally:
        model.train(was_training)
```

Example setup:

```python
import tiktoken

# Use the first validation record as a fixed prompt for progress checks.
encoding = tiktoken.get_encoding("gpt2")
start_context = format_input(validation_data[0])

sample_response = generate_response_suffix(
    model=model,
    start_context=start_context,
    tokenizer=encoding,
    device=device,
    context_size=1024,
    max_new_tokens=50,
)

print(sample_response)
```

`format_input` is the prompt-formatting helper from the previous dataset stage. It should return the Alpaca instruction and optional input, but not append the expected answer. The model then has to generate the response itself.

**Why use a fixed prompt?** It provides a qualitative progress check. It is not a substitute for evaluating many held-out examples: a model can improve on one displayed prompt while remaining weak on other tasks.

## 7. Understanding the Training Results

### 7.1 Initial and final losses

The transcript reports these initial loss values before fine-tuning:

| Metric | Reported initial value |
|---|---:|
| Training loss | 3.82 |
| Validation loss | 3.76 |

These are run-specific values, not expected constants. They depend on the exact checkpoint, data split, tokenization, prompt template, masking, and loss aggregation method.

The transcript reports that both training and validation loss decrease during one epoch. It also reports a qualitative generation example:

- Before fine-tuning, the model mostly repeated the input and failed to transform the active sentence into passive voice.
- After one epoch, it generated: “The meal is prepared every day by the chef.”
- The reference answer used “cooked” rather than “prepared”; the generated sentence is close in meaning but not an exact match.
- The source reports that a better-resourced two-epoch run produced “The meal is cooked by the chef every day.”

These are results reported in the transcript. They were not reproduced as part of this note.

### 7.2 Reading training and validation curves

A loss plot shows how the training objective changes during optimization.

- **Both losses decrease:** the model is learning the dataset's token patterns. This is encouraging, but not proof that generated answers are correct.
- **Training loss decreases while validation loss increases:** possible overfitting. The model may be fitting the training examples without improving on unseen examples.
- **Both losses remain high or flat:** learning may be ineffective. Check the learning rate, data pipeline, masking, model mode, optimizer, and whether gradients reach the intended parameters.
- **Loss changes sharply or becomes non-finite:** investigate an unstable learning rate, invalid targets, overflow, or other numerical issues.

A validation curve that is slightly higher than the training curve is common. What matters is the trend and the gap, not whether the two curves are exactly equal.

### 7.3 Why lower loss is not the whole story

A language model can achieve lower token-level loss and still produce an inaccurate, irrelevant, or incomplete answer. For example, a response can be fluent but name the wrong person or fail to perform the requested transformation.

Use several forms of evaluation:

1. Inspect a range of generated examples for relevance, factual correctness, completeness, and instruction following.
2. Evaluate held-out test examples using a clearly specified metric or benchmark.
3. Compare model versions with the same prompts, decoding settings, and test set.

Do not repeatedly tune hyperparameters based on the test set. Use validation data for model selection and reserve the test set for final evaluation.

## 8. Important Hyperparameters and Practical Considerations

| Setting | Value described in source | What it controls |
|---|---:|---|
| GPT-2 model | Medium, about 355M parameters | Model capacity and compute requirements |
| Vocabulary size | 50,257 | Number of possible token IDs |
| Context length | 1,024 tokens | Maximum sequence context used by the configuration |
| Batch size | 8 | Number of examples in one batch |
| Epochs | 1 | Number of complete passes over the training DataLoader |
| Evaluation frequency | 5 steps | How often to measure progress |
| Evaluation iterations | 5 batches | How many batches are used in each periodic estimate |
| Learning rate | Transcript text says `0.005` | Size of optimizer updates; verify against the original code |
| Weight decay | `0.1` | Decoupled regularization applied by AdamW |
| Device in demonstration | CPU | Hardware used in the reported demonstration |

### Compute requirements

The source demonstration describes a 2020 MacBook Air with 8 GB RAM and no GPU. The transcript reports roughly two hours for one epoch and says that the second epoch was too demanding on that machine.

These timings are specific to that machine, software stack, and implementation. They should not be treated as a general runtime estimate. GPT-2 Medium full fine-tuning can be memory- and compute-intensive. A GPU-backed environment or a smaller model may be more practical on limited hardware.

### DataLoader and device placement

For a simple and portable setup, let the DataLoader collate CPU tensors and move each batch to the training device inside `calc_loss_batch` or the training loop. Moving CUDA tensors from DataLoader worker processes can complicate multiprocessing; when using GPU tensors in a custom collate function, keep worker behavior simple and test it carefully.

### Optimizer parameter selection

The code shown here fine-tunes all model parameters. If some parameters are frozen, pass only trainable parameters to the optimizer:

```python
trainable_parameters = [
    parameter for parameter in model.parameters()
    if parameter.requires_grad
]

optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=5e-5,
    weight_decay=0.1,
)
```

The `5e-5` value above is an illustrative alternative, not a claim about the exact value used in the source run. Choose the learning rate through controlled experiments and record the configuration.

## 9. Common Mistakes

| Mistake | Why it is a problem | Better approach |
|---|---|---|
| Applying softmax before `cross_entropy` | PyTorch cross-entropy expects raw logits and performs the log-softmax calculation internally | Pass raw model logits |
| Forgetting to flatten logits and targets | Their shapes do not match the expected cross-entropy layout | Reshape logits to `(B*T, V)` and targets to `(B*T,)` |
| Not using `ignore_index=-100` | Artificial padding targets contribute to the objective | Use the same ignore index used by the collate function |
| Replacing every `50256` in targets with `-100` | A genuine end-of-text target may be removed as well | Mask padding positions, while retaining intended EOS supervision |
| Forgetting `optimizer.zero_grad()` | Gradients accumulate across batches | Clear gradients before each new backward pass unless accumulation is intentional |
| Skipping `loss.backward()` | No new gradients are computed | Backpropagate before calling `optimizer.step()` |
| Calling `optimizer.step()` before backward | The optimizer has no gradients from the current batch | Use backward, then optimizer step |
| Evaluating without `model.eval()` | Dropout and other mode-dependent layers may behave as during training | Switch to eval mode, then restore training mode afterward |
| Evaluating with gradients enabled | Wastes memory and computation | Use `torch.no_grad()` during evaluation |
| Treating a five-batch estimate as the full-dataset loss | The estimate may not represent the entire split | Evaluate all batches for final reporting |
| Judging the model from one generated answer | One prompt can give a misleading impression | Inspect multiple held-out examples and use a defined evaluation method |

## 10. End-to-End Workflow Summary

```text
Pre-trained GPT-2 weights
          |
          v
Instruction DataLoaders
          |
          v
Fetch input and target token batches
          |
          v
Forward pass through GPT-2
          |
          v
Raw logits (B, T, V)
          |
          v
Flatten logits and targets
          |
          v
Cross-entropy loss (ignore_index = -100)
          |
          v
Backward pass: calculate gradients
          |
          v
AdamW optimizer step
          |
          v
Repeat for all batches and epochs
          |
          v
Periodically evaluate train and validation loss
          |
          v
Inspect generated responses
```

The essential idea is that instruction fine-tuning does not introduce an entirely different optimization algorithm. It reuses the causal language-model objective and training loop from pre-training, but trains on a curated instruction dataset.

## 11. Key Terms

| Term | Meaning |
|---|---|
| Fine-tuning | Further training a pre-trained model on a narrower dataset or task |
| Instruction fine-tuning | Fine-tuning with examples that pair instructions and context with desired responses |
| Batch | A group of examples processed in one forward/backward update |
| Logits | Raw, unnormalized scores over the vocabulary |
| Cross-entropy | A loss function that penalizes low probability assigned to the correct target token |
| Backpropagation | Computing gradients of the loss with respect to model parameters |
| Optimizer | Algorithm that updates parameters using gradients |
| AdamW | Adaptive optimizer with decoupled weight decay |
| Epoch | One pass through the training DataLoader |
| Validation loss | Loss measured on held-out validation data during model development |
| Gradient clipping | Limiting gradient magnitude to reduce the risk of unstable updates |
| Ignore index | A target label such as `-100` that the loss function skips |
| Token-weighted loss | Mean loss calculated by dividing total valid-token loss by the number of valid tokens |

## 12. References

- Source: “LLM fine-tuning training loop | Coded from scratch” — https://2outube.com/watch?v=r7unILsP0Es
- PyTorch `CrossEntropyLoss` documentation — https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
- PyTorch AdamW documentation — https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
- PyTorch `clip_grad_norm_` documentation — https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html
