# Instruction Fine-Tuning: Loading Pre-Trained LLM Weights

## Table of Contents

- [1. Where This Step Fits in the Pipeline](#1-where-this-step-fits-in-the-pipeline)
- [2. Why Reuse Pre-Trained Weights?](#2-why-reuse-pre-trained-weights)
- [3. Choosing a GPT-2 Model Size](#3-choosing-a-gpt-2-model-size)
- [4. GPT-2 Medium Configuration](#4-gpt-2-medium-configuration)
- [5. What the Checkpoint Loading Process Does](#5-what-the-checkpoint-loading-process-does)
- [6. Downloading and Loading GPT-2 Medium](#6-downloading-and-loading-gpt-2-medium)
- [7. Selecting a Compute Device](#7-selecting-a-compute-device)
- [8. Evaluating the Base Model Before Fine-Tuning](#8-evaluating-the-base-model-before-fine-tuning)
- [9. Separating the Generated Response from the Prompt](#9-separating-the-generated-response-from-the-prompt)
- [10. What the Baseline Result Tells Us](#10-what-the-baseline-result-tells-us)
- [11. Practical Memory and Performance Considerations](#11-practical-memory-and-performance-considerations)
- [12. Common Mistakes](#12-common-mistakes)
- [13. Key Takeaways](#13-key-takeaways)
- [14. Glossary](#14-glossary)
- [References](#references)

---

## 1. Where This Step Fits in the Pipeline

Instruction fine-tuning adapts a pre-trained language model so that it becomes better at responding to instructions. Before loading model weights, the data pipeline has already been prepared.

The project follows this order:

1. Download and format the instruction dataset.
2. Tokenize examples, pad them, create shifted targets, and mask padding positions.
3. Create training, validation, and test DataLoaders.
4. Load a pre-trained GPT-2 model and copy its checkpoint parameters into the model architecture.
5. Fine-tune the model on the instruction dataset.
6. Generate responses and evaluate their quality.

This note focuses on step 4. The training loop and weight updates are not implemented here; they are the next stage.

### Dataset being used

The project uses a small instruction dataset containing **1,100 instruction examples**. Records contain an instruction, an optional input, and a desired output. Examples span tasks such as grammar correction, translation, sentence rewriting, and general knowledge.

The dataset split established earlier in the project is:

| Split | Percentage | Number of examples |
|---|---:|---:|
| Training | 85% | 935 |
| Validation | 5% | 55 |
| Test | 10% | 110 |
| **Total** | **100%** | **1,100** |

The examples have already been converted into the Alpaca prompt style and prepared by the custom batching and DataLoader pipeline.

## 2. Why Reuse Pre-Trained Weights?

A GPT model contains many trainable parameters. They appear in token embeddings, positional embeddings, attention projections, feed-forward layers, and layer-normalization layers.

During pre-training, these parameters are optimized on a large text corpus. The resulting checkpoint contains useful learned representations and language patterns.

Starting instruction fine-tuning from random parameter values would require the model to learn general language patterns and the target instruction-following behavior at the same time. Reusing a pre-trained checkpoint gives the model a learned starting point.

### Meaning → Real Example → How It Works → Why It Matters

- **Meaning:** Fine-tuning starts from parameters learned during pre-training rather than initializing the entire model randomly.
- **Real example:** Instead of teaching GPT-2 basic language patterns from scratch, load its pre-trained weights and then train it on examples such as “Convert this active sentence to passive voice.”
- **How it works:** The checkpoint tensors are mapped to the corresponding layers in the GPT-2 architecture. The fine-tuning stage can then update those parameters using the instruction dataset.
- **Why it matters:** The model can reuse existing language representations, making domain- or task-specific adaptation more practical than training the complete model from scratch.

**Important:** Loading pre-trained weights does not itself fine-tune the model. The weights are only initialized from the checkpoint. Fine-tuning begins when a training loop computes a loss, performs backpropagation, and updates the selected parameters.

## 3. Choosing a GPT-2 Model Size

The transcript selects GPT-2 Medium for the instruction fine-tuning project. It also mentions smaller and larger GPT-2 variants.

| GPT-2 variant | Approximate parameter count | Practical note |
|---|---:|---|
| Small | 124 million | Lower memory requirement; useful when hardware is limited. |
| Medium | 355 million | Selected for this project. |
| Large | 774 million | Requires substantially more memory and compute. |
| XL | 1.5 billion | Requires substantially more memory and compute. |

The transcript says the Medium checkpoint occupies approximately **1.42 GB**. Treat this as an approximate checkpoint/download size, not as the total RAM or GPU memory needed to fine-tune the model. Training also needs memory for activations, gradients, optimizer state, and temporary tensors.

A larger model is not automatically the right choice. Choose a size that fits the available hardware and the objective of the experiment.

## 4. GPT-2 Medium Configuration

The model architecture must match the checkpoint. The configuration used in the project is:

| Setting | Value | Meaning |
|---|---:|---|
| Vocabulary size | 50,257 | Number of token IDs the model can represent. |
| Context length | 1,024 | Maximum number of token positions processed at once. |
| Embedding dimension | 1,024 | Width of each token representation in GPT-2 Medium. |
| Transformer blocks | 24 | Number of Transformer layers. |
| Attention heads | 16 | Number of attention heads in each block. |
| Dropout | 0.0 | Dropout is disabled to match the pre-trained GPT-2 checkpoint setup used here. |
| QKV bias | `True` | Query, key, and value projections include bias parameters. |

### Why must the configuration match?

A checkpoint contains tensors with specific shapes. For example, an embedding matrix or attention projection trained for one embedding dimension cannot be copied directly into a differently shaped layer.

When loading weights, check that the model architecture uses the same:

- Vocabulary size.
- Context length and positional embedding size.
- Embedding dimension.
- Number of Transformer blocks.
- Number of attention heads.
- Attention bias configuration.

A mismatch can cause shape errors or, more dangerously, an incorrect mapping if a custom loader is written incorrectly.

### Configuration code

The following dictionary describes the GPT-2 Medium architecture. The model class must already be defined in the project.

```python
BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 1024,
    "n_heads": 16,
    "n_layers": 24,
    "drop_rate": 0.0,
    "qkv_bias": True,
}
```

**Code explanation:** `BASE_CONFIG` is a Python dictionary. It stores the architectural choices that are passed to the GPT model constructor. These settings describe the shape and behavior of the model; they are not the learned weights themselves.

## 5. What the Checkpoint Loading Process Does

The project uses two main stages to make the released GPT-2 checkpoint usable by the custom PyTorch model.

### Stage 1: Download and parse the checkpoint

The download helper obtains the files for the selected GPT-2 size. The checkpoint data is then read and organized into a Python parameter dictionary.

Conceptually:

```text
GPT-2 checkpoint files
        |
        v
Download model files
        |
        v
Read / parse checkpoint tensors
        |
        v
Parameter dictionary
```

The transcript refers to a helper named `download_and_load_gpt2`. It returns model settings and a dictionary of parameters. It also describes the lower-level TensorFlow checkpoint parsing helper, which converts the released checkpoint representation into arrays that can be mapped into the custom architecture.

### Stage 2: Copy the tensors into the GPT model

The custom GPT architecture has already been constructed in PyTorch. A mapping function copies each checkpoint tensor into its matching model parameter.

```text
Parameter dictionary          Custom GPT-2 model
        |                              |
        +---------- mapping -----------+
                       |
                       v
            Model with pre-trained weights
```

The transcript refers to this mapping helper as `load_weights_into_gpt`.

This is not a new training operation. It is parameter assignment: the model's randomly initialized tensors are replaced with the values from the pre-trained checkpoint.

### Why not load the downloaded files directly into arbitrary layers?

Checkpoint files and model implementations may store parameters in different structures or naming conventions. A mapping function handles those differences and places each array into the correct layer and parameter location.

For this reason, the architecture and the weight-mapping function must come from compatible versions of the same GPT-2 implementation.

## 6. Downloading and Loading GPT-2 Medium

The following example shows the sequence described in the project. It assumes that the project already contains:

- A compatible `GPTModel` implementation.
- The `download_and_load_gpt2` helper.
- The `load_weights_into_gpt` mapping helper.

The import paths may need to be adjusted to match the names of the files in your own project.

```python
import torch

# Import these from the files used in your GPT-2-from-scratch project.
from previous_model_file import GPTModel, load_weights_into_gpt
from gpt_download3 import download_and_load_gpt2

BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 1024,
    "n_heads": 16,
    "n_layers": 24,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

# 1. Construct the model architecture.
model = GPTModel(BASE_CONFIG)

# 2. Download and parse the GPT-2 Medium checkpoint.
settings, params = download_and_load_gpt2(
    model_size="355M",
    models_dir="gpt2",
)

# 3. Copy the checkpoint tensors into the model.
load_weights_into_gpt(model, params)

# 4. Switch to evaluation behavior for the baseline generation test.
model.eval()
```

### Line-by-line explanation

- `import torch` loads PyTorch, which provides the tensor and neural-network functionality used by the model.
- `GPTModel(BASE_CONFIG)` constructs the architecture. At this point, its parameters are initialized, but they do not yet contain the downloaded GPT-2 knowledge.
- `download_and_load_gpt2(...)` downloads the selected `355M` checkpoint and returns its settings and parsed parameter dictionary.
- `load_weights_into_gpt(model, params)` maps the pre-trained tensors into the custom model.
- `model.eval()` switches modules such as dropout into evaluation behavior. It does **not** freeze parameters and does **not** perform fine-tuning.

The helper names and model-size string above follow the transcript. The import paths are project-specific placeholders; replace `previous_model_file` with the actual Python module containing your model implementation.

## 7. Selecting a Compute Device

The transcript demonstrates CPU execution and mentions CUDA for NVIDIA GPUs and MPS for Apple Silicon.

A basic device-selection pattern is:

```python
if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model = model.to(device)
```

**How it works:**

- `torch.cuda.is_available()` checks whether a CUDA-capable GPU is available to PyTorch.
- `torch.backends.mps.is_available()` checks whether the Apple Metal Performance Shaders backend is available.
- If neither accelerator is available, the code uses the CPU.
- `model.to(device)` moves the model parameters to the selected device.

The same device must be used consistently for model inputs and model parameters. A common error is sending input tensors to the GPU while leaving the model on the CPU.

### Device transfer inside a custom collate function

In the preceding batching stage, the custom collate function accepted a `device` argument. The transcript places batch tensor creation and device transfer inside that function, rather than doing the transfer in the training loop.

There is an important implementation caveat: moving batches to CUDA from DataLoader worker processes is generally not the safest or most portable approach. A robust default is to let the collate function create CPU tensors, then move each batch to the selected accelerator in the main training process. CUDA workflows can additionally use pinned memory and non-blocking transfers where appropriate.

For example, the usual training-loop pattern is:

```python
for input_batch, target_batch in train_loader:
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # Forward pass, loss calculation, backward pass,
    # and optimizer update are implemented in the training stage.
```

This keeps the DataLoader responsible for preparing batches and the training process responsible for placing them on the model's device. It is especially useful when using multiple DataLoader workers.

## 8. Evaluating the Base Model Before Fine-Tuning

After loading the checkpoint, the project tests the model on an instruction from the validation data before any instruction fine-tuning has taken place.

The example asks the model to convert an active sentence into passive voice:

**Instruction:** Convert the active sentence to passive.

**Input:** The chef cooks the meal every day.

**Expected response:** The meal is cooked by the chef every day.

This is a baseline test. Its purpose is to observe how the pre-trained GPT-2 model behaves before it has been adapted to the instruction dataset.

### Build the prompt

The model receives the Alpaca-style prompt, with the response section left open so it can continue generating:

```python
prompt = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n"
    "Convert the active sentence to passive.\n\n"
    "### Input:\n"
    "The chef cooks the meal every day.\n\n"
    "### Response:\n"
)
```

The prompt template must be consistent with the format used to prepare the instruction dataset. A different prompt format can change how the model interprets the request.

### Generate a continuation

The transcript uses a previously defined generation helper and sets the maximum number of new tokens to 35. The context length for GPT-2 Medium is 1,024.

The example below assumes that the project already has a compatible `generate` function and a GPT-2 tokenizer object named `tokenizer`.

```python
prompt_ids = tokenizer.encode(prompt)

input_ids = torch.tensor(
    prompt_ids,
    dtype=torch.long,
    device=device,
).unsqueeze(0)

with torch.no_grad():
    generated_ids = generate(
        model=model,
        idx=input_ids,
        max_new_tokens=35,
        context_size=BASE_CONFIG["context_length"],
    )
```

**Code explanation:**

- `tokenizer.encode(prompt)` converts the prompt text into GPT-2 token IDs.
- `torch.tensor(..., dtype=torch.long)` creates an integer tensor, which is the expected type for token IDs.
- `.unsqueeze(0)` adds a batch dimension. A prompt with `T` token IDs becomes a tensor with shape `(1, T)`.
- `torch.no_grad()` disables gradient tracking during this inference-only check. It reduces unnecessary memory use because no optimizer update is being performed.
- `max_new_tokens=35` limits the number of newly generated tokens.
- `context_size=1024` supplies the model's context limit to the generation helper.

The exact `generate` function signature can differ between project versions. Match the argument names to the generation helper defined in your existing codebase.

## 9. Separating the Generated Response from the Prompt

Autoregressive generation commonly returns the original prompt followed by the newly generated continuation. That is useful when inspecting the complete sequence, but an assistant application usually needs only the new response.

The reliable way to separate the response is to use the number of prompt **tokens**, not the number of prompt characters.

```python
prompt_token_count = input_ids.shape[1]

response_ids = generated_ids[0, prompt_token_count:]
response_text = tokenizer.decode(response_ids.tolist())

print(response_text)
```

### Why slice by token count?

The model generates token IDs, not characters. A single token can represent a whole word, part of a word, punctuation, or whitespace. Therefore, the number of characters in the original prompt is not a valid position for slicing the generated token sequence.

- `input_ids.shape[1]` gives the number of prompt tokens.
- `generated_ids[0, prompt_token_count:]` selects only the continuation after those prompt tokens.
- `tokenizer.decode(...)` converts the generated token IDs back into readable text.

This assumes the generation helper preserves the original prompt tokens at the start of its returned sequence, as the helper used in the project does.

## 10. What the Baseline Result Tells Us

The transcript reports that the pre-trained GPT-2 Medium model does not correctly perform the active-to-passive transformation in this example. Instead, it largely repeats the input sentence and parts of the instruction, and produces an unsuitable response.

This illustrates the distinction between two capabilities:

- **Text completion:** Continue a sequence with plausible next tokens.
- **Instruction following:** Interpret a request and produce an answer that performs the requested operation.

A base language model is trained primarily to predict the next token in text. That objective gives it broad language ability, but it does not guarantee reliable behavior on user instructions.

The baseline test motivates the next stage: instruction fine-tuning updates the model using supervised instruction/response examples.

**Evaluation caution:** One generated example is an illustration, not a rigorous measurement of overall instruction-following ability. A proper evaluation should use a representative held-out set and task-appropriate metrics or human review. The test split should remain untouched until final evaluation.

## 11. Practical Memory and Performance Considerations

### Checkpoint storage is not training memory

A 355-million-parameter model with 32-bit floating-point parameters requires roughly:

$$
355{,}000{,}000 \times 4 \text{ bytes} \approx 1.42 \text{ GB}
$$

This is only a rough parameter-storage calculation. Actual checkpoint size can differ because of serialization and metadata. Fine-tuning needs additional memory for gradients, optimizer state, activations, and temporary computations. Consequently, a system that can download and load a checkpoint may still be unable to fine-tune it comfortably.

### Choosing the model size

- Use GPT-2 Small when memory is limited or when first validating the full code pipeline.
- Use GPT-2 Medium when the hardware can support its memory and compute requirements.
- Consider larger variants only when the available memory and compute budget support them.

The transcript selects GPT-2 Medium for the project but explicitly mentions GPT-2 Small as an alternative for less capable hardware.

### Reproducibility

Keep the following aligned across experiments:

- Model architecture configuration.
- Checkpoint variant.
- Tokenizer and vocabulary.
- Prompt template.
- Context length.
- Generation settings.

Changing one of these can change model behavior or cause compatibility errors, even before fine-tuning starts.

## 12. Common Mistakes

| Mistake | Why it is a problem | Better approach |
|---|---|---|
| Constructing the wrong GPT-2 variant | Parameter shapes may not match the checkpoint. | Match the architecture configuration to the checkpoint variant. |
| Treating download as fine-tuning | Downloading weights does not update them. | Run the supervised training loop in the next stage. |
| Forgetting to map checkpoint tensors | The model remains randomly initialized or incompletely initialized. | Call the compatible weight-mapping helper and verify loading. |
| Confusing checkpoint size with training memory | Training requires memory beyond the parameter tensors. | Budget for gradients, optimizer states, and activations. |
| Moving inputs to a different device from the model | PyTorch raises a device mismatch error. | Move both model and input tensors to the same device. |
| Assuming `.eval()` freezes parameters | Evaluation mode only changes behavior of modules such as dropout. | Use `requires_grad` settings separately when freezing is intended. |
| Printing the prompt and continuation together | The actual answer becomes difficult to inspect. | Slice generated IDs at the prompt token count before decoding. |
| Slicing tokens using character length | Token and character positions are not equivalent. | Use `input_ids.shape[1]` as the prompt length. |
| Treating one baseline output as a full evaluation | A single example is not representative of model performance. | Evaluate on a held-out collection of examples. |

## 13. Key Takeaways

1. Instruction fine-tuning begins from a pre-trained model checkpoint, not from random weights.
2. This project uses GPT-2 Medium, with approximately 355 million parameters, a 1,024-token context length, 24 Transformer blocks, and 16 attention heads.
3. The model configuration must match the checkpoint so that tensors can be mapped into the correct layers.
4. Downloading and parsing a checkpoint produces a parameter dictionary; a separate mapping function copies those parameters into the custom PyTorch model.
5. `model.eval()` sets evaluation behavior but does not train or freeze the model.
6. The baseline generation example shows why a pre-trained completion model still needs instruction fine-tuning for reliable instruction following.
7. The next stage is to fine-tune the loaded model using the prepared instruction DataLoaders.

## 14. Glossary

| Term | Meaning |
|---|---|
| Pre-trained model | A model whose parameters have already been optimized on a large training corpus. |
| Checkpoint | A saved collection of model parameters and related training information. |
| Parameter | A learned numerical value in a neural network, such as a weight or bias. |
| Weight mapping | The process of copying checkpoint tensors into the matching parameters of a model implementation. |
| GPT-2 Medium | A GPT-2 model variant with approximately 355 million parameters. |
| Context length | The maximum number of token positions the model can process in one sequence. |
| Evaluation mode | A model mode that changes the behavior of certain layers, such as dropout, for inference. |
| Inference | Using a trained model to generate predictions without updating its parameters. |
| Fine-tuning | Further training a pre-trained model on a narrower dataset or task. |
| Autoregressive generation | Generating a sequence one token at a time, using previous tokens as context. |

## References

- Source title: *Instruction fine-tuning: Loading pre-trained LLM weights*
- Source transcript: [https://2outube.com/watch?v=__OiQznq4ao](https://2outube.com/watch?v=__OiQznq4ao)
- Related project components referenced in the transcript: the GPT-2 architecture, GPT-2 checkpoint download/parser, checkpoint-to-model weight mapping helper, GPT-2 tokenizer, and generation helper from the preceding stages.
