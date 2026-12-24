# Loading Pre-trained Weights from OpenAI GPT-2

## Table of Contents

- [1. Overview](#1-overview)
- [2. Why Load Pre-trained Weights?](#2-why-load-pre-trained-weights)
- [3. GPT-2 Model Variants and Configuration](#3-gpt-2-model-variants-and-configuration)
- [4. The GPT-2 Checkpoint Files](#4-the-gpt-2-checkpoint-files)
  - [4.1 Checkpoint pointer and TensorFlow checkpoint files](#41-checkpoint-pointer-and-tensorflow-checkpoint-files)
  - [4.2 Vocabulary and BPE files](#42-vocabulary-and-bpe-files)
  - [4.3 Model hyperparameters](#43-model-hyperparameters)
- [5. Downloading and Reading the Checkpoint](#5-downloading-and-reading-the-checkpoint)
  - [5.1 Required libraries](#51-required-libraries)
  - [5.2 Download helper workflow](#52-download-helper-workflow)
  - [5.3 Loading TensorFlow checkpoint tensors](#53-loading-tensorflow-checkpoint-tensors)
- [6. Understanding the Parameter Dictionary](#6-understanding-the-parameter-dictionary)
  - [6.1 Top-level keys](#61-top-level-keys)
  - [6.2 Embedding parameters](#62-embedding-parameters)
  - [6.3 Transformer-block parameters](#63-transformer-block-parameters)
  - [6.4 Final LayerNorm parameters](#64-final-layernorm-parameters)
- [7. Matching the PyTorch GPT-2 Configuration](#7-matching-the-pytorch-gpt-2-configuration)
- [8. Tensor Layout: Why Transposition Matters](#8-tensor-layout-why-transposition-matters)
- [9. Mapping Checkpoint Weights into the PyTorch Model](#9-mapping-checkpoint-weights-into-the-pytorch-model)
  - [9.1 Shape-safe assignment helper](#91-shape-safe-assignment-helper)
  - [9.2 Embedding and attention weights](#92-embedding-and-attention-weights)
  - [9.3 Feed-forward network and LayerNorm weights](#93-feed-forward-network-and-layernorm-weights)
  - [9.4 Weight tying](#94-weight-tying)
- [10. Loading the Weights and Generating Text](#10-loading-the-weights-and-generating-text)
- [11. Understanding the Generation Results](#11-understanding-the-generation-results)
- [12. Common Mistakes and Debugging](#12-common-mistakes-and-debugging)
- [13. Key Takeaways](#13-key-takeaways)
- [14. Glossary](#14-glossary)
- [References](#references)

---

## 1. Overview

A GPT architecture contains many trainable parameters: token embeddings, positional embeddings, attention projections, feed-forward layers, and LayerNorm scale and shift values. Initializing a GPT model creates these parameters, but the initial values are random. The model needs training before those parameters encode useful language patterns.

Instead of training a small GPT-2-style model on a tiny text file, this workflow downloads the publicly released GPT-2 checkpoint and transfers its learned parameters into a PyTorch implementation of the GPT-2 architecture.

The overall process is:

1. Download the GPT-2 checkpoint files.
2. Read the model configuration and TensorFlow checkpoint.
3. Convert the checkpoint tensors into a structured parameter dictionary.
4. Create a PyTorch GPT-2 model with a matching architecture and configuration.
5. Map every downloaded tensor to its corresponding PyTorch parameter.
6. Generate text using the model with the pre-trained weights.

The key idea is **architecture compatibility**. The model structure, dimensions, parameter names, and tensor layouts must match the checkpoint.

## 2. Why Load Pre-trained Weights?

Training a language model requires a large amount of text data and substantial computation. A small model trained on one short book for a few epochs can learn patterns from that book, but it will generally not develop broad language capabilities.

Pre-trained weights contain parameter values learned during a much larger training process. Loading them gives the local model a useful starting point without repeating the original pre-training process.

| Randomly initialized model | Model with pre-trained GPT-2 weights |
|---|---|
| Parameters begin with random values. | Parameters contain values learned during pre-training. |
| Needs training before producing useful language. | Can generate coherent text immediately after correct loading. |
| A tiny training dataset provides limited language coverage. | The checkpoint reflects a much larger pre-training process. |

**Important distinction:** Loading pre-trained weights does not mean that the model architecture has changed. The architecture remains the PyTorch GPT implementation; its parameter values are replaced with the checkpoint values.

## 3. GPT-2 Model Variants and Configuration

The transcript identifies four GPT-2 model sizes:

| Model variant | Approximate parameter count |
|---|---:|
| GPT-2 Small | 124 million |
| GPT-2 Medium | 355 million |
| GPT-2 Large | 774 million |
| GPT-2 XL | 1,558 million |

The hands-on walkthrough uses GPT-2 Small, commonly called GPT-2 124M.

Its core configuration is:

| Setting | Value | Meaning |
|---|---:|---|
| Vocabulary size | 50,257 | Number of token IDs the model can represent. |
| Context length | 1,024 | Maximum number of token positions in the model's original context window. |
| Embedding dimension | 768 | Width of each token and hidden representation. |
| Attention heads | 12 | Number of attention heads in each Transformer block. |
| Transformer blocks | 12 | Number of stacked Transformer blocks. |
| Dropout | 0.1 | Dropout probability used in the model configuration described in this series. |
| QKV bias | Enabled | Query, key, and value projections include bias vectors. |

Earlier experiments in the series used a context length of 256 to reduce computation. To match the original GPT-2 Small checkpoint, the context length must be changed to 1,024. The query-key-value bias setting must also be changed from `False` to `True` because the checkpoint contains those bias parameters.

## 4. The GPT-2 Checkpoint Files

The downloaded GPT-2 directory contains seven files. They do not all store the same kind of information.

| File | Purpose |
|---|---|
| `checkpoint` | Identifies the TensorFlow checkpoint path to load. |
| `encoder.json` | Maps token strings to token IDs. |
| `hparams.json` | Stores model hyperparameters such as vocabulary size, context length, embedding dimension, head count, and layer count. |
| `model.ckpt.data-00000-of-00001` | Contains the checkpoint tensor values. |
| `model.ckpt.index` | Stores index information for checkpoint tensors. |
| `model.ckpt.meta` | Contains TensorFlow graph metadata. |
| `vocab.bpe` | Stores byte-pair encoding merge information. |

The transcript reports that the collection is approximately 500 MB for the model being demonstrated. File sizes can vary by model variant and distribution.

### 4.1 Checkpoint pointer and TensorFlow checkpoint files

The `checkpoint` file is a small pointer file. It identifies the checkpoint prefix that TensorFlow should read. The actual learned tensor values are stored in the checkpoint data file, with index and metadata files supporting the checkpoint format.

The main checkpoint prefix is commonly resolved with:

```python
import tensorflow as tf

checkpoint_path = tf.train.latest_checkpoint(model_directory)
print(checkpoint_path)
```

`tf.train.latest_checkpoint()` reads the checkpoint metadata and returns the path prefix for the latest checkpoint in the directory.

### 4.2 Vocabulary and BPE files

`encoder.json` contains the vocabulary mapping. It associates each token with an integer token ID.

For GPT-2, the vocabulary contains 50,257 entries. The end-of-text token uses ID `50256`.

`vocab.bpe` contains the byte-pair encoding merge rules. BPE is a subword tokenization method: frequently occurring byte or character sequences can be merged into larger units that become tokens. Therefore, one written word is not necessarily one token.

The tokenizer files are needed to convert text into the token IDs expected by the pre-trained model and to decode generated token IDs back into text.

### 4.3 Model hyperparameters

`hparams.json` contains architecture settings. The transcript uses these settings to construct a Python dictionary with values such as:

- `n_vocab`: vocabulary size.
- `n_ctx`: context length.
- `n_embd`: embedding dimension.
- `n_head`: number of attention heads.
- `n_layer`: number of Transformer blocks.

These settings describe the checkpoint architecture. They are not themselves the learned weight matrices.

## 5. Downloading and Reading the Checkpoint

The original GPT-2 weights described here were distributed as TensorFlow checkpoints, while the model implementation in this workflow is written in PyTorch. TensorFlow is therefore used to read the original checkpoint, after which its arrays are converted and assigned to PyTorch parameters.

### 5.1 Required libraries

The transcript's environment uses TensorFlow 2.15 or newer and `tqdm` 4.66 or newer for checkpoint reading and download progress. Installations may differ depending on the Python and operating-system environment.

```bash
pip install "tensorflow>=2.15" "tqdm>=4.66"
```

What the command does:

- `pip install` installs Python packages into the active Python environment.
- `tensorflow` provides APIs for reading the TensorFlow checkpoint.
- `tqdm` displays progress bars while files are downloaded.
- The version constraints request versions at or above those used in the walkthrough.

The model implementation also requires PyTorch and NumPy.

### 5.2 Download helper workflow

The download utility described in the transcript contains three main functions:

- `download_file()`: downloads one file and stores it locally.
- `load_gpt2_params_from_tf_ckpt()`: reads model tensors from the TensorFlow checkpoint and organizes them.
- `download_and_load_gpt2()`: coordinates the download, reads the checkpoint path, loads the hyperparameters, and returns the settings and parameter dictionaries.

The main function conceptually follows this structure:

```python
import json
import os
import tensorflow as tf


def read_gpt2_settings(model_directory):
    """Read the architecture settings stored in hparams.json."""
    hparams_path = os.path.join(model_directory, "hparams.json")
    with open(hparams_path, "r", encoding="utf-8") as file:
        raw_settings = json.load(file)

    settings = {
        "n_vocab": raw_settings["n_vocab"],
        "n_ctx": raw_settings["n_ctx"],
        "n_embd": raw_settings["n_embd"],
        "n_head": raw_settings["n_head"],
        "n_layer": raw_settings["n_layer"],
    }
    return settings


def get_checkpoint_path(model_directory):
    """Find the TensorFlow checkpoint prefix in the model directory."""
    checkpoint_path = tf.train.latest_checkpoint(model_directory)
    if checkpoint_path is None:
        raise FileNotFoundError(
            f"No TensorFlow checkpoint found in: {model_directory}"
        )
    return checkpoint_path
```

This snippet shows the configuration and checkpoint-discovery steps. The actual download utility must also download the seven files and call the parameter-extraction function.

### 5.3 Loading TensorFlow checkpoint tensors

TensorFlow provides a checkpoint reader that can retrieve individual tensors by their stored names.

```python
import tensorflow as tf

reader = tf.train.load_checkpoint(checkpoint_path)
variable_shapes = reader.get_variable_to_shape_map()

for variable_name, shape in variable_shapes.items():
    print(variable_name, shape)
```

The variable names reveal where a tensor belongs in the original GPT-2 architecture. For example, names under `model/h0/attn` belong to the attention module in Transformer block 0, while names under `model/h0/mlp` belong to that block's feed-forward network.

A checkpoint reader returns NumPy-compatible tensor values. Those values are later converted into PyTorch tensors and assigned to the model.

## 6. Understanding the Parameter Dictionary

The extraction function organizes checkpoint values into a nested Python dictionary called `params`. This organization makes the checkpoint easier to map to the PyTorch model.

### 6.1 Top-level keys

The transcript identifies five top-level keys:

| Key | Stores |
|---|---|
| `wte` | Token embedding matrix. |
| `wpe` | Positional embedding matrix. |
| `blocks` | Parameters for all Transformer blocks. |
| `g` | Scale parameter of the final LayerNorm. |
| `b` | Shift parameter of the final LayerNorm. |

A simplified representation looks like this:

```python
params = {
    "wte": token_embedding_weights,
    "wpe": positional_embedding_weights,
    "blocks": [
        {
            "attn": {
                "c_attn": {"w": fused_qkv_weight, "b": fused_qkv_bias},
                "c_proj": {"w": attention_output_weight, "b": attention_output_bias},
            },
            "mlp": {
                "c_fc": {"w": feed_forward_input_weight, "b": feed_forward_input_bias},
                "c_proj": {"w": feed_forward_output_weight, "b": feed_forward_output_bias},
            },
            "ln_1": {"g": norm1_scale, "b": norm1_shift},
            "ln_2": {"g": norm2_scale, "b": norm2_shift},
        },
        # One dictionary for each remaining Transformer block.
    ],
    "g": final_norm_scale,
    "b": final_norm_shift,
}
```

This is a structural illustration rather than a literal checkpoint dump. The actual `blocks` list contains one entry for every Transformer block.

### 6.2 Embedding parameters

**Token embedding (`wte`)**

Each token ID is mapped to a learned vector with 768 values. For GPT-2 Small, the matrix shape is:

$$
\text{wte shape} = (50,257, 768)
$$

There is one row per vocabulary token and one column per embedding dimension.

**Positional embedding (`wpe`)**

The model also needs information about token positions. GPT-2 uses a learned positional embedding for each position in its context window.

$$
\text{wpe shape} = (1,024, 768)
$$

Token and positional embeddings have the same embedding width, so they can be added element by element.

### 6.3 Transformer-block parameters

The `blocks` key contains a separate parameter dictionary for each Transformer block. GPT-2 Small contains 12 blocks, indexed from 0 through 11.

Each block contains parameters for four main areas:

1. Multi-head self-attention.
2. Attention output projection.
3. Feed-forward network.
4. Two LayerNorm modules.

**Attention projection (`attn`)**

The GPT-2 checkpoint stores query, key, and value projections together in one fused matrix named `c_attn`. The fused weight and bias are split into three parts when loading them into a PyTorch implementation that uses separate query, key, and value linear layers.

For embedding width 768:

$$
W_{QKV} \in \mathbb{R}^{768 \times 2304}
$$

Splitting the last dimension into three gives:

$$
W_Q, W_K, W_V \in \mathbb{R}^{768 \times 768}
$$

The fused bias has 2,304 values and is split into three vectors of 768 values each.

The attention output projection is stored under `attn/c_proj`.

**Feed-forward network (`mlp`)**

The GPT-2 feed-forward network first expands the hidden representation from 768 to 3,072 dimensions, then projects it back to 768 dimensions.

$$
768 \rightarrow 3072 \rightarrow 768
$$

The checkpoint names these layers `c_fc` and `c_proj`:

- `c_fc`: expansion layer.
- `c_proj`: contraction/output layer.

Each layer has a weight matrix and a bias vector.

**LayerNorm (`ln_1` and `ln_2`)**

Each Transformer block contains two LayerNorm modules. Each LayerNorm has two learned parameters:

- `g`: scale, equivalent to the learned multiplicative parameter.
- `b`: shift, equivalent to the learned additive parameter.

LayerNorm's mean and variance calculations do not require stored learned matrices, but the scale and shift vectors are trainable.

### 6.4 Final LayerNorm parameters

After the final Transformer block, GPT-2 applies a final LayerNorm before producing vocabulary logits. Its scale and shift parameters are stored at the top level as `params["g"]` and `params["b"]`.

They are separate from each block's `ln_1` and `ln_2` parameters.

## 7. Matching the PyTorch GPT-2 Configuration

The PyTorch model must have the same dimensions and architectural options as the checkpoint.

```python
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": True,
}
```

Two changes are especially important when adapting the smaller educational configuration used earlier in the series:

1. Set `context_length` to `1024`, matching GPT-2 Small's original context length.
2. Set `qkv_bias` to `True`, because the checkpoint contains query, key, and value bias tensors.

A mismatch can cause missing parameters, shape errors, or a model that does not reproduce the expected behavior.

## 8. Tensor Layout: Why Transposition Matters

One of the most important details when transferring weights between frameworks is the layout of linear-layer weight matrices.

A PyTorch `nn.Linear` layer stores its weight as:

$$
W_{\text{PyTorch}} \in \mathbb{R}^{\text{out\_features} \times \text{in\_features}}
$$

A TensorFlow dense-layer kernel is commonly stored in the opposite orientation:

$$
W_{\text{TensorFlow}} \in \mathbb{R}^{\text{in\_features} \times \text{out\_features}}
$$

Therefore, a TensorFlow dense kernel usually needs to be transposed before assignment to a PyTorch `nn.Linear.weight` parameter.

For example, the feed-forward expansion kernel is stored as:

$$
(768, 3072)
$$

The corresponding PyTorch linear weight must have shape:

$$
(3072, 768)
$$

So the transfer uses:

```python
pytorch_weight = tensorflow_weight.T
```

Do not automatically transpose every checkpoint tensor. Embedding matrices and LayerNorm vectors are assigned in their existing orientation. The transpose is needed for the dense/linear kernels whose storage conventions differ.

## 9. Mapping Checkpoint Weights into the PyTorch Model

The purpose of `load_weights_into_gpt()` is to copy each tensor in `params` into the correct PyTorch module.

The examples below assume the PyTorch GPT implementation uses these attribute names:

- `model.tok_emb` and `model.pos_emb` for embeddings.
- `model.trf_blocks` for the Transformer blocks.
- `block.att` for attention and `block.ff` for the feed-forward network.
- `block.norm1` and `block.norm2` for the block's LayerNorm modules.
- `model.final_norm` for the final LayerNorm.

If the class uses different attribute names, change the destination paths while preserving the tensor mapping and shapes.

### 9.1 Shape-safe assignment helper

Before replacing a parameter, verify that the source and destination shapes match.

```python
import torch


def assign_parameter(destination, source_array):
    """Convert a NumPy array and verify its shape before assignment."""
    source_tensor = torch.as_tensor(
        source_array,
        dtype=destination.dtype,
        device=destination.device,
    )

    if destination.shape != source_tensor.shape:
        raise ValueError(
            f"Shape mismatch: model expects {tuple(destination.shape)}, "
            f"but checkpoint contains {tuple(source_tensor.shape)}"
        )

    return torch.nn.Parameter(source_tensor.clone())
```

Why this helper matters:

- The checkpoint tensor is converted to a PyTorch tensor.
- The destination parameter's data type and device are preserved.
- The shapes are checked before assignment.
- A mismatch raises a clear error instead of silently loading the wrong values.

### 9.2 Embedding and attention weights

The embedding matrices can be assigned directly because their layouts match the corresponding PyTorch embedding weights.

```python
import numpy as np


def load_embeddings_and_attention(model, params):
    # Token and positional embeddings: no transpose is needed.
    model.tok_emb.weight = assign_parameter(
        model.tok_emb.weight,
        params["wte"],
    )
    model.pos_emb.weight = assign_parameter(
        model.pos_emb.weight,
        params["wpe"],
    )

    for block_index, block_params in enumerate(params["blocks"]):
        block = model.trf_blocks[block_index]
        attention_params = block_params["attn"]

        # The checkpoint stores Q, K, and V together in c_attn.
        fused_qkv_weight = attention_params["c_attn"]["w"]
        fused_qkv_bias = attention_params["c_attn"]["b"]

        q_weight, k_weight, v_weight = np.split(
            fused_qkv_weight, 3, axis=-1
        )
        q_bias, k_bias, v_bias = np.split(
            fused_qkv_bias, 3, axis=-1
        )

        # TensorFlow dense kernels are transposed for PyTorch Linear layers.
        block.att.W_query.weight = assign_parameter(
            block.att.W_query.weight, q_weight.T
        )
        block.att.W_key.weight = assign_parameter(
            block.att.W_key.weight, k_weight.T
        )
        block.att.W_value.weight = assign_parameter(
            block.att.W_value.weight, v_weight.T
        )

        block.att.W_query.bias = assign_parameter(
            block.att.W_query.bias, q_bias
        )
        block.att.W_key.bias = assign_parameter(
            block.att.W_key.bias, k_bias
        )
        block.att.W_value.bias = assign_parameter(
            block.att.W_value.bias, v_bias
        )

        # Attention output projection.
        attention_output = attention_params["c_proj"]
        block.att.out_proj.weight = assign_parameter(
            block.att.out_proj.weight,
            attention_output["w"].T,
        )
        block.att.out_proj.bias = assign_parameter(
            block.att.out_proj.bias,
            attention_output["b"],
        )
```

The line `np.split(..., 3, axis=-1)` divides the fused QKV matrix into three equal sections along its output dimension. The corresponding three sections of the fused bias are split in the same order.

### 9.3 Feed-forward network and LayerNorm weights

The feed-forward network also uses TensorFlow dense kernels, so its weight matrices are transposed before assignment.

```python
def load_feed_forward_and_norms(model, params):
    for block_index, block_params in enumerate(params["blocks"]):
        block = model.trf_blocks[block_index]

        # Feed-forward expansion layer: 768 -> 3072.
        fc_params = block_params["mlp"]["c_fc"]
        block.ff.fc1.weight = assign_parameter(
            block.ff.fc1.weight,
            fc_params["w"].T,
        )
        block.ff.fc1.bias = assign_parameter(
            block.ff.fc1.bias,
            fc_params["b"],
        )

        # Feed-forward contraction layer: 3072 -> 768.
        projection_params = block_params["mlp"]["c_proj"]
        block.ff.fc2.weight = assign_parameter(
            block.ff.fc2.weight,
            projection_params["w"].T,
        )
        block.ff.fc2.bias = assign_parameter(
            block.ff.fc2.bias,
            projection_params["b"],
        )

        # First LayerNorm in the Transformer block.
        norm1_params = block_params["ln_1"]
        block.norm1.scale = assign_parameter(
            block.norm1.scale,
            norm1_params["g"],
        )
        block.norm1.shift = assign_parameter(
            block.norm1.shift,
            norm1_params["b"],
        )

        # Second LayerNorm in the Transformer block.
        norm2_params = block_params["ln_2"]
        block.norm2.scale = assign_parameter(
            block.norm2.scale,
            norm2_params["g"],
        )
        block.norm2.shift = assign_parameter(
            block.norm2.shift,
            norm2_params["b"],
        )

    # Final LayerNorm, after all Transformer blocks.
    model.final_norm.scale = assign_parameter(
        model.final_norm.scale,
        params["g"],
    )
    model.final_norm.shift = assign_parameter(
        model.final_norm.shift,
        params["b"],
    )
```

### 9.4 Weight tying

GPT-2 ties the token embedding matrix to the output projection matrix. This means the model does not need a separate learned output-head matrix with independent values.

The output head uses the same weight parameter as the token embedding layer:

```python
model.out_head.weight = model.tok_emb.weight
```

This assignment makes the two modules reference the same PyTorch parameter. It is not merely a copy of equal values.

The GPT-2 weight-tying design is one reason the parameter count is lower than it would be if the output projection used a separate independent matrix.

**Implementation detail:** If the model replaces `tok_emb.weight` with a new `Parameter` during loading, perform the weight-tying assignment after the token embedding has been loaded. Otherwise, `out_head` could still reference the old parameter object.

### Complete mapping function

The preceding sections can be combined into one loader:

```python
def load_weights_into_gpt(model, params):
    """Load extracted GPT-2 checkpoint parameters into a PyTorch GPT model."""
    load_embeddings_and_attention(model, params)
    load_feed_forward_and_norms(model, params)

    # Tie the output head to the loaded token embedding matrix.
    model.out_head.weight = model.tok_emb.weight

    return model
```

This function expects the helper functions defined above and a model class with the stated attribute names. It also expects the parameter dictionary to use the key structure described in Section 6.

## 10. Loading the Weights and Generating Text

Once the checkpoint has been downloaded and extracted, create a model with the matching configuration and load the extracted parameters.

```python
import torch

# 1. Create the GPT-2 Small model with matching settings.
model = GPTModel(GPT_CONFIG_124M)

# 2. Load the extracted checkpoint parameters.
model = load_weights_into_gpt(model, params)

# 3. Move the model to the device used for inference.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 4. Switch to inference/evaluation mode.
model.eval()

# 5. Encode a prompt using the matching GPT-2 tokenizer.
start_context = "Every effort moves you"
encoded = tokenizer.encode(start_context)
input_ids = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0)

# 6. Generate new tokens using the generation function defined earlier.
with torch.no_grad():
    output_ids = generate(
        model=model,
        idx=input_ids,
        max_new_tokens=25,
        context_size=GPT_CONFIG_124M["context_length"],
        temperature=1.5,
        top_k=50,
    )

# 7. Decode token IDs back into text.
print(tokenizer.decode(output_ids.squeeze(0).tolist()))
```

The exact argument names for `generate()` depend on the generation function already defined in the project. The essential sequence is to encode with the GPT-2 tokenizer, run the model with the loaded weights, and decode the generated token IDs.

The transcript's example uses a temperature of 1.5 and top-k value of 50 for one generation run. It also changes temperature to 10 and 0.1 to demonstrate how decoding behavior changes.

## 11. Understanding the Generation Results

The transcript compares output from the randomly initialized or briefly trained model with output from the model after loading GPT-2's pre-trained weights.

The earlier small-data model generated text that was largely incoherent. After the GPT-2 weights were loaded correctly, the example prompt:

> Every effort moves you

produced a more coherent continuation, including a phrase similar to:

> Every effort moves you toward finding an ideal new way to practice something...

The improvement is expected because the loaded parameter values were learned during large-scale pre-training.

The transcript also demonstrates changing the temperature. A much higher temperature makes the probability distribution flatter and allows less likely tokens to be sampled more often. A low temperature concentrates probability on the most likely tokens.

### What coherent output tells us

Coherent text is a useful qualitative sanity check, but it is not a complete proof that every weight was mapped correctly. A stronger verification process includes:

- Confirming that every expected parameter was loaded.
- Checking tensor shapes before assignment.
- Checking that the model and tokenizer use the same vocabulary.
- Comparing a known prompt's output with a trusted GPT-2 implementation under matching decoding settings.
- Checking that the model produces finite logits and no unexpected NaN values.

## 12. Common Mistakes and Debugging

| Mistake | Why it causes a problem | How to check or fix it |
|---|---|---|
| Using context length 256 instead of 1,024 | The positional embedding matrix shape will not match the GPT-2 Small checkpoint. | Use the checkpoint's context length. |
| Leaving `qkv_bias=False` | The PyTorch attention layers will not have the bias parameters stored in the checkpoint. | Set `qkv_bias=True`. |
| Forgetting to split fused QKV weights | One checkpoint matrix must populate three separate PyTorch projections. | Split the last dimension into Q, K, and V in the correct order. |
| Forgetting to transpose linear kernels | TensorFlow and PyTorch linear layers commonly store weight matrices in opposite orientations. | Compare shapes and transpose the dense kernels when required. |
| Transposing embedding matrices | Embedding matrix layouts already match the PyTorch embedding layer. | Assign `wte` and `wpe` directly. |
| Loading only attention weights | The feed-forward network and normalization layers would remain randomly initialized. | Load every block component and the final LayerNorm. |
| Ignoring LayerNorm scale and shift | The model would not use the learned normalization parameters. | Load both `g` and `b` for every normalization layer. |
| Forgetting weight tying | The output head may retain an independent parameter rather than sharing the token embedding matrix. | Tie `model.out_head.weight` to `model.tok_emb.weight` after loading. |
| Using a different tokenizer | Token IDs would no longer correspond to the learned GPT-2 vocabulary. | Use the matching GPT-2 encoder and BPE merge files. |
| Treating a successful download as proof of a successful load | Downloading files does not guarantee that the tensors were mapped correctly. | Validate names, shapes, parameter coverage, and model output. |

### Practical debugging checklist

```python
# Inspect important parameter shapes after loading.
print("Token embeddings:", model.tok_emb.weight.shape)
print("Positional embeddings:", model.pos_emb.weight.shape)
print("Output head:", model.out_head.weight.shape)

# Confirm that the output head and token embeddings share the same parameter.
print(model.out_head.weight is model.tok_emb.weight)

# Run a small forward pass and check the logits.
model.eval()
with torch.no_grad():
    logits = model(input_ids)

print("Logits shape:", logits.shape)
print("All logits finite:", torch.isfinite(logits).all().item())
```

For a batch with shape `(B, T)`, GPT-2's output logits should have shape:

$$
(B, T, 50,257)
$$

The final dimension is the vocabulary size. The model returns a vocabulary-sized logit vector for each input token position.

## 13. Key Takeaways

1. A pre-trained checkpoint provides learned parameter values; the model architecture still needs to be created in PyTorch.
2. GPT-2's download contains model weights, model settings, and tokenizer files.
3. The TensorFlow checkpoint is read and reorganized into a nested parameter dictionary before loading into PyTorch.
4. The parameter dictionary contains token embeddings (`wte`), positional embeddings (`wpe`), Transformer blocks (`blocks`), and final LayerNorm values (`g`, `b`).
5. GPT-2 stores query, key, and value projection weights together; these are split when the PyTorch implementation uses separate Q, K, and V layers.
6. Dense-layer kernels generally need transposition when moving from TensorFlow's layout to PyTorch's `nn.Linear` layout.
7. GPT-2 uses weight tying between token embeddings and the output head.
8. The architecture configuration and tokenizer must match the checkpoint.
9. Coherent text is a useful sanity check, but shape and parameter validation are also necessary.

## 14. Glossary

| Term | Meaning |
|---|---|
| Pre-trained weights | Parameter values learned during an earlier training process. |
| Checkpoint | A saved collection of model parameter values and related metadata. |
| TensorFlow checkpoint | TensorFlow's checkpoint format for storing model tensors. |
| `state_dict` | A PyTorch dictionary containing a module's parameters and persistent buffers. |
| Token embedding | A learned vector representation associated with each token ID. |
| Positional embedding | A learned vector representing a token's position in the context. |
| BPE | Byte-pair encoding, a subword tokenization method. |
| QKV | Query, key, and value projections used by attention. |
| Fused QKV | A single matrix containing the query, key, and value projection weights together. |
| LayerNorm | A normalization operation with learned scale and shift parameters. |
| Weight tying | Sharing one parameter tensor between two model components. |
| Logits | Unnormalized scores produced by the model before softmax. |

## References

- Source title: *Loading pre-trained weights from OpenAI GPT-2*.
- GPT-2 checkpoint format and parameter names are described in the source transcript. The code examples show the transfer logic for a PyTorch GPT model with the attribute names specified in Section 9.
- Source URL: https://2outube.com/watch?v=yXrGeDNuymY
