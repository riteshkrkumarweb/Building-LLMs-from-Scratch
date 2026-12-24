# Coding GPT-2 to Predict the Next Token

This document explains how a GPT-style language model turns its output logits into new token IDs and repeatedly appends those tokens to generate text. It focuses on the inference-time generation loop: context cropping, selecting the final time-step logits, converting scores into probabilities, choosing a token, and feeding that token back into the model.

> **Scope:** The GPT-2 architecture is assumed to be already implemented. These notes focus on the next-token generation procedure that uses that model. A randomly initialized GPT-2-shaped model can execute the procedure, but it will not produce meaningful language until its weights have been trained or pretrained weights have been loaded.

## Table of Contents

- [1. The Next-Token Generation Idea](#1-the-next-token-generation-idea)
  - [1.1 Autoregressive generation](#11-autoregressive-generation)
  - [1.2 Context length](#12-context-length)
- [2. From GPT Logits to the Next Token](#2-from-gpt-logits-to-the-next-token)
  - [2.1 The logits tensor](#21-the-logits-tensor)
  - [2.2 Why only the final time step is used](#22-why-only-the-final-time-step-is-used)
  - [2.3 Softmax converts logits into probabilities](#23-softmax-converts-logits-into-probabilities)
  - [2.4 Greedy selection with argmax](#24-greedy-selection-with-argmax)
  - [2.5 Append the selected token](#25-append-the-selected-token)
- [3. Tensor Shape Walkthrough](#3-tensor-shape-walkthrough)
- [4. Implementing the Generation Function in PyTorch](#4-implementing-the-generation-function-in-pytorch)
  - [4.1 Function implementation](#41-function-implementation)
  - [4.2 Understanding each line](#42-understanding-each-line)
  - [4.3 Why the softmax step can be skipped for greedy decoding](#43-why-the-softmax-step-can-be-skipped-for-greedy-decoding)
- [5. Tokenizer and End-to-End Usage](#5-tokenizer-and-end-to-end-usage)
- [6. GPT-2 Small Configuration Reference](#6-gpt-2-small-configuration-reference)
- [7. Evaluation Mode and Inference](#7-evaluation-mode-and-inference)
- [8. Practical Behaviour and Limitations](#8-practical-behaviour-and-limitations)
- [9. Common Mistakes](#9-common-mistakes)
- [10. Key Takeaways](#10-key-takeaways)
- [11. Glossary](#11-glossary)
- [References](#references)

---

## 1. The Next-Token Generation Idea

A causal language model predicts the next token from the tokens that came before it. It does not normally generate an entire paragraph in one forward pass. Instead, it generates one token, appends that token to the input, and repeats the process.

For example, imagine the starting text is:

```text
Hello I am
```

A model might generate the following sequence:

| Generation step | Context provided to the model | Newly predicted token |
|---:|---|---|
| 1 | `Hello I am` | `a` |
| 2 | `Hello I am a` | `model` |
| 3 | `Hello I am a model` | `ready` |
| 4 | `Hello I am a model ready` | `to` |
| 5 | `Hello I am a model ready to` | `help` |

The final text becomes:

```text
Hello I am a model ready to help
```

This is an illustrative example of the generation process, not a guaranteed output from an untrained model.

### 1.1 Autoregressive generation

**Meaning:** Autoregressive generation means that each new output token becomes part of the input context for the next generation step.

**Real example:** After the model predicts `a` from `Hello I am`, the next model call receives `Hello I am a`.

**How it works:** The model predicts one token at a time. The selected token ID is concatenated to the existing token IDs. The updated sequence is passed through the model again.

**Why it matters:** This feedback loop allows a model to generate sequences of variable length even though each prediction operation produces only one next token per sequence.

<CodeBlock language="mermaid" editable>
flowchart TD
    A[Initial prompt token IDs] --> B[GPT model forward pass]
    B --> C[Logits for every input position]
    C --> D[Select logits at final position]
    D --> E[Convert scores to probabilities]
    E --> F[Choose next token ID]
    F --> G[Append token ID to current sequence]
    G --> H{Reached max_new_tokens?}
    H -- No --> B
    H -- Yes --> I[Return prompt plus generated token IDs]
</CodeBlock>

The loop stops after the requested number of new tokens has been generated. The requested generation count is separate from the original prompt length.

### 1.2 Context length

**Context length** is the maximum number of previous tokens the model can consider in one forward pass.

For the GPT-2 Small configuration discussed here:

- Context length: `1024` tokens.
- Vocabulary size: `50257` token IDs.
- Embedding dimension: `768`.

The context length is measured in tokens, not necessarily words. GPT-2 uses byte-pair encoding, so a single word can be represented by one token or several tokens.

Suppose the current sequence contains 1,100 tokens, but the model's context length is 1,024. The model must receive only the most recent 1,024 tokens for its next prediction.

```python
idx_cond = idx[:, -context_size:]
```

This indexing keeps every batch row and selects only the final `context_size` token IDs from that row.

| Tensor before cropping | Context length | Tensor after cropping |
|---|---:|---|
| `(2, 8)` | `5` | `(2, 5)` |
| `(1, 1100)` | `1024` | `(1, 1024)` |
| `(3, 12)` | `1024` | `(3, 12)` |

When the sequence is shorter than the context length, Python slicing simply returns the available tokens. No padding is required by this cropping operation.

---

## 2. From GPT Logits to the Next Token

The GPT model returns a three-dimensional logits tensor. The generation function turns the relevant part of that tensor into a token ID.

The five main operations are:

1. Run the GPT model on the current context.
2. Extract the logits for the final token position.
3. Apply softmax to obtain a probability distribution.
4. Select the token ID with the largest probability.
5. Append that token ID to the input sequence.

### 2.1 The logits tensor

For a GPT model, the output shape is:

$$
(B, T, V)
$$

where:

- $B$ = batch size.
- $T$ = number of input tokens in the current context.
- $V$ = vocabulary size.

For GPT-2 Small, $V = 50{,}257$.

For example, if the batch has two sequences and each sequence contains four tokens, the logits shape is:

$$
(2, 4, 50257)
$$

Each token position receives a vector containing one score for every token in the vocabulary. These scores are called **logits**.

Logits are raw, unnormalized scores. They are not probabilities because they can be negative, positive, and do not have to sum to one.

### 2.2 Why only the final time step is used

The logits tensor contains predictions for every input position. For next-token generation, the prediction needed is the one after the final token in the current context.

For a tensor with shape `(B, T, V)`:

```python
logits = logits[:, -1, :]
```

This means:

- `:` selects every batch item.
- `-1` selects the final token position.
- `:` selects every vocabulary score.

The resulting shape is:

$$
(B, V)
$$

For example:

```text
Before: (2, 4, 50257)
After:  (2, 50257)
```

Now each batch item has exactly one vocabulary-sized vector: the scores for its next token.

### 2.3 Softmax converts logits into probabilities

Softmax converts a vector of logits into a probability distribution. Each value becomes non-negative, and the probabilities in each row sum to one, apart from small floating-point rounding differences.

For logits $z_i$, softmax is:

$$
P(x_i) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}
$$

In PyTorch:

```python
probs = torch.softmax(logits, dim=-1)
```

`dim=-1` means that softmax operates along the final dimension, which is the vocabulary dimension.

If the logits shape is `(B, V)`, the probability tensor also has shape `(B, V)`.

For each batch row:

$$
\sum_{i=1}^{V} P(x_i) = 1
$$

The values can now be interpreted as the model's probability distribution over possible next tokens.

### 2.4 Greedy selection with argmax

The transcript's simple generation method uses **greedy decoding**: choose the token with the highest probability.

```python
idx_next = torch.argmax(probs, dim=-1, keepdim=True)
```

The output shape is `(B, 1)` because `keepdim=True` keeps the final dimension.

For each batch row, `argmax` returns the index of the largest probability. Since vocabulary indices are token IDs, the returned index is the next token ID.

Example with a tiny illustrative vocabulary:

| Token ID | Token | Probability |
|---:|---|---:|
| 0 | `the` | 0.10 |
| 1 | `model` | 0.25 |
| 2 | `cat` | 0.05 |
| 3 | `is` | 0.60 |

`argmax` selects token ID `3`, corresponding to `is`.

Greedy decoding always chooses the highest-scoring token at each step. It does not explore lower-probability alternatives.

### 2.5 Append the selected token

The selected token ID must be added to the existing sequence so that it can be used as context for the next prediction.

```python
idx = torch.cat((idx, idx_next), dim=1)
```

For token IDs, the sequence dimension is dimension `1`:

```text
Current idx: (B, T)
Next token:  (B, 1)
Updated idx: (B, T + 1)
```

Both tensors must have the same batch size so that they can be concatenated along dimension `1`.

---

## 3. Tensor Shape Walkthrough

Consider two input sequences, each with four tokens:

```text
idx shape = (2, 4)
```

The GPT model returns one vocabulary-sized logits vector for every token position:

```text
logits shape = (2, 4, 50257)
```

The generation function then extracts the final time step from each sequence:

```text
logits[:, -1, :] shape = (2, 50257)
```

Softmax does not change the shape:

```text
probs shape = (2, 50257)
```

Greedy selection with `keepdim=True` returns one token ID per sequence:

```text
idx_next shape = (2, 1)
```

Concatenation adds one token to each sequence:

```text
updated idx shape = (2, 5)
```

The complete shape flow is:

| Stage | Operation | Shape |
|---|---|---|
| Input | Current token IDs | `(B, T)` |
| Context crop | Keep latest context tokens | `(B, T')` |
| GPT forward | Predict scores at every position | `(B, T', V)` |
| Final-position selection | `logits[:, -1, :]` | `(B, V)` |
| Softmax | `softmax(..., dim=-1)` | `(B, V)` |
| Token selection | `argmax(..., keepdim=True)` | `(B, 1)` |
| Append | `torch.cat(..., dim=1)` | `(B, T + 1)` |

Here, $T'$ is at most the configured context length.

<CodeBlock language="mermaid" editable>
flowchart TD
    A[Token IDs: B × T] --> B[Crop to context: B × T']
    B --> C[GPT model]
    C --> D[Logits: B × T' × V]
    D --> E[Take final position]
    E --> F[Scores: B × V]
    F --> G[Softmax]
    G --> H[Probabilities: B × V]
    H --> I[Argmax]
    I --> J[Next token IDs: B × 1]
    J --> K[Concatenate along token dimension]
    K --> L[Updated token IDs: B × (T + 1)]
</CodeBlock>

The batch dimension is preserved throughout. Each batch row gets its own next-token prediction.

---

## 4. Implementing the Generation Function in PyTorch

### 4.1 Function implementation

The following implementation accepts:

- `model`: a GPT model whose forward method returns logits shaped `(B, T, V)`.
- `idx`: input token IDs shaped `(B, T)`.
- `max_new_tokens`: how many new tokens to generate.
- `context_size`: the maximum number of tokens to pass to the model on each iteration.

```python
import torch


def generate_text_simple(
    model: torch.nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
) -> torch.Tensor:
    """Generate tokens greedily and return prompt + generated token IDs."""

    if idx.ndim != 2:
        raise ValueError("idx must have shape (batch_size, sequence_length).")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")
    if context_size <= 0:
        raise ValueError("context_size must be greater than zero.")

    for _ in range(max_new_tokens):
        # Keep only the most recent tokens supported by the model.
        idx_cond = idx[:, -context_size:]

        # The GPT model returns logits with shape (B, T, V).
        logits = model(idx_cond)

        # Keep the vocabulary scores for the final time step.
        logits = logits[:, -1, :]

        # Convert the final-step logits into probabilities.
        probs = torch.softmax(logits, dim=-1)

        # Greedy decoding: choose the highest-probability token.
        idx_next = torch.argmax(probs, dim=-1, keepdim=True)

        # Append the selected token to every sequence in the batch.
        idx = torch.cat((idx, idx_next), dim=1)

    return idx
```

### 4.2 Understanding each line

**1. The loop controls the number of generated tokens.**

`for _ in range(max_new_tokens):`

The loop runs once for every requested new token. If `max_new_tokens=6`, six tokens are appended to each batch sequence.

**2. Crop the context before each model call.**

```python
idx_cond = idx[:, -context_size:]
```

The complete generated sequence may become longer than the model's context window. Cropping ensures that the model receives no more than `context_size` tokens.

**3. Run the GPT model.**

```python
logits = model(idx_cond)
```

The model processes the current context and returns vocabulary scores for every position. It is assumed that the GPT model's `forward()` method returns logits rather than probabilities.

**4. Select the final time step.**

```python
logits = logits[:, -1, :]
```

Only the final position predicts the token that should be appended next. Earlier positions predict tokens that are already part of the context.

**5. Convert scores to probabilities.**

```python
probs = torch.softmax(logits, dim=-1)
```

Softmax normalizes each vocabulary vector into a probability distribution.

**6. Select the highest-probability token.**

```python
idx_next = torch.argmax(probs, dim=-1, keepdim=True)
```

This is greedy decoding. `keepdim=True` gives the next-token tensor a shape of `(B, 1)`, which is compatible with concatenation.

**7. Append the new token.**

```python
idx = torch.cat((idx, idx_next), dim=1)
```

The new token becomes part of the context for the next loop iteration.

**8. Return the complete token sequence.**

`return idx`

The function returns both the original prompt token IDs and the newly generated token IDs.

### 4.3 Why the softmax step can be skipped for greedy decoding

Softmax preserves the ordering of values. Therefore, the index of the largest logit is also the index of the largest softmax probability.

$$
\operatorname{argmax}(z) = \operatorname{argmax}(\operatorname{softmax}(z))
$$

So, in greedy decoding, this:

```python
probs = torch.softmax(logits, dim=-1)
idx_next = torch.argmax(probs, dim=-1, keepdim=True)
```

can be simplified to:

```python
idx_next = torch.argmax(logits, dim=-1, keepdim=True)
```

The selected token ID will be identical, assuming the same finite logits. The softmax version is still useful for understanding the probability distribution and for later sampling methods that need probabilities.

---

## 5. Tokenizer and End-to-End Usage

GPT-2 uses byte-pair encoding (BPE). The text must be converted into token IDs before it can be passed to the model. After generation, token IDs are decoded back into text.

The example below assumes that a compatible GPT model instance named `model` and its configuration already exist.

```python
import torch
import tiktoken

# Load the GPT-2 tokenizer.
encoding = tiktoken.get_encoding("gpt2")

# Convert the prompt text into token IDs.
start_context = "Hello I am"
encoded = encoding.encode(start_context)

# Add a batch dimension: (number_of_tokens,) -> (1, number_of_tokens).
encoded_tensor = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)

# Switch modules such as Dropout to evaluation behaviour.
model.eval()

# Generate six new tokens using the model's context length.
with torch.no_grad():
    generated_ids = generate_text_simple(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=6,
        context_size=1024,
    )

# Convert the one-dimensional token ID sequence back into text.
output_text = encoding.decode(generated_ids.squeeze(0).tolist())
print(output_text)
```

**How the example works:**

- `tiktoken.get_encoding("gpt2")` loads the GPT-2 tokenizer vocabulary and encoding rules.
- `encoding.encode()` converts the prompt into integer token IDs.
- `torch.tensor(..., dtype=torch.long)` creates the integer tensor expected by an embedding layer.
- `.unsqueeze(0)` adds a batch dimension because GPT models normally receive `(batch_size, sequence_length)` token IDs.
- `model.eval()` changes the behaviour of modules such as Dropout for inference.
- `torch.no_grad()` prevents autograd from storing intermediate information for gradient calculation, reducing inference memory use.
- `generate_text_simple()` returns the original prompt IDs followed by the generated IDs.
- `squeeze(0)` removes the batch dimension for a single example, and `encoding.decode()` converts token IDs back to text.

The full GPT-2 Small configuration used in the model architecture is listed below for reference. The `model` variable must be an instance of a GPT model built with a compatible configuration and vocabulary.

---

## 6. GPT-2 Small Configuration Reference

| Configuration key | Value | Meaning |
|---|---:|---|
| `vocab_size` | `50257` | Number of token IDs in the vocabulary |
| `context_length` | `1024` | Maximum context tokens per model call |
| `emb_dim` | `768` | Embedding dimension for each token |
| `n_heads` | `12` | Number of attention heads per Transformer block |
| `n_layers` | `12` | Number of stacked Transformer blocks |
| `drop_rate` | `0.1` | Dropout probability used in the architecture |
| `qkv_bias` | `False` | Whether Q, K, and V projections use bias terms |

A matching configuration dictionary can be written as:

```python
GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}
```

The generation function does not need every configuration field. It needs the model and the context length. The other values are used when constructing the GPT architecture.

---

## 7. Evaluation Mode and Inference

Two separate PyTorch mechanisms are used in the example:

### `model.eval()`

This switches modules that have different training and evaluation behaviour into evaluation mode. A major example in this architecture is Dropout:

- During training, Dropout randomly zeroes selected activations.
- During evaluation, Dropout is disabled.

**Important clarification:** LayerNorm is not turned off by `model.eval()`. LayerNorm uses the current input to compute its normalization in both training and evaluation modes. The evaluation-mode change matters for modules such as Dropout, not for disabling all normalization operations.

### `torch.no_grad()`

This disables gradient recording for operations inside its scope. Text generation is inference, so gradients are not needed. Disabling gradient recording reduces memory use and avoids building a computation graph that will not be used.

A typical inference pattern is:

```python
model.eval()

with torch.no_grad():
    generated_ids = generate_text_simple(
        model,
        encoded_tensor,
        max_new_tokens=6,
        context_size=1024,
    )
```

These two mechanisms serve different purposes: `eval()` selects evaluation behaviour for applicable modules, while `no_grad()` disables gradient tracking.

---

## 8. Practical Behaviour and Limitations

### 8.1 The output may be random before training

The architecture can be complete even when its weights are still randomly initialized. In that case, it can produce token IDs and decoded text, but the text is not expected to be coherent or useful.

Meaningful generation requires trained parameters, such as pretrained GPT-2 weights or weights learned through pretraining.

### 8.2 Greedy decoding is not creative sampling

The simple generation function always chooses the highest-probability token. It is called greedy decoding.

This is easy to understand and implement, but it can produce repetitive or predictable output. More advanced generation methods can sample from a probability distribution rather than always selecting its maximum. Those methods require additional controls and are outside this implementation.

### 8.3 Softmax is useful even when argmax does not need it

Softmax is mathematically unnecessary when the only operation is greedy `argmax`, because it does not change which value is largest. However, probabilities are needed for sampling strategies that choose among multiple possible tokens.

### 8.4 The simple loop recomputes the context

At each generation step, the code runs the model on the current cropped context again. This is straightforward but can repeat computation for tokens that were already processed in the previous iteration. More optimized generation systems can use a key/value cache, but that is not part of this simple method.

### 8.5 Context cropping does not delete the returned history

The model input is cropped for each forward pass, but the `idx` tensor itself keeps the prompt and all generated tokens. Therefore, the returned sequence can be longer than `context_size`, even though each individual model call uses no more than the allowed context length.

---

## 9. Common Mistakes

| Mistake | Why it is a problem | Correct approach |
|---|---|---|
| Passing text directly to the GPT model | The model expects integer token IDs | Encode text with the matching tokenizer |
| Forgetting the batch dimension | The model expects `(B, T)` input IDs | Use `.unsqueeze(0)` for one prompt |
| Using an integer tensor with the wrong dtype | Embedding layers expect integer indices, commonly `torch.long` | Create IDs with `dtype=torch.long` |
| Taking `logits[:, -1]` without checking dimensions | This selects the last token dimension but can obscure the vocabulary axis | Use `logits[:, -1, :]` for shape `(B, V)` |
| Applying softmax on the wrong dimension | Values across the vocabulary would not form the intended distribution | Use `dim=-1` |
| Omitting `keepdim=True` before concatenation | The next-token tensor may have shape `(B,)` instead of `(B, 1)` | Use `keepdim=True` or add a dimension explicitly |
| Concatenating on `dim=0` | This appends along the batch axis, not the sequence axis | Use `dim=1` for `(B, T)` token IDs |
| Sending more than the context limit | The position/context dimensions can exceed the model's configured capacity | Crop to the latest `context_size` tokens |
| Expecting fluent text from random weights | A correct architecture does not mean its parameters are trained | Load pretrained weights or train the model |
| Assuming `model.eval()` disables LayerNorm | LayerNorm continues normalizing in evaluation mode | Remember that `eval()` changes only modules with train/eval-specific behaviour |

---

## 10. Key Takeaways

1. GPT-style generation is autoregressive: predict one token, append it, and repeat.
2. The GPT forward pass returns logits shaped `(B, T, V)`.
3. For the next token, use the final position: `logits[:, -1, :]`.
4. Softmax converts vocabulary logits into probabilities.
5. `argmax` selects the most likely token in greedy decoding.
6. `torch.cat(..., dim=1)` appends the new token to each sequence.
7. Crop the model input to the latest context window before each forward pass.
8. The returned token sequence includes both the prompt and the generated tokens.
9. An untrained model can run the generation loop but will generally produce meaningless text.
10. The simple function uses greedy decoding and recomputes the context on each step.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| Autoregressive generation | Producing one token at a time and feeding each generated token back into the next input |
| Token ID | Integer index representing a token in the tokenizer vocabulary |
| Context length | Maximum number of tokens supplied to a model in one forward pass |
| Logits | Raw, unnormalized scores assigned to vocabulary tokens |
| Softmax | Function that converts logits into a probability distribution |
| Argmax | Operation that returns the index of the largest value |
| Greedy decoding | Selecting the highest-probability token at each generation step |
| Batch | A group of input sequences processed together |
| Time step | One token position in the input sequence |
| BPE | Byte-pair encoding, a subword tokenization method used by GPT-2 |
| Evaluation mode | Model mode that changes the behaviour of modules such as Dropout for inference |
| Gradient tracking | Recording operations so gradients can be calculated during backpropagation |

---

## References

- Source: **Coding GPT-2 to Predict the Next Token** — https://2outube.com/watch?v=F1Sm7z2R96w
- PyTorch `torch.softmax`: https://pytorch.org/docs/stable/generated/torch.softmax.html
- PyTorch `torch.argmax`: https://pytorch.org/docs/stable/generated/torch.argmax.html
- PyTorch `torch.cat`: https://pytorch.org/docs/stable/generated/torch.cat.html
- PyTorch `torch.no_grad`: https://pytorch.org/docs/stable/generated/torch.no_grad.html
- tiktoken: https://github.com/openai/tiktoken
