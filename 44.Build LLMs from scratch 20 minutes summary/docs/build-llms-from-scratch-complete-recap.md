# Build LLMs from Scratch — Complete Recap

## Overview

This guide consolidates the complete workflow described in the source summary: preparing text, constructing the Transformer-based language model, pre-training it for next-token prediction, loading pre-trained GPT-2 weights, fine-tuning for specific tasks, and evaluating the resulting models.

The central learning goal is to understand how an LLM works internally—not only how to call an existing model API.

> **The complete workflow:** prepare text and embeddings → process context with attention and Transformer blocks → predict the next token → calculate loss and update parameters → adapt the model through fine-tuning → evaluate its behaviour.

## Table of Contents

- [1. The Three-Stage Workflow](#1-the-three-stage-workflow)
  - [Stage 1 Build the Foundation](#stage-1-build-the-foundation)
  - [Stage 2 Pre-train the Language Model](#stage-2-pre-train-the-language-model)
  - [Stage 3 Fine-tune and Evaluate](#stage-3-fine-tune-and-evaluate)
- [2. Stage 1: Data Preparation and Input Embeddings](#2-stage-1-data-preparation-and-input-embeddings)
  - [From Text to Token IDs](#from-text-to-token-ids)
  - [Token Embeddings](#token-embeddings)
  - [Positional Embeddings](#positional-embeddings)
  - [Input Embeddings](#input-embeddings)
- [3. Attention: From Input Vectors to Context Vectors](#3-attention-from-input-vectors-to-context-vectors)
  - [Why Attention Is Needed](#why-attention-is-needed)
  - [Query, Key, and Value](#query-key-and-value)
  - [Scaled Dot-Product Attention](#scaled-dot-product-attention)
  - [Causal Masking](#causal-masking)
  - [Multi-Head Attention](#multi-head-attention)
- [4. Stage 1: Transformer Architecture](#4-stage-1-transformer-architecture)
  - [High-Level Flow](#high-level-flow)
  - [Inside a Transformer Block](#inside-a-transformer-block)
  - [Logits and Next-Token Prediction](#logits-and-next-token-prediction)
- [5. Stage 2: Pre-training](#5-stage-2-pre-training)
  - [Forward Pass and Next-Token Loss](#forward-pass-and-next-token-loss)
  - [Backpropagation and Trainable Parameters](#backpropagation-and-trainable-parameters)
  - [Optimizer and Parameter Updates](#optimizer-and-parameter-updates)
  - [Small-Scale Experiments Versus Full-Scale Pre-training](#small-scale-experiments-versus-full-scale-pre-training)
  - [Loading Pre-trained GPT-2 Weights](#loading-pre-trained-gpt-2-weights)
- [6. Stage 3: Fine-tuning](#6-stage-3-fine-tuning)
  - [Classification Fine-tuning](#classification-fine-tuning)
  - [Instruction Fine-tuning](#instruction-fine-tuning)
- [7. Evaluating an LLM](#7-evaluating-an-llm)
  - [MMLU Benchmark](#mmlu-benchmark)
  - [Human Evaluation](#human-evaluation)
  - [LLM-as-a-Judge](#llm-as-a-judge)
  - [Limits of Evaluation](#limits-of-evaluation)
- [8. Projects Built in the Workflow](#8-projects-built-in-the-workflow)
- [9. Recommended Next Steps](#9-recommended-next-steps)
- [10. Important Clarifications](#10-important-clarifications)
- [11. Key Takeaways](#11-key-takeaways)
- [12. Glossary](#12-glossary)
- [References](#references)

---

## 1. The Three-Stage Workflow

The source organizes the work into three stages. The house-building analogy is useful: first establish the foundation, then train the model, and finally adapt it for specific tasks.

| Stage | Main purpose | Main topics | Outcome |
|---|---|---|---|
| **1. Foundation** | Understand and implement the model's components | Data preparation, tokenisation, embeddings, attention, Transformer architecture | A working model architecture that produces next-token logits |
| **2. Pre-training** | Teach the model to predict the next token | Loss calculation, forward pass, backpropagation, optimizers, loading GPT-2 weights | A language model with learned parameters, or a locally runnable model using pre-trained weights |
| **3. Fine-tuning and evaluation** | Adapt and assess the model for particular tasks | Classification fine-tuning, instruction fine-tuning, evaluation | A task-specific classifier and an instruction-following assistant |

### Stage 1 Build the Foundation

The first stage answers:

- How is text converted into numerical data?
- How can a model represent token meaning and token position?
- How does a token use information from surrounding tokens?
- How are attention and feed-forward layers arranged inside a Transformer?
- How does the architecture produce scores for the next token?

### Stage 2 Pre-train the Language Model

The second stage answers:

- How do we compare the model's next-token prediction with the correct next token?
- How do we calculate gradients for the model's parameters?
- How do we update those parameters with an optimizer?
- How can we load an existing GPT-2 checkpoint into the implemented architecture?

### Stage 3 Fine-tune and Evaluate

The third stage answers:

- Why is general next-token training not always enough for a specific task?
- How can a language model be adapted for classification?
- How can it learn to follow instructions?
- How can we measure whether its outputs are useful?

---

## 2. Stage 1: Data Preparation and Input Embeddings

An LLM does not directly process raw text as words. Text must be converted into a numerical representation that the neural network can process.

The pipeline described in the source is:

```text
Documents
   ↓
Text / sentences
   ↓
Tokens
   ↓
Token IDs
   ↓
Token embeddings
   +
Positional embeddings
   ↓
Input embeddings
   ↓
Transformer
```

### From Text to Token IDs

**Meaning:** Tokenisation divides text into units called tokens. A token may be a whole word, part of a word, punctuation, or another unit defined by the tokenizer.

**Real example:** The sentence:

```text
The model learns language.
```

might be split into token pieces such as `The`, ` model`, ` learns`, ` language`, and `.`. The exact pieces depend on the tokenizer.

**How it works:** The tokenizer maps each token to an integer ID from its vocabulary. The model receives these IDs rather than the original character strings.

**Why it matters:** Neural network operations use numbers. Token IDs provide the numerical input from which the model looks up learned vector representations.

### Token Embeddings

A token ID is an index, not a meaningful vector by itself. An embedding table maps each token ID to a trainable vector.

For a vocabulary containing $V$ tokens and an embedding dimension $d_{model}$, the embedding table can be represented as:

$$
E_{token} \in \mathbb{R}^{V \times d_{model}}
$$

Looking up a token ID selects one row from this table.

The source gives GPT-2's embedding dimension as **768** in the model configuration being discussed. This is the hidden/embedding width of the GPT-2 configuration used in that example, not a universal dimension for every GPT-2 variant or every LLM.

### Positional Embeddings

**Problem:** Token embeddings represent token identities, but the model also needs information about where tokens occur in the sequence.

Consider these sentences:

```text
The dog chased the cat.
The cat chased the dog.
```

They contain similar words, but the word order changes the meaning.

**How it works:** A positional embedding provides a vector associated with a token's position. The model combines this position information with the corresponding token embedding.

### Input Embeddings

The combination gives the vectors passed to the Transformer:

$$
X = E_{token} + E_{position}
$$

Here, the addition is element-wise: the token and positional vectors must have compatible dimensions.

**Remember the distinction:**

- **Token ID:** an integer that identifies a vocabulary item.
- **Token embedding:** the learned vector for that token ID.
- **Positional embedding:** a vector that represents sequence position.
- **Input embedding:** the combined representation supplied to the Transformer.

---

## 3. Attention: From Input Vectors to Context Vectors

### Why Attention Is Needed

A token's meaning often depends on the other tokens around it. A standalone token embedding does not yet express the token's relationship to the current sequence.

For example:

```text
The animal did not cross the road because it was tired.
```

To interpret `it`, the model benefits from information about other tokens in the sentence. Attention allows the representation at one position to incorporate information from other positions.

The source describes the goal of attention as converting input embedding vectors into **context vectors**. A context vector contains information gathered from relevant tokens in the sequence.

### Query, Key, and Value

For an input representation matrix $X$, trainable projection matrices produce queries, keys, and values:

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

A useful intuition is:

- **Query:** what information this position is looking for.
- **Key:** what information each position offers for matching.
- **Value:** the information that can be passed onward if a position receives attention.

These are learned projections. Query, key, and value are not three separate token types; they are three representations computed from the input vectors.

### Scaled Dot-Product Attention

The model compares queries with keys to calculate compatibility scores:

$$
S = QK^T
$$

The scores are scaled by the square root of the key dimension $d_k$:

$$
S_{scaled} = \frac{QK^T}{\sqrt{d_k}}
$$

Scaling helps control the magnitude of the scores before applying softmax.

Softmax converts each row of scores into attention weights:

$$
A = \operatorname{softmax}(S_{scaled})
$$

The attention weights are then used to combine the value vectors:

$$
C = AV
$$

Here, $C$ represents the resulting context-vector matrix for one attention head, before any output projection used by the full multi-head module.

### Causal Masking

A decoder-only language model is trained to predict the next token. During training, the representation at a position must not use future tokens that would not be available when generating text.

A **causal mask** prevents a position from attending to later positions. In a causal attention matrix, a token can use its own position and earlier positions, but not future positions.

Conceptually:

```text
Token 1 can attend to:  1
Token 2 can attend to:  1, 2
Token 3 can attend to:  1, 2, 3
Token 4 can attend to:  1, 2, 3, 4
```

The mask is applied to attention scores before softmax so that forbidden positions receive zero attention probability after softmax.

### Multi-Head Attention

One attention head learns one set of query, key, and value projections. Multi-head attention runs several attention heads so the model can learn different relationships in parallel.

At a high level:

```text
Input embeddings
       ↓
 ┌─────┼─────┐
Head 1 Head 2 ... Head N
 └─────┼─────┘
       ↓
Combine head outputs
       ↓
Output projection
       ↓
Multi-head attention output
```

The head outputs are combined—typically concatenated and passed through an output projection. The goal is to let different heads learn different types of dependencies rather than forcing all relationships into one attention operation.

**Key distinction:** Attention is the mechanism that computes contextual information. Multi-head attention is the use of multiple attention heads within the Transformer architecture.

---

## 4. Stage 1: Transformer Architecture

### High-Level Flow

The source's architecture overview can be represented as:

```text
Input token IDs
      ↓
Token embedding layer
      +
Positional embedding layer
      ↓
Input embeddings
      ↓
Embedding dropout
      ↓
Repeated Transformer blocks
      ↓
Final layer normalization
      ↓
Output / language-model head
      ↓
Logits over the vocabulary
      ↓
Next-token prediction
```

### Inside a Transformer Block

The source identifies these major components inside a block:

1. Layer normalization.
2. Multi-head masked self-attention.
3. Dropout and a shortcut (residual) connection.
4. Another layer normalization.
5. A feed-forward neural network.
6. Dropout and another shortcut connection.

A simplified view is:

```text
Block input
    ↓
Layer normalization
    ↓
Masked multi-head self-attention
    ↓
Dropout
    ↓
Add shortcut / residual input
    ↓
Layer normalization
    ↓
Feed-forward network
    ↓
Dropout
    ↓
Add shortcut / residual input
    ↓
Block output
```

**What each component contributes:**

| Component | Main role |
|---|---|
| Layer normalization | Normalizes hidden representations to support stable model computation and training |
| Masked multi-head self-attention | Mixes information from permitted earlier positions using multiple attention heads |
| Feed-forward network | Applies learned transformations to each position's representation |
| Dropout | Regularization used during training; randomly drops selected activations according to its configuration |
| Shortcut / residual connection | Adds an earlier representation to a sublayer's output, supporting information flow through deep networks |

A complete model stacks multiple Transformer blocks. The source uses GPT-2 with **12 Transformer blocks** as its illustrative example. GPT-2 is a family with multiple model sizes, so the number of blocks depends on the specific variant.

### Logits and Next-Token Prediction

After the final Transformer representation is produced, the language-model head maps it to a score for every token in the vocabulary.

These raw scores are called **logits**.

For a vocabulary of size $V$, the logits at one sequence position have $V$ values. A probability distribution can be obtained by applying softmax:

$$
P(token_i \mid context) = \operatorname{softmax}(logits)_i
$$

The model can then select or sample a next token from this distribution. The source's central task throughout this workflow is next-token prediction.

---

## 5. Stage 2: Pre-training

Pre-training teaches the model to predict the next token from preceding context. It adjusts the model's trainable parameters to reduce prediction error over the training data.

### Forward Pass and Next-Token Loss

The forward pass sends a batch of token sequences through the model and obtains logits. During training, the model's predictions are compared with the correct next tokens.

For example:

```text
Input:   The cat sat on the
Target:  cat   sat on  the mat
```

The target at each position is the token that follows the corresponding input position. Implementations commonly shift the input and target sequences so that each input position is trained against the next token.

For next-token classification, cross-entropy loss compares the target token IDs with the model's raw logits. The loss becomes smaller when the model assigns greater probability to the correct next token.

A conceptual expression for a single target position is:

$$
L = -\log P(y \mid context)
$$

The training loss aggregates this quantity over the relevant target positions and examples.

### Backpropagation and Trainable Parameters

After computing the loss, backpropagation calculates gradients: partial derivatives of the loss with respect to the trainable parameters.

The source highlights trainable parameters in several parts of the model:

- Token embedding table.
- Positional embedding table.
- Query, key, and value projection matrices.
- Layer-normalization scale and shift parameters.
- Feed-forward network weights and biases.
- Attention output-projection parameters.
- Final normalization and output-layer parameters.

Because these components are repeated across Transformer blocks, the complete model can contain a very large number of trainable parameters.

### Optimizer and Parameter Updates

A simple gradient-descent update is:

$$
W_{new} = W_{old} - \alpha \frac{\partial L}{\partial W}
$$

Where:

- $W$ is a trainable parameter.
- $L$ is the loss.
- $\alpha$ is the learning rate.
- $\frac{\partial L}{\partial W}$ is the gradient of the loss with respect to that parameter.

The source notes that practical training commonly uses more sophisticated optimizers, mentioning Adam and weight decay (as in AdamW-style training), rather than only vanilla gradient descent.

The conceptual training loop is:

```text
Get a batch of token IDs
        ↓
Forward pass
        ↓
Calculate next-token loss
        ↓
Backpropagation
        ↓
Optimizer updates parameters
        ↓
Repeat for more batches and epochs
```

### Small-Scale Experiments Versus Full-Scale Pre-training

The source distinguishes between:

- **Small-scale learning experiments:** train on a small dataset using a local system to understand the complete training pipeline.
- **Full-scale pre-training:** train large models on enormous collections of text, requiring substantial computing resources and cost.

The purpose of a local experiment is to understand the mechanics: forward pass, loss, backward pass, optimizer updates, and how loss changes during training. It does not reproduce the data scale, compute, or capabilities of a production-scale model.

The source gives an estimate of more than **$1 million** for large-scale pre-training. Treat this as an illustrative statement from the source, not a universal price: actual training cost depends on model size, dataset, hardware, training duration, and infrastructure.

### Loading Pre-trained GPT-2 Weights

After implementing the model architecture, the workflow loads pre-trained GPT-2 weights into the corresponding model structure.

This is an important distinction:

- **Implementing from scratch** means constructing the architecture and learning how its components work.
- **Training from random initialization** means learning all model weights without starting from a pre-trained checkpoint.
- **Loading pre-trained weights** means initializing the implemented architecture with parameters learned previously by another training run.

The source describes loading GPT-2 weights and using the resulting model to predict the next token from an input sentence. This demonstrates how a hand-implemented architecture can use an existing checkpoint when its structure and parameter shapes are compatible.

---

## 6. Stage 3: Fine-tuning

Pre-training gives a language model a general next-token prediction objective. Fine-tuning adapts the model to a more specific dataset or task.

The source covers two types of fine-tuning.

### Classification Fine-tuning

The project described is an email spam classifier.

**Task:** Given an email, predict whether it is spam or not spam.

```text
Email text
    ↓
Fine-tuned language-model classifier
    ↓
Class label
    ↓
Spam / Not spam
```

The task is different from ordinary text generation: the required output is a class decision rather than an open-ended continuation.

### Instruction Fine-tuning

The second project adapts a language model to follow instructions using instruction, optional input, and desired output examples.

The source's example is:

| Field | Content |
|---|---|
| Instruction | Convert the active sentence to passive voice. |
| Input | The chef cooks the meal every day. |
| Desired output | The meal is cooked every day by the chef. |

The training data teaches the model the relationship between an instruction, its input, and an appropriate response.

A simplified data representation is:

```text
Instruction + optional input
            ↓
     Model prompt
            ↓
     Model response
            ↓
Compare response tokens with desired output tokens
            ↓
      Fine-tuning loss
```

The source presents the instruction-following assistant as a project implemented using the architecture developed in the workflow. The phrase “from scratch” here describes building the implementation and training pipeline; it should not be interpreted as proof that every fine-tuning experiment began with randomly initialized weights. The same summary also describes loading pre-trained GPT-2 weights.

---

## 7. Evaluating an LLM

A model's training loss is useful, but it does not by itself establish that the model produces correct, helpful, or appropriate responses. The source discusses three evaluation approaches.

### MMLU Benchmark

MMLU stands for **Massive Multitask Language Understanding**. The source describes it as a benchmark with 57 subject areas used to assess language-model performance across a range of knowledge and reasoning tasks.

It provides a benchmark-based evaluation rather than relying only on examples selected by the model developer.

### Human Evaluation

Humans compare and rate model responses. This is useful when quality involves aspects that may be difficult to capture with one numerical metric, such as relevance, clarity, or whether an answer follows the instruction.

Human ratings can still vary between evaluators, so the evaluation criteria should be clear.

### LLM-as-a-Judge

The workflow also demonstrates using a stronger language model to score another model's response.

The source describes this process:

1. Provide the expected or reference answer.
2. Provide the model's generated response.
3. Ask a judge model to compare them.
4. Ask the judge to return a score, in the example out of 100.

The judge model used in the example is **Llama 3 8B Instruct**, accessed through **Ollama**.

This approach can make evaluation easier to repeat across many examples, but the judge's score is still an estimate—not an objective guarantee of correctness.

### Limits of Evaluation

Use multiple evaluation methods where possible. Each method answers a different question:

| Method | What it helps assess | Important limitation |
|---|---|---|
| Benchmark such as MMLU | Performance on a defined set of tasks | A benchmark cannot represent every real-world use case |
| Human evaluation | Perceived quality and usefulness | Ratings can vary between people |
| LLM-as-a-judge | Scalable comparison against criteria or a reference | The judge can make mistakes or prefer certain response styles |

A strong evaluation process should inspect the actual task requirements and examples, not rely on one score alone.

---

## 8. Projects Built in the Workflow

The source summarizes three outcomes:

| Project | Model behaviour | Main learning objective |
|---|---|---|
| Next-token prediction language model | Predicts the next token from context | Understand the LLM architecture and pre-training loop |
| Email spam classifier | Classifies an email as spam or not spam | Adapt a language model to a classification task |
| Instruction-following assistant | Produces an answer based on an instruction and optional input | Adapt a language model to follow instructions |

Together, these projects connect the major steps: data processing, architecture, next-token training, checkpoint loading, fine-tuning, and evaluation.

---

## 9. Recommended Next Steps

The source recommends moving from implementation to experimentation and fundamental research. The key idea is to modify the building blocks and observe the effects instead of treating the architecture as fixed.

### Experiment with the Architecture

- Reduce or increase the number of Transformer blocks.
- Explore smaller language models.
- Change model hyperparameters and compare the results.

### Experiment with Training

- Compare different optimizers.
- Change the learning rate.
- Explore the effect of different training settings.

### Experiment with Evaluation

- Compare different evaluation strategies.
- Inspect where the model succeeds and fails.
- Compare training behaviour with actual generated responses.

### Keep Experiments Controlled

Change one major factor at a time when possible. Keep the dataset, evaluation examples, and other settings fixed so that the effect of a change is easier to interpret.

For each experiment, record:

| Item | What to record |
|---|---|
| Hypothesis | What you expect the change to affect |
| Configuration | Model size, number of blocks, optimizer, learning rate, and other settings |
| Training | Loss and relevant training observations |
| Evaluation | Results on the same held-out examples or benchmark |
| Conclusion | What changed, what did not, and what remains uncertain |

The goal is not merely to make a model bigger or to reduce training loss. It is to understand why a design or training change affects model behaviour.

---

## 10. Important Clarifications

These points help preserve the intended meaning of the quick recap without treating every spoken shorthand as a precise implementation specification.

1. **GPT-2 does not always mean 12 Transformer blocks.** The source uses 12 blocks as an illustrative GPT-2 architecture. GPT-2 has multiple model sizes and their configurations differ.
2. **The 768 embedding dimension is configuration-specific.** It is the dimension cited in the source's GPT-2 example, not a universal LLM setting.
3. **The causal mask is applied before softmax.** In standard causal scaled dot-product attention, forbidden future positions are masked in the score matrix before softmax. Dropout is commonly applied to attention weights during training. The spoken recap compresses these operations into a short sequence, so it should not be used as an exact implementation order.
4. **MMLU is commonly described as covering 57 subjects.** The source calls these “57 tests”; “57 subjects” is the more precise description of the benchmark's scope.
5. **Fine-tuning from scratch and pre-training from scratch are different claims.** Implementing a classifier or instruction fine-tuning pipeline from scratch does not necessarily mean the underlying language-model weights were randomly initialized. The source also explicitly describes loading GPT-2 pre-trained weights.
6. **A judge-model score is not ground truth.** Llama 3 8B Instruct is the judge used in the example, but its score should be interpreted as an evaluation signal that can itself be wrong or biased.
7. **The stated pre-training cost is an estimate, not a fixed rule.** The source's “more than $1 million” statement is illustrative and depends heavily on the model and training setup.

---

## 11. Key Takeaways

- An LLM processes token IDs through learned token embeddings and position information.
- Attention allows each token representation to incorporate information from other permitted positions.
- Multi-head attention uses multiple attention heads to learn different relationships.
- Transformer blocks combine attention, feed-forward networks, normalization, dropout, and residual connections.
- The language-model head produces logits used for next-token prediction.
- Pre-training uses a prediction loss, backpropagation, and an optimizer to update model parameters.
- Loading a pre-trained checkpoint is different from training a model from random initialization.
- Fine-tuning adapts a language model to tasks such as email classification and instruction following.
- Evaluation can use benchmarks, human ratings, and an LLM judge, but no single method proves overall model quality.
- The next step after understanding the implementation is to run controlled experiments and investigate why architectural and training choices change model behaviour.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| Token | A unit produced by a tokenizer from text |
| Token ID | Integer identifier assigned to a token |
| Token embedding | Learned vector associated with a token ID |
| Positional embedding | Vector that represents a token's position in a sequence |
| Input embedding | Combination of token and positional information supplied to the Transformer |
| Attention | Operation that lets a position gather information from other positions |
| Query | Learned representation used to search for relevant positions |
| Key | Learned representation used to match against queries |
| Value | Information combined according to attention weights |
| Attention score | Compatibility score between a query and keys |
| Attention weight | Normalized value indicating how much a position contributes |
| Causal mask | Mask that prevents a position from accessing future tokens |
| Context vector | Representation enriched with information gathered through attention |
| Multi-head attention | Several attention heads operating in parallel |
| Transformer block | Repeated model unit containing attention and feed-forward components, among other layers |
| Layer normalization | Operation that normalizes hidden representations |
| Residual connection | Shortcut that adds a sublayer input to its output |
| Logits | Raw model scores over possible output tokens |
| Cross-entropy loss | Loss commonly used to train next-token predictions |
| Backpropagation | Method for computing gradients of the loss with respect to parameters |
| Optimizer | Algorithm that uses gradients to update trainable parameters |
| Pre-training | General language-model training, commonly with a next-token objective |
| Fine-tuning | Additional training to adapt a model to a specific task or dataset |
| Checkpoint | Saved model parameters that can be loaded into a compatible architecture |
| MMLU | Massive Multitask Language Understanding benchmark |
| LLM-as-a-judge | Evaluation approach in which one language model scores or compares another model's output |

---

## References

- **Source:** “Build LLMs from scratch 20 minutes summary” — https://2outube.com/watch?v=_xH-jXNFRjA
- **Book mentioned in the source:** *Build a Large Language Model (From Scratch)* by Sebastian Raschka.
