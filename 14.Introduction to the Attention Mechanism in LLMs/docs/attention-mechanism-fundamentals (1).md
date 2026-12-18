# Attention Mechanism: Fundamentals

> **Core idea:** Attention allows a model to assign different levels of importance to different tokens when building the representation needed for a particular prediction or output token.

Attention is important because meaning often depends on relationships between words that are far apart in a sequence. A model must be able to connect the relevant pieces of information instead of relying only on a compressed summary of the entire sequence.

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Learning objectives](#2-learning-objectives)
- [3. Where attention fits in LLM development](#3-where-attention-fits-in-llm-development)
- [4. Why attention is needed](#4-why-attention-is-needed)
  - [4.1 Long-range dependencies](#41-long-range-dependencies)
  - [4.2 A sentence that requires context](#42-a-sentence-that-requires-context)
- [5. Why sequence models need memory](#5-why-sequence-models-need-memory)
- [6. Sequence-to-sequence learning](#6-sequence-to-sequence-learning)
  - [6.1 Why word-by-word translation fails](#61-why-word-by-word-translation-fails)
  - [6.2 Encoder–decoder architecture](#62-encoder-decoder-architecture)
- [7. RNN encoder–decoder architecture](#7-rnn-encoder-decoder-architecture)
  - [7.1 The encoder and hidden states](#71-the-encoder-and-hidden-states)
  - [7.2 The context vector](#72-the-context-vector)
  - [7.3 The decoder](#73-the-decoder)
- [8. The context bottleneck in basic RNN encoder–decoder models](#8-the-context-bottleneck-in-basic-rnn-encoder-decoder-models)
- [9. Bahdanau attention](#9-bahdanau-attention)
  - [9.1 The central idea](#91-the-central-idea)
  - [9.2 Attention scores and weights](#92-attention-scores-and-weights)
  - [9.3 How access to all encoder states helps](#93-how-access-to-all-encoder-states-helps)
- [10. Dynamic focus](#10-dynamic-focus)
- [11. Learning alignment between sequences](#11-learning-alignment-between-sequences)
- [12. Historical progression](#12-historical-progression)
- [13. Traditional attention and self-attention](#13-traditional-attention-and-self-attention)
  - [13.1 Encoder–decoder attention](#131-encoder-decoder-attention)
  - [13.2 Self-attention](#132-self-attention)
  - [13.3 Key difference](#133-key-difference)
- [14. Attention mechanisms used in Transformer-based LLMs](#14-attention-mechanisms-used-in-transformer-based-llms)
  - [14.1 Simplified self-attention](#141-simplified-self-attention)
  - [14.2 Self-attention with trainable weights](#142-self-attention-with-trainable-weights)
  - [14.3 Causal attention](#143-causal-attention)
  - [14.4 Multi-head attention](#144-multi-head-attention)
- [15. Comparison of the main attention concepts](#15-comparison-of-the-main-attention-concepts)
- [16. Important terminology](#16-important-terminology)
- [17. Key takeaways and common misunderstandings](#17-key-takeaways-and-common-misunderstandings)
- [18. Self-assessment questions](#18-self-assessment-questions)
- [19. Suggested learning sequence](#19-suggested-learning-sequence)
- [20. References](#20-references)

---

## 1. Overview

A language sequence contains tokens whose meanings depend on one another. The information needed to interpret a token may appear many positions before or after it.

For example, to understand who performed an action in a long sentence, a model may need to connect a verb to a subject that appeared much earlier. Attention provides a mechanism for selecting and combining relevant information from other positions in a sequence.

In the context of modern language models, attention is a central component of the Transformer architecture. Multi-head self-attention allows a model to examine relationships between tokens from multiple representation subspaces in parallel.

## 2. Learning objectives

After studying these fundamentals, you should be able to:

1. Explain why language understanding requires context rather than isolated word meanings.
2. Describe why sequence-to-sequence tasks need a mechanism for retaining information from earlier tokens.
3. Explain how an RNN encoder–decoder uses hidden states and a context vector.
4. Identify the context bottleneck in a basic RNN encoder–decoder.
5. Explain how Bahdanau attention gives the decoder access to different encoder states.
6. Describe attention scores, attention weights, and dynamic focus at an intuitive level.
7. Explain how attention can learn alignment between input and output sequences.
8. Distinguish encoder–decoder attention from self-attention.
9. Describe the purpose of simplified self-attention, causal attention, and multi-head attention.

## 3. Where attention fits in LLM development

A simplified LLM development pipeline can be organized into three broad stages:

| Stage | Main activities |
|---|---|
| **1. Model foundations** | Data preparation, tokenization, embeddings, positional information, attention mechanisms, and model architecture |
| **2. Training and evaluation** | Training the model and evaluating its performance |
| **3. Fine-tuning** | Adapting a pretrained model to particular tasks, formats, or behaviors |

Attention belongs to the model-foundation stage. It connects token representations and helps the model use relevant context when processing a sequence.

## 4. Why attention is needed

### 4.1 Long-range dependencies

A **long-range dependency** occurs when understanding one part of a sequence depends on another part that may be far away.

Consider a paragraph that introduces a person, a place, or an object near its beginning and refers to it again several sentences later. Correctly interpreting the later sentence may require information from the earlier one.

The same issue appears in:

- **Next-token prediction:** earlier words can influence which token should come next.
- **Text summarization:** important facts may be distributed across a long document.
- **Language translation:** the meaning and grammatical role of one word can depend on other words, and the output order may differ from the input order.

A model therefore needs to represent relationships between relevant parts of the sequence, not merely process each word independently.

### 4.2 A sentence that requires context

Consider:

> The cat that was sitting on the mat which was next to the dog jumped.

The main event is that **the cat jumped**. The sentence also contains information about the cat sitting on a mat and the mat being next to a dog.

To interpret the action correctly, a model must connect **jumped** with **cat**. The word **dog** is nearby in the sentence, but it is not the subject that performed the action.

This example illustrates why a model needs to determine which other tokens are relevant to the token or prediction currently being processed.

## 5. Why sequence models need memory

A standard feed-forward neural network does not naturally maintain a changing state across a sequence of time steps. Sequence tasks need a way to preserve information from earlier inputs so it can influence later outputs.

For example, imagine a paragraph that introduces a station number in its first sentence and refers to the station again several sentences later. When processing the later reference, the model needs access to the earlier information.

A sequence model therefore needs a mechanism for carrying information forward. Recurrent neural networks (RNNs) address this by maintaining a **hidden state** that is updated as each new input arrives.

Memory is useful in tasks such as:

- Language translation
- Next-token prediction
- Text summarization
- Understanding relationships across long passages

## 6. Sequence-to-sequence learning

Sequence-to-sequence (seq2seq) learning maps an input sequence to an output sequence. Translation is a common example: a sentence in one language is converted into a sentence in another language.

### 6.1 Why word-by-word translation fails

A direct word-by-word translation is often insufficient because languages differ in grammar, word order, and the way meaning is expressed.

For example, the English sentence **“Can you help me?”** does not necessarily preserve the same word order when translated into another language. The words that express the same meaning may appear in different positions.

A translation model must therefore learn:

- The meaning of the complete input.
- Relationships between words.
- Grammatical structure.
- Which parts of the input correspond to which parts of the output.

### 6.2 Encoder-decoder architecture

An encoder–decoder model separates sequence processing into two components:

1. **Encoder:** reads and processes the input sequence to produce internal representations.
2. **Decoder:** uses information from the encoder to generate the output sequence.

In a basic architecture, the encoder summarizes the input into a context representation that is passed to the decoder.

```mermaid
flowchart LR
    A[Input sequence] --> B[Encoder]
    B --> C[Context representation]
    C --> D[Decoder]
    D --> E[Output sequence]
```

This architecture provides a way to use the meaning of the input sequence when generating an output sequence. The basic RNN version, however, has an important limitation: the entire input must be summarized into one final state.

## 7. RNN encoder-decoder architecture

RNNs process sequential inputs while maintaining a hidden state. At each time step, the next input is combined with the previous hidden state to produce an updated hidden state.

### 7.1 The encoder and hidden states

Suppose the input sequence contains tokens:

\[
x_1, x_2, x_3, \ldots, x_T
\]

The encoder processes them in order and produces hidden states:

\[
h_1, h_2, h_3, \ldots, h_T
\]

Each hidden state carries information derived from the current input and the preceding sequence context. As the encoder processes more tokens, its state is updated with information from additional parts of the sequence.

A simplified flow is:

```mermaid
flowchart LR
    X1[x₁] --> H1[h₁]
    H1 --> H2[h₂]
    X2[x₂] --> H2
    H2 --> H3[h₃]
    X3[x₃] --> H3
    H3 --> HT[hT]
    XT[xT] --> HT
```

### 7.2 The context vector

In a basic RNN encoder–decoder, the final encoder hidden state is used as the **context vector**:

\[
\text{Context vector} = h_T
\]

It is intended to summarize the information contained in the input sequence. This vector is passed from the encoder to the decoder.

### 7.3 The decoder

The decoder uses the context representation to generate the output sequence, generally one token at a time. Its task is to produce an output that preserves the meaning of the input while following the target language's structure.

In the basic encoder–decoder architecture, the decoder relies on the final encoder state as the summary of the entire input.

## 8. The context bottleneck in basic RNN encoder-decoder models

The main limitation of the basic RNN encoder–decoder is that the decoder receives only the final encoder hidden state rather than direct access to all encoder hidden states.

The encoder must compress information from the complete input sequence into one vector:

\[
(h_1, h_2, \ldots, h_T) \longrightarrow h_T
\]

This creates a **context bottleneck**.

### Why is this a problem?

1. **Limited capacity:** one vector must summarize many tokens and their relationships.
2. **Information loss:** details from earlier parts of a long sequence may not be preserved sufficiently.
3. **Long-range dependencies become difficult:** a later output may depend on a specific input token that appeared much earlier.
4. **The decoder cannot directly revisit earlier encoder states:** it must rely on the compressed representation.

Return to the sentence:

> The cat that was sitting on the mat which was next to the dog jumped.

When generating or interpreting the action **jumped**, the model should connect it with **cat**. If the relevant relationship is not preserved in the final context vector, the decoder may struggle to identify the correct subject.

RNNs can work well for shorter sequences, but compressing a long input into one fixed context vector makes long and complex sequences difficult to represent.

### Basic RNN encoder–decoder flow

```mermaid
flowchart LR
    A[Input tokens] --> B[RNN encoder]
    B --> C[Hidden states h₁ ... hT]
    C --> D[Final state hT only]
    D --> E[RNN decoder]
    E --> F[Output tokens]
```

The key limitation is the connection from the encoder to the decoder: only the final state is passed as the summary.

## 9. Bahdanau attention

Bahdanau attention is associated with the 2014 work **“Neural Machine Translation by Jointly Learning to Align and Translate”** by Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio.

The central idea is to modify the encoder–decoder approach so that the decoder can selectively access different parts of the input sequence at each decoding step.

### 9.1 The central idea

In the basic RNN encoder–decoder:

- The encoder produces multiple hidden states.
- Only the final hidden state is passed to the decoder as the context representation.
- The decoder cannot directly choose an earlier encoder state when generating an output token.

With attention:

- The encoder's hidden states remain available.
- At each decoding step, the decoder can consider the full set of encoder states.
- It assigns different levels of importance to these states according to the current output being generated.

```mermaid
flowchart TD
    A[Input sequence] --> B[Encoder]
    B --> C[Encoder states h₁, h₂, ... hT]
    C --> D[Attention mechanism]
    E[Current decoder state] --> D
    D --> F[Context for current decoding step]
    F --> G[Decoder]
    G --> H[Current output token]
```

The important change is that the decoder can use information from different input positions instead of depending only on one fixed summary.

### 9.2 Attention scores and weights

An attention mechanism estimates how relevant each available input representation is to the current decoding step.

- **Attention score:** a relevance score associated with an input position.
- **Attention weight:** the weight assigned to that position after the scores are converted into relative importance values.

A higher attention weight means that the corresponding input representation contributes more strongly to the context used for the current output.

The exact calculations that produce attention scores and weights depend on the attention design. At this conceptual level, the important point is that the model can give different input positions different levels of importance.

### 9.3 How access to all encoder states helps

Suppose the decoder is generating the translation corresponding to **jumped** in the example sentence. It can consider all encoder states and place greater emphasis on the state representing **cat**, because the cat is the subject performing the action.

Other input positions remain available, but they do not need to receive equal importance for every output token.

This reduces the dependence on a single compressed context vector and helps preserve relevant information from the input sequence.

## 10. Dynamic focus

**Dynamic focus** means that the model can change which input positions receive the most attention at each decoding step.

The relevant input positions depend on the output currently being generated.

For example, during translation:

- One output token may be most closely related to the first input token.
- The next output token may depend more strongly on a token near the middle of the input.
- A later output token may depend on a token near the end of the input.

The model does not have to use the same input position for every output token. It can adjust the attention weights as the decoding process proceeds.

This ability to focus on different parts of the input helps a sequence model learn long-range dependencies more effectively.

## 11. Learning alignment between sequences

Attention can learn which input positions are relevant to particular output positions. This relationship is called **alignment**.

Alignment is not necessarily a word-at-position match. The first input word does not have to correspond to the first output word, the second input word to the second output word, and so on.

Different languages can express the same meaning with different word orders. An attention-based translation model learns relationships between input and output positions from training data.

For example, when translating a phrase such as **“European Economic Area”**, the corresponding words in another language may appear in a different order. The model must learn the appropriate relationships rather than copying the original positions.

A useful way to interpret an attention-weight visualization is:

- One axis represents input tokens.
- The other axis represents output tokens.
- Stronger values indicate stronger learned relationships between particular input and output positions.

## 12. Historical progression

The development of modern attention-based architectures built on earlier work in sequence modeling.

| Year | Development | Main contribution |
|---|---|---|
| 1980s | Recurrent neural networks (RNNs) | Introduced recurrent hidden states for processing sequential data. |
| 1997 | Long short-term memory (LSTM) | Added memory mechanisms designed to improve the handling of longer-term information and address limitations associated with standard RNNs. |
| 2014 | Bahdanau attention | Enabled neural machine translation decoders to selectively use information from encoder states. |
| 2017 | Transformer architecture | Made attention, especially self-attention, the central mechanism of a sequence-modeling architecture without recurrence. |

The progression can be summarized as:

```mermaid
flowchart LR
    A[RNN<br/>1980s] --> B[LSTM<br/>1997]
    B --> C[Bahdanau attention<br/>2014]
    C --> D[Transformer<br/>2017]
```

The main idea is not that each development completely replaced every earlier model in every application. Rather, each contributed techniques that addressed limitations in sequence modeling and helped shape modern language models.

## 13. Traditional attention and self-attention

The attention mechanism used in encoder–decoder translation and the self-attention mechanism used in Transformers are related, but they connect information differently.

### 13.1 Encoder-decoder attention

In encoder–decoder attention, the model relates two sequences:

- The **input sequence**, represented by encoder states.
- The **output sequence**, generated by the decoder.

At each decoding step, the decoder uses information from the input sequence to help generate the next output token.

This is often called **cross-attention** because the attention operation connects representations from two different sequences or components.

### 13.2 Self-attention

**Self-attention** allows positions within one sequence to attend to other positions in that same sequence.

For example, in:

> The cat jumped over the wall because it was frightened.

The representation of **it** can use information from other tokens in the same sequence to help determine what **it** refers to.

The word *self* indicates that the attention relationships are computed within the same input sequence, rather than between a separate encoder sequence and decoder sequence.

Self-attention helps a model represent relationships between tokens across the sequence.

### 13.3 Key difference

| Feature | Encoder–decoder attention | Self-attention |
|---|---|---|
| Main relationship | Between input and output sequences | Between positions in the same sequence |
| Typical context | Translation and other seq2seq tasks | Transformer encoders and decoders; autoregressive LLMs use a causal form |
| Main purpose | Select relevant input information for output generation | Build context-aware representations using relationships within a sequence |

## 14. Attention mechanisms used in Transformer-based LLMs

A useful learning sequence is to understand simpler forms first and then build toward multi-head attention.

### 14.1 Simplified self-attention

Simplified self-attention introduces the basic idea of allowing tokens in one sequence to gather information from other tokens in that sequence.

It provides an intuitive foundation before introducing the trainable projections and calculations used in practical Transformer implementations.

### 14.2 Self-attention with trainable weights

In practical self-attention, trainable weights are used to transform token representations and determine how information should be compared and combined.

These learned transformations form an important part of the attention mechanism used in modern LLMs.

### 14.3 Causal attention

Causal attention is a form of self-attention that prevents a token from using information from future positions.

For next-token prediction, the model should use only the current and preceding context when predicting the next token. A **causal mask** blocks attention to future positions.

Example for the sequence `The cat jumped`:

| Position being processed | Information that can be used |
|---|---|
| `The` | `The` |
| `cat` | `The`, `cat` |
| `jumped` | `The`, `cat`, `jumped` |

The model cannot use a future token to predict an earlier one. This prevents information leakage and matches the left-to-right generation process used by autoregressive language models such as GPT.

### 14.4 Multi-head attention

Multi-head attention uses multiple attention heads so the model can attend to information in different representation subspaces in parallel.

A simplified intuition is that different heads can learn to focus on different relationships in the same sequence. For example:

- One head may emphasize relationships between a subject and its verb.
- Another may emphasize relationships between a pronoun and its referent.
- Another may capture a different kind of contextual relationship.

These examples are intuitive possibilities, not fixed roles assigned to particular heads.

Multi-head attention extends self-attention by allowing multiple attention operations to be learned and applied in parallel. It is a core component of Transformer architectures used in modern LLMs.

## 15. Comparison of the main attention concepts

| Concept | What it does | Why it matters |
|---|---|---|
| Simplified self-attention | Demonstrates how positions in one sequence can gather information from other positions. | Builds intuition for attention. |
| Self-attention | Uses learned transformations to relate positions within the same sequence. | Produces context-aware token representations. |
| Causal attention | Masks future positions during self-attention. | Supports autoregressive next-token prediction without future information leakage. |
| Multi-head attention | Runs multiple attention heads in parallel over different representation subspaces. | Captures different relationships and patterns in parallel. |

## 16. Important terminology

| Term | Meaning |
|---|---|
| **Sequence** | An ordered collection of tokens or elements. |
| **Token** | A unit processed by a language model, such as a word, subword, or character. |
| **Context** | Relevant surrounding information used to interpret or predict a token. |
| **Long-range dependency** | A relationship between sequence positions that may be far apart. |
| **RNN** | A recurrent neural network that maintains a hidden state while processing sequential inputs. |
| **Hidden state** | A representation updated as an RNN processes each input step. |
| **Encoder** | The component that processes the input sequence. |
| **Decoder** | The component that generates an output sequence. |
| **Context vector** | A vector that summarizes input information for the decoder in a basic encoder–decoder model. |
| **Context bottleneck** | The limitation created when the complete input must be represented by one fixed context vector. |
| **Attention score** | A score indicating the relevance of an available representation to the current attention operation. |
| **Attention weight** | A weight representing the relative importance assigned to an input position. |
| **Alignment** | A learned relationship between positions in an input sequence and positions in an output sequence. |
| **Dynamic focus** | The ability to change which positions receive greater attention as processing proceeds. |
| **Self-attention** | Attention between positions within the same sequence. |
| **Causal mask** | A mask that blocks access to future positions. |
| **Attention head** | One attention operation within a multi-head attention module. |
| **Multi-head attention** | Multiple attention heads operating in parallel. |

## 17. Key takeaways and common misunderstandings

### Key takeaways

1. Understanding language requires context; word-by-word processing is not sufficient for many sequence tasks.
2. RNNs maintain hidden states that carry information forward as they process tokens.
3. A basic RNN encoder–decoder compresses the complete input into one final hidden state for the decoder.
4. That single-vector representation creates a context bottleneck, especially for long or complex sequences.
5. Bahdanau attention allows the decoder to access encoder states selectively at each decoding step.
6. Attention weights indicate how much importance is assigned to different input positions for the current operation.
7. Dynamic focus allows the relevant input positions to change as different output tokens are generated.
8. Self-attention relates tokens within the same sequence; encoder–decoder attention relates input and output sequences.
9. Causal attention masks future positions, which is essential for autoregressive next-token prediction.
10. Multi-head attention processes information through multiple attention heads in parallel.

### Common misunderstandings to avoid

- **Attention is not simply word matching.** It learns relationships based on the task and training process; corresponding words do not have to occupy matching positions.
- **Attention is not the same as memory in an RNN.** An RNN carries information through hidden states, while attention provides a way to select and combine information from available representations.
- **A basic encoder–decoder context vector is not the same as an attention context.** In the basic model, one final state summarizes the input. With attention, the context can be selected dynamically for each decoding step.
- **Self-attention does not mean attending only to the current token.** It describes attention among positions within the same sequence.
- **Causal attention does not remove all context.** It restricts access to future positions while retaining the current and preceding context.
- **Multi-head attention is not just one attention calculation repeated without distinction.** Its heads can learn different relationships in parallel.

## 18. Self-assessment questions

Try answering these questions without looking at the explanations above.

1. Why is word-by-word translation insufficient for many language pairs?
2. What information does an RNN hidden state carry?
3. What is the role of the encoder in a seq2seq model?
4. What is the context vector in a basic RNN encoder–decoder?
5. Why does compressing a long input into one final hidden state create a bottleneck?
6. What changes when Bahdanau attention is added to an encoder–decoder model?
7. What is the difference between an attention score and an attention weight?
8. What does dynamic focus mean?
9. Why does attention learn alignment rather than simply matching input and output positions?
10. What is the difference between encoder–decoder attention and self-attention?
11. Why does causal attention mask future tokens?
12. What is the purpose of multiple heads in multi-head attention?

## 19. Suggested learning sequence

Build understanding in this order:

1. **RNN encoder–decoder:** understand input processing, hidden states, and the context vector.
2. **Context bottleneck:** explain why one final hidden state can be insufficient for long inputs.
3. **Bahdanau attention:** understand selective access to encoder states, attention scores, weights, and alignment.
4. **Simplified self-attention:** work through how tokens gather information from other positions.
5. **Self-attention with trainable weights:** understand the learned transformations used to calculate attention.
6. **Causal attention:** implement a mask that blocks future positions.
7. **Multi-head attention:** combine multiple attention heads operating in parallel.

The goal is to understand the mathematical operations and tensor dimensions behind each stage before relying on a high-level library implementation.

## 20. References

- **Original learning source:** CampusX, *Introduction to the Attention Mechanism in Large Language Models (LLMs)* — [YouTube link](https://youtu.be/XN7sevVxyUM)
- **Bahdanau, Cho, and Bengio (2014):** [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
- **Vaswani et al. (2017):** [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

---

**Revision principle:** Focus on the problem each mechanism solves, the information it can access, and the way it uses that information. Understanding these differences creates the foundation for implementing attention from scratch.
