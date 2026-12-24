# GELU Activation and the Transformer Feed-Forward Network

## Overview

A Transformer block uses a feed-forward neural network (FFN) after its attention sublayer. In the GPT-2 configuration discussed here, this FFN:

1. Expands each token's feature vector from 768 dimensions to 3,072 dimensions.
2. Applies the GELU activation function.
3. Projects the result back from 3,072 dimensions to 768 dimensions.

The key design is:

$$
\text{Expansion} \rightarrow \text{GELU} \rightarrow \text{Contraction}
$$

The input and output dimensions are the same, so the FFN fits into a Transformer block without changing its model dimension. Internally, the wider hidden representation gives the network more capacity to transform each token's features.

This note develops the GELU function, explains why it is used instead of a hard ReLU gate in this setting, derives the FFN tensor shapes, and implements both components in PyTorch.

## Table of Contents

- [1. Where GELU and the FFN Fit](#1-where-gelu-and-the-ffn-fit)
- [2. ReLU: The Comparison Point](#2-relu-the-comparison-point)
- [3. GELU: Meaning and Mathematical Definition](#3-gelu-meaning-and-mathematical-definition)
  - [3.1 Standard GELU](#31-standard-gelu)
  - [3.2 GPT-2 Tanh Approximation](#32-gpt-2-tanh-approximation)
  - [3.3 How GELU Behaves](#33-how-gelu-behaves)
- [4. GELU vs ReLU](#4-gelu-vs-relu)
- [5. The Transformer Feed-Forward Network](#5-the-transformer-feed-forward-network)
  - [5.1 Expansion](#51-expansion)
  - [5.2 Activation](#52-activation)
  - [5.3 Contraction](#53-contraction)
- [6. Tensor Shapes Through the FFN](#6-tensor-shapes-through-the-ffn)
- [7. Attention vs Feed-Forward Processing](#7-attention-vs-feed-forward-processing)
- [8. PyTorch Implementation](#8-pytorch-implementation)
  - [8.1 Implement GELU Explicitly](#81-implement-gelu-explicitly)
  - [8.2 Build the Feed-Forward Module](#82-build-the-feed-forward-module)
  - [8.3 Run a Shape and Behaviour Check](#83-run-a-shape-and-behaviour-check)
  - [8.4 Use PyTorch's Built-In GELU](#84-use-pytorchs-built-in-gelu)
- [9. Why the Expansion-Contraction Design Matters](#9-why-the-expansion-contraction-design-matters)
- [10. Common Mistakes](#10-common-mistakes)
- [11. Key Takeaways](#11-key-takeaways)
- [12. Glossary](#12-glossary)
- [References](#references)

---

## 1. Where GELU and the FFN Fit

A GPT-style Transformer block contains several sublayers. In simplified order, the main components are:

1. Layer normalization.
2. Masked multi-head self-attention.
3. Dropout and a residual/shortcut connection.
4. Another layer normalization.
5. A feed-forward neural network containing linear layers and GELU.
6. Dropout and another residual/shortcut connection.

The FFN is the part that contains GELU. GELU is not a replacement for attention. The two components perform different jobs:

- **Self-attention** lets a token use information from other tokens in the sequence.
- **The FFN** transforms the feature representation of each token independently.

A simplified view of the FFN is:

```mermaid
flowchart LR
    A["Input token features<br/>768 dimensions"] --> B["Linear layer<br/>768 → 3072"]
    B --> C["GELU activation<br/>3072 dimensions"]
    C --> D["Linear layer<br/>3072 → 768"]
    D --> E["Output token features<br/>768 dimensions"]
```

The same FFN is applied to every token position. Its weights are shared across positions; the module does not create a different set of linear layers for each token.

## 2. ReLU: The Comparison Point

ReLU (Rectified Linear Unit) is a commonly used activation function.

Its mathematical definition is:

$$
\operatorname{ReLU}(x) = \max(0, x)
$$

Equivalently:

$$
\operatorname{ReLU}(x) =
\begin{cases}
0, & x < 0 \\
x, & x \geq 0
\end{cases}
$$

### How ReLU behaves

- For a positive input, ReLU returns the input unchanged.
- For a negative input, ReLU returns zero.
- At zero, the mathematical function has a sharp corner and is not differentiable in the ordinary sense. Deep-learning frameworks use a defined gradient convention at that point.

Examples:

| Input \(x\) | ReLU output |
|---:|---:|
| -2.0 | 0.0 |
| -1.0 | 0.0 |
| 0.0 | 0.0 |
| 1.0 | 1.0 |
| 2.0 | 2.0 |

### The dead-neuron issue

A ReLU unit can become inactive for inputs that consistently produce negative pre-activation values. Its output is then zero, and the local gradient through that unit is also zero for those inputs. This can make it difficult for that unit to recover through ordinary gradient updates. This situation is commonly called the *dead ReLU* or *dying ReLU* problem.

A single negative input does not permanently kill a neuron. The problem concerns a unit that remains in the inactive region across the inputs it receives.

ReLU is still useful and widely used. GELU offers a different, smoother way of controlling activations.

## 3. GELU: Meaning and Mathematical Definition

GELU stands for **Gaussian Error Linear Unit**.

Unlike ReLU, GELU does not apply a hard rule that sets every negative input to exactly zero. Instead, it smoothly scales the input using a value related to the cumulative distribution function of a standard Gaussian distribution.

### 3.1 Standard GELU

The standard GELU function is:

$$
\operatorname{GELU}(x) = x \Phi(x)
$$

Here, \(\Phi(x)\) is the cumulative distribution function (CDF) of the standard normal distribution.

It can be written using the error function:

$$
\Phi(x) = \frac{1}{2}
\left(
1 + \operatorname{erf}\left(\frac{x}{\sqrt{2}}\right)
\right)
$$

Therefore:

$$
\operatorname{GELU}(x) =
\frac{x}{2}
\left(
1 + \operatorname{erf}\left(\frac{x}{\sqrt{2}}\right)
\right)
$$

The important intuition is that GELU uses a smooth, input-dependent gate:

- For large positive values, \(\Phi(x)\) approaches 1, so GELU behaves approximately like \(x\).
- For large negative values, \(\Phi(x)\) approaches 0, so the output approaches 0.
- For moderate negative values, the output is generally small but not exactly zero.

Unlike ReLU, GELU can produce a negative output for some negative inputs.

### 3.2 GPT-2 Tanh Approximation

The Gaussian CDF expression involves the error function. A commonly used approximation replaces it with a hyperbolic tangent expression.

The tanh approximation is:

$$
\operatorname{GELU}(x) \approx
\frac{x}{2}
\left[
1 + \tanh\left(
\sqrt{\frac{2}{\pi}}
\left(x + 0.044715x^3\right)
\right)
\right]
$$

The cubic term \(0.044715x^3\) is part of the approximation. It should not be dropped when reproducing this approximation.

The approximation is useful because it gives a computationally convenient expression while remaining close to the standard GELU curve. The GPT-2-style implementation discussed here uses this tanh approximation.

### 3.3 How GELU Behaves

The table below shows the qualitative contrast between the two activation functions. GELU values are approximate values from the tanh approximation.

| Input \(x\) | ReLU(\(x\)) | GELU(\(x\)) approximately |
|---:|---:|---:|
| -2.0 | 0.000 | -0.045 |
| -1.0 | 0.000 | -0.159 |
| 0.0 | 0.000 | 0.000 |
| 1.0 | 1.000 | 0.841 |
| 2.0 | 2.000 | 1.955 |

The values illustrate three properties:

1. **Smooth transition:** GELU does not have ReLU's sharp corner at zero.
2. **Non-zero negative region:** GELU does not hard-zero every negative input.
3. **Near-linear positive region:** for sufficiently large positive inputs, GELU behaves approximately like the identity function.

GELU is smooth and differentiable across its input domain. Its smoother behaviour and non-zero negative region are useful properties in deep Transformer networks. The choice of activation is still an architectural/design choice; GELU is not guaranteed to outperform ReLU in every possible model or task.

## 4. GELU vs ReLU

| Property | ReLU | GELU |
|---|---|---|
| Definition | \(\max(0,x)\) | \(x\Phi(x)\) |
| Negative inputs | Always returns zero | Usually returns a small value; it can be negative |
| Positive inputs | Returns \(x\) | Approaches \(x\) for large positive \(x\) |
| Behaviour at zero | Has a sharp corner | Smooth |
| Differentiability | Not differentiable at zero | Differentiable |
| Negative-region gating | Hard cutoff | Smooth, input-dependent scaling |
| Common concern | Inactive units can receive zero gradient in the negative region | More computation than a simple ReLU |

The core distinction is **hard gating vs smooth gating**:

- ReLU makes a sharp decision: keep a positive input or set a negative input to zero.
- GELU scales inputs gradually according to the Gaussian CDF.

## 5. The Transformer Feed-Forward Network

The feed-forward network in the GPT-2 small configuration uses two linear layers with GELU between them.

Let:

- \(d_{\text{model}} = 768\): the token embedding dimension.
- \(d_{\text{ff}} = 4d_{\text{model}} = 3072\): the expanded hidden dimension.

The architecture is:

$$
768 \rightarrow 4 \times 768 = 3072 \rightarrow 768
$$

In general form:

$$
\operatorname{FFN}(x) =
W_2 \, \operatorname{GELU}(W_1x + b_1) + b_2
$$

where:

- \(W_1\) and \(b_1\) are the first linear layer's weights and bias.
- \(W_2\) and \(b_2\) are the second linear layer's weights and bias.
- GELU is applied element-wise between the two linear transformations.

### 5.1 Expansion

The first linear layer maps the model dimension to four times that size:

$$
768 \rightarrow 4 \times 768 = 3072
$$

For one token, the input feature vector contains 768 values. The linear layer transforms it into a 3,072-dimensional hidden vector.

**Why expand the representation?**

The wider hidden space gives the FFN more room to construct and transform intermediate feature combinations. It increases the expressive capacity of the token-wise transformation.

Expansion does not add more tokens. It increases the number of features representing each token.

### 5.2 Activation

GELU is applied element-wise to the expanded vector:

$$
3072 \rightarrow 3072
$$

The activation function changes the values but does not change the tensor's shape.

The role of the activation is to introduce non-linearity. Without a non-linear activation between linear layers, two consecutive linear transformations would be equivalent to one linear transformation. GELU allows the FFN to learn richer, non-linear feature transformations.

### 5.3 Contraction

The second linear layer projects the 3,072-dimensional representation back to the original model dimension:

$$
3072 \rightarrow 768
$$

The output of the FFN therefore has the same feature dimension as its input.

This dimension preservation is important because the FFN is part of a Transformer block whose surrounding components operate on the model dimension. It allows the block to combine the FFN output with the residual/shortcut path, provided the other tensor dimensions match.

## 6. Tensor Shapes Through the FFN

Consider a batch containing:

- 2 text sequences.
- 3 tokens in each sequence.
- 768 features for each token.

The input tensor shape is:

$$
X \in \mathbb{R}^{2 \times 3 \times 768}
$$

The dimensions mean:

| Axis | Size | Meaning |
|---|---:|---|
| 0 | 2 | Batch size |
| 1 | 3 | Sequence length |
| 2 | 768 | Feature/embedding dimension |

The FFN transforms only the last dimension.

| Stage | Operation | Tensor shape |
|---|---|---|
| Input | Token representations | `(2, 3, 768)` |
| Expansion | `Linear(768, 3072)` | `(2, 3, 3072)` |
| Activation | GELU | `(2, 3, 3072)` |
| Contraction | `Linear(3072, 768)` | `(2, 3, 768)` |
| Output | Updated token representations | `(2, 3, 768)` |

A linear layer in PyTorch operates on the final dimension and preserves any leading dimensions. That is why a single `nn.Linear(768, 3072)` can process all tokens in all batch items without manually looping over them.

The sequence length and batch size remain unchanged. Only the feature dimension expands and contracts.

## 7. Attention vs Feed-Forward Processing

These modules are complementary, not interchangeable.

| Aspect | Self-attention | Feed-forward network |
|---|---|---|
| Main purpose | Mix information across token positions | Transform each token's features |
| Works with | Relationships among tokens | Feature dimensions of each token |
| Uses other token positions? | Yes, according to the attention mask | No |
| Changes sequence length? | Normally no | No |
| Typical model dimension | Preserved | Expanded internally, then restored |

### A practical example

Suppose the input sequence is:

`The animal did not cross the road because it was tired.`

Self-attention can help the representation of `it` use contextual information from other tokens. It computes relationships between token positions.

The FFN then transforms the feature vector at each position using the same learned FFN weights. It does not directly compare the `it` vector with the `animal` vector or the `road` vector.

In a Transformer block, attention first mixes contextual information into token representations. The FFN then performs a non-linear transformation of each contextualized token representation.

## 8. PyTorch Implementation

The following implementation uses the GPT-2-style tanh approximation and the 4× expansion ratio.

### 8.1 Implement GELU Explicitly

```python
import math
import torch
import torch.nn as nn


class GELU(nn.Module):
    """
    GELU activation using the tanh approximation commonly
    used in GPT-2-style implementations.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (
            1.0
            + torch.tanh(
                math.sqrt(2.0 / math.pi)
                * (x + 0.044715 * torch.pow(x, 3))
            )
        )
```

**How it works:**

1. `torch.pow(x, 3)` calculates \(x^3\) element-wise.
2. `0.044715 * ...` applies the cubic correction term.
3. `math.sqrt(2.0 / math.pi)` calculates the constant multiplier.
4. `torch.tanh(...)` applies the hyperbolic tangent element-wise.
5. `0.5 * x * (1 + ...)` returns the approximate GELU output.

The operations are element-wise, so the output shape is the same as the input shape.

### 8.2 Build the Feed-Forward Module

```python
class FeedForward(nn.Module):
    """
    GPT-style feed-forward network:

        model_dim -> 4 * model_dim -> model_dim
    """

    def __init__(self, model_dim: int = 768):
        super().__init__()

        hidden_dim = 4 * model_dim

        self.layers = nn.Sequential(
            # Expansion: 768 -> 3072
            nn.Linear(model_dim, hidden_dim),

            # Non-linear activation: shape remains 3072
            GELU(),

            # Contraction: 3072 -> 768
            nn.Linear(hidden_dim, model_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
```

`nn.Sequential` applies its modules in the order in which they are listed:

1. First linear layer.
2. GELU activation.
3. Second linear layer.

The `forward` method does not need to reshape the input. `nn.Linear` applies its transformation to the last dimension and retains the leading batch and sequence dimensions.

### 8.3 Run a Shape and Behaviour Check

```python
# Example input:
# 2 batches, 3 tokens per batch, 768 features per token.
x = torch.randn(2, 3, 768)

# Create the feed-forward network.
ffn = FeedForward(model_dim=768)

# Run the forward pass.
output = ffn(x)

print("Input shape: ", x.shape)
print("Output shape:", output.shape)

# Confirm that the module preserves the overall tensor shape.
assert output.shape == x.shape
```

Expected shapes:

```text
Input shape:  torch.Size([2, 3, 768])
Output shape: torch.Size([2, 3, 768])
```

The numerical output values will differ between runs because the input and model parameters are initialized randomly. The shape should remain the same.

### 8.4 Use PyTorch's Built-In GELU

PyTorch also provides GELU directly:

```python
gelu = nn.GELU(approximate="tanh")
```

For the tanh approximation, the feed-forward network can be written as:

```python
class FeedForwardBuiltIn(nn.Module):
    def __init__(self, model_dim: int = 768):
        super().__init__()

        hidden_dim = 4 * model_dim

        self.layers = nn.Sequential(
            nn.Linear(model_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, model_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
```

PyTorch's `nn.GELU()` defaults to the exact formulation unless an approximation is selected. Use `approximate="tanh"` when you specifically want the tanh approximation shown in this note.

### Optional: Compare the Custom and Built-In Implementations

```python
x = torch.linspace(-4, 4, steps=100)

custom_gelu = GELU()
builtin_gelu = nn.GELU(approximate="tanh")

custom_output = custom_gelu(x)
builtin_output = builtin_gelu(x)

torch.testing.assert_close(
    custom_output,
    builtin_output,
    rtol=1e-5,
    atol=1e-6,
)

print("The custom and built-in tanh GELU outputs match.")
```

This comparison checks that the explicit formula and PyTorch's tanh approximation produce matching results within numerical tolerance.

## 9. Why the Expansion-Contraction Design Matters

The FFN preserves the token's outer representation size while temporarily using a wider hidden representation.

For the GPT-2 small dimensions:

$$
d_{\text{model}} = 768
$$

$$
d_{\text{ff}} = 4d_{\text{model}} = 3072
$$

The wider intermediate representation gives the network more capacity to learn non-linear transformations. The final projection returns the representation to 768 features so the Transformer block can continue processing it.

GPT-2 small contains 12 Transformer blocks. Each block has its own feed-forward network, so the expansion-activation-contraction operation is repeated at each block.

### Parameter-count intuition

For two `nn.Linear` layers with biases:

First layer:

$$
768 \times 3072 + 3072 = 2{,}362{,}368
$$

Second layer:

$$
3072 \times 768 + 768 = 2{,}360{,}064
$$

Total FFN parameters:

$$
2{,}362{,}368 + 2{,}360{,}064 = 4{,}722{,}432
$$

This count is for the two linear layers in one FFN, assuming each layer has a bias. GELU itself has no trainable parameters.

## 10. Common Mistakes

### 1. Confusing the model dimension with the FFN hidden dimension

For GPT-2 small, the model dimension is 768, while the FFN hidden dimension is 3,072.

The FFN does not permanently change the model dimension to 3,072.

### 2. Assuming GELU changes tensor shape

GELU changes values, not dimensions.

For example:

```text
Before GELU: (2, 3, 3072)
After GELU:  (2, 3, 3072)
```

### 3. Forgetting the contraction layer

If the final linear layer is omitted, the output stays at 3,072 features. That no longer matches the expected 768-dimensional model representation.

### 4. Applying the linear layer to the wrong dimension

For an input shaped `(batch, sequence, features)`, `nn.Linear` uses the last dimension as `in_features`.

Use:

```python
nn.Linear(768, 3072)
```

when the input has 768 features per token.

### 5. Treating the FFN as another attention layer

The FFN does not calculate query-key similarities or combine different token positions. It transforms each token's feature vector independently.

### 6. Assuming GELU makes every negative value positive

GELU does not simply convert negative inputs into positive outputs. It can return negative values for negative inputs; those outputs generally approach zero as the input becomes very negative.

### 7. Using the exact and approximate GELU interchangeably without checking

The exact GELU and its tanh approximation are close, but they are not mathematically identical. Select the approximation deliberately when reproducing a particular model implementation.

### 8. Thinking the activation has trainable parameters

The GELU function shown here has no learned weights or biases. The two linear layers contain the trainable parameters.

## 11. Key Takeaways

- GELU means Gaussian Error Linear Unit.
- Standard GELU is \(x\Phi(x)\), where \(\Phi\) is the standard normal CDF.
- The GPT-2-style tanh approximation uses the coefficient `0.044715`.
- GELU is smooth and does not hard-zero all negative inputs.
- The GPT-2 small FFN expands 768 features to 3,072, applies GELU, and contracts back to 768.
- The FFN changes each token's features independently; it does not mix information across token positions.
- The input and output tensor shapes remain `(batch_size, sequence_length, 768)`.
- The FFN is repeated inside each Transformer block.

## 12. Glossary

| Term | Meaning |
|---|---|
| Activation function | A function applied to a neural network's intermediate values, usually to introduce non-linearity |
| CDF | Cumulative distribution function; gives the probability that a random variable is less than or equal to a value |
| GELU | Gaussian Error Linear Unit |
| ReLU | Rectified Linear Unit; returns zero for negative values and the input for non-negative values |
| FFN | Feed-forward neural network |
| Expansion | Mapping a feature vector to a larger hidden dimension |
| Contraction | Mapping the hidden representation back to the original model dimension |
| Model dimension | The feature width used for each token representation in the Transformer |
| Hidden dimension | The intermediate feature width inside the feed-forward network |
| Element-wise operation | An operation applied independently to each tensor element |
| `nn.Linear` | PyTorch module implementing a learned affine transformation |
| `nn.Sequential` | PyTorch container that applies modules in sequence |

## References

- Source transcript: **GELU Activation Function in the LLM Architecture**
- Original source: https://2outube.com/watch?v=d_PiwZe8UF4
- Related implementation context: GPT-2-style Transformer feed-forward network with a 4× hidden-dimension expansion and tanh-approximate GELU.
