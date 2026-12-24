# Introduction to LLM Fine-Tuning

## Table of Contents

- [1. Where Fine-Tuning Fits in the LLM Lifecycle](#1-where-fine-tuning-fits-in-the-llm-lifecycle)
- [2. What Fine-Tuning Means](#2-what-fine-tuning-means)
- [3. Why Fine-Tuning Is Useful](#3-why-fine-tuning-is-useful)
  - [3.1 A Domain-Specific Chatbot](#31-a-domain-specific-chatbot)
  - [3.2 A Model That Answers Questions About Publications](#32-a-model-that-answers-questions-about-publications)
- [4. Two Fine-Tuning Setups](#4-two-fine-tuning-setups)
  - [4.1 Instruction Fine-Tuning](#41-instruction-fine-tuning)
  - [4.2 Classification Fine-Tuning](#42-classification-fine-tuning)
  - [4.3 Comparing the Two Setups](#43-comparing-the-two-setups)
- [5. Parameter-Efficient Fine-Tuning: LoRA and QLoRA](#5-parameter-efficient-fine-tuning-lora-and-qlora)
- [6. The Hands-On Task: SMS Spam Classification](#6-the-hands-on-task-sms-spam-classification)
- [7. Understanding the SMS Spam Collection Dataset](#7-understanding-the-sms-spam-collection-dataset)
- [8. Loading and Inspecting the Dataset](#8-loading-and-inspecting-the-dataset)
- [9. Balancing the Classes](#9-balancing-the-classes)
- [10. Converting Labels into Numeric Values](#10-converting-labels-into-numeric-values)
- [11. Splitting into Training, Validation, and Test Sets](#11-splitting-into-training-validation-and-test-sets)
- [12. Saving the Processed Splits as CSV Files](#12-saving-the-processed-splits-as-csv-files)
- [13. What Happens in the Next Fine-Tuning Stages](#13-what-happens-in-the-next-fine-tuning-stages)
- [14. Important Implementation Notes](#14-important-implementation-notes)
- [15. Key Takeaways](#15-key-takeaways)
- [16. Glossary](#16-glossary)
- [References](#references)

---

## 1. Where Fine-Tuning Fits in the LLM Lifecycle

Building an LLM application can be viewed as three broad stages:

1. **Architecture and data preparation:** understand tokenization, embeddings, attention, Transformer blocks, and how training examples are prepared.
2. **Pre-training:** train the model on a large and broad text corpus so it learns general language patterns. This stage also includes evaluating the model and loading existing pre-trained weights.
3. **Fine-tuning:** continue training a pre-trained model on data prepared for a more specific task or behavior.

Pre-training gives a model broad language capabilities. Fine-tuning adapts an already-trained model to a narrower objective.

```text
General training data
        |
        v
  Pre-trained LLM
        |
        | Additional task-specific training data
        v
   Fine-tuning
        |
        v
  Task-adapted model
```

The important point is that fine-tuning starts with an existing model. It does not normally start with randomly initialized weights.

## 2. What Fine-Tuning Means

**Fine-tuning** is the additional training of a pre-trained model on a smaller, task-specific or domain-specific dataset so that the model adapts to the desired task or behavior.

During pre-training, the model's parameters have already been optimized on a broad dataset. During fine-tuning, training continues and some or all of those parameters are updated using new examples.

A simplified view is:

$$
\text{Pre-trained parameters}
\xrightarrow{\text{additional training}}
\text{Fine-tuned parameters}
$$

The word *additional* matters: the model reuses what it learned during pre-training and adjusts its parameters using the new dataset.

## 3. Why Fine-Tuning Is Useful

A general-purpose pre-trained model may not automatically follow a particular organization's task requirements, output format, or writing style. Additional task-specific training can help adapt its behavior.

Examples include:

- A company-specific assistant trained for a well-defined workflow.
- An educational application adapted to the organization's task examples.
- A chatbot trained on examples of a particular writing style or tone.
- A classifier that predicts whether a message is spam or not spam.

Fine-tuning is useful when the desired behavior can be demonstrated through training examples. The resulting behavior still needs to be evaluated; fine-tuning does not guarantee factual correctness or eliminate hallucinations.

### 3.1 A Domain-Specific Chatbot

Imagine a person has a website containing articles, publications, talks, and other written material. They want a chatbot whose responses resemble the style used in those materials.

A possible fine-tuning dataset could contain examples that demonstrate the desired response style. Training on those examples can adjust the model's response patterns.

The intended change is not simply that the model knows the website exists. The goal is to adapt how it responds—for example, its tone, phrasing, or preferred answer structure.

### 3.2 A Model That Answers Questions About Publications

Another example is a chatbot that responds to questions about a researcher's publications. Examples related to the publications can be used to adapt the model to that task.

The dataset must represent the behavior expected from the model. A collection of documents by itself is not automatically a complete fine-tuning dataset; training examples need to connect inputs with the desired outputs.

## 4. Two Fine-Tuning Setups

The transcript introduces two broad setups:

1. Instruction fine-tuning.
2. Classification fine-tuning.

They can produce related-looking outputs, but they structure the task differently.

### 4.1 Instruction Fine-Tuning

In **instruction fine-tuning**, each training example includes an instruction that tells the model what operation to perform.

Examples:

**Spam detection with an instruction**

```text
Instruction: Read the following message and answer YES if it is spam
or NO if it is not spam.

Input: Congratulations! You have won a free prize. Claim now.

Target: YES
```

**Translation with an instruction**

```text
Instruction: Translate the following sentence into German.

Input: Good morning. How are you?

Target: Guten Morgen. Wie geht es dir?
```

The instruction is part of the input. The model learns to produce an output that follows it.

Because instruction fine-tuning can cover many different operations—such as classification, translation, and summarization—the training examples may need to represent a broader range of tasks.

### 4.2 Classification Fine-Tuning

In **classification fine-tuning**, the model receives an input and predicts one label from a predefined set of classes. The input does not need to contain a natural-language instruction describing the task.

For spam classification, the classes are:

- `ham`: not spam.
- `spam`: spam.

Example:

```text
Input: Congratulations! You have won a free prize. Claim now.

Target class: spam
```

Other possible classification tasks include sentiment classification, where a text is assigned a category such as positive, negative, or neutral.

A common classification architecture adds a task-specific classification head to the model. The head maps the model's representation to class scores. The transcript previews this architectural change but does not implement it in this data-preparation stage.

### 4.3 Comparing the Two Setups

| Aspect | Instruction fine-tuning | Classification fine-tuning |
|---|---|---|
| Input | Instruction plus task input | Task input |
| Target | Usually a generated response or instructed output | One class label |
| Example | “Translate this into German” | Predict spam or ham |
| Task range | Can cover several instruction-following tasks | Usually a defined set of classes |
| Output design | Language-model output tokens | Class scores or class label |

The distinction is about how the task is represented and how the model is trained to produce its output. Both approaches update a model using task-specific examples.

## 5. Parameter-Efficient Fine-Tuning: LoRA and QLoRA

Full fine-tuning can require substantial memory because many model parameters and their gradients need to be handled during training.

**Parameter-efficient fine-tuning (PEFT)** reduces this cost by updating a smaller set of parameters while keeping much of the original model fixed.

The transcript briefly introduces two methods:

### LoRA

**LoRA (Low-Rank Adaptation)** adds trainable low-rank matrices to selected model layers. Instead of updating the entire original weight matrix, training updates the smaller adapter matrices.

A simplified representation is:

$$
W' = W + \Delta W
$$

where:

- $W$ is the original pre-trained weight matrix.
- $\Delta W$ is a learned low-rank update represented using smaller matrices.
- $W'$ is the effective weight used by the adapted layer.

The original model weights can remain frozen while the adapter parameters are trained.

### QLoRA

**QLoRA** combines quantization of the base model weights with trainable LoRA adapters. Quantization stores the frozen base weights at lower numerical precision, reducing memory use; the adapter parameters are still trained.

The central idea is to make adaptation more practical when memory is limited.

> **Terminology note:** LoRA and QLoRA are parameter-efficient training methods. They are not restricted to instruction fine-tuning; similar adapter techniques can also be used with other fine-tuning objectives, including classification.

## 6. The Hands-On Task: SMS Spam Classification

The practical task is to fine-tune an LLM for binary classification:

- **Input:** an SMS message.
- **Output:** whether the message is spam or not spam.

The work is organized into stages:

```text
1. Download and preprocess the dataset
                  |
                  v
2. Create DataLoaders
                  |
                  v
3. Initialize the LLM and load pre-trained weights
                  |
                  v
4. Modify the model for classification
                  |
                  v
5. Implement evaluation utilities
                  |
                  v
6. Fine-tune and evaluate the model
                  |
                  v
7. Use the fine-tuned model on new messages
```

This transcript covers the introductory concepts and the first data-preparation stage: downloading, inspecting, balancing, encoding labels, splitting, and saving the dataset.

## 7. Understanding the SMS Spam Collection Dataset

The dataset comes from the **UCI Machine Learning Repository** and is known as the SMS Spam Collection dataset. It contains SMS messages labeled as `ham` or `spam`.

The transcript reports these counts:

| Class | Meaning | Number of messages |
|---|---|---:|
| `ham` | Not spam | 4,825 |
| `spam` | Spam | 747 |
| **Total** | | **5,572** |

The dataset is imbalanced because it contains substantially more ham messages than spam messages.

### What does `ham` mean?

In this dataset, `ham` is the label for a legitimate, non-spam message. It is the opposite class of `spam`.

### Why does class imbalance matter?

If one class is much more common than another, a model can appear accurate by favoring the majority class. For example, a model that predicts `ham` for every message would be correct for many examples in this dataset, but it would fail to detect spam.

The dataset is balanced in this educational workflow so the two classes have equal representation during the experiment.

## 8. Loading and Inspecting the Dataset

The dataset is stored as a tab-separated file. Each row contains a label and a message.

The following example assumes the dataset has already been downloaded and extracted. The transcript discusses download and extraction, but its central data-processing steps begin after the file is available locally.

```python
from pathlib import Path
import pandas as pd

# Update this path to the location of your extracted dataset file.
data_path = Path("SMS Spam Collection/SMSSpamCollection")

if not data_path.exists():
    raise FileNotFoundError(
        f"Dataset file not found: {data_path}. "
        "Download and extract the SMS Spam Collection first."
    )

# The original SMS Spam Collection file is tab-separated and has no header.
df = pd.read_csv(
    data_path,
    sep="\t",
    header=None,
    names=["label", "text"],
)

print(df.head())
print("Dataset shape:", df.shape)
print("Class counts:")
print(df["label"].value_counts())
```

### Explanation

- `Path` represents the dataset file location.
- `exists()` checks whether the file is present before trying to read it.
- `sep="\t"` tells pandas that columns are separated by tab characters.
- `header=None` indicates that the file does not contain a header row.
- `names` supplies readable column names: `label` and `text`.
- `value_counts()` counts how many rows belong to each class.

Expected class counts according to the transcript:

```text
ham     4825
spam     747
```

The dataset contains 5,572 rows in total.

## 9. Balancing the Classes

The workflow keeps all 747 spam messages and randomly selects 747 ham messages. The two subsets are then combined.

Before balancing:

```text
ham  = 4,825
spam =   747
```

After balancing:

```text
ham  = 747
spam = 747
Total = 1,494
```

### Python implementation

```python
# Separate the two classes.
ham_df = df[df["label"] == "ham"]
spam_df = df[df["label"] == "spam"]

# Randomly select as many ham messages as there are spam messages.
ham_balanced_df = ham_df.sample(
    n=len(spam_df),
    random_state=123,
)

# Combine the selected ham messages with all spam messages.
balanced_df = pd.concat(
    [ham_balanced_df, spam_df],
    ignore_index=True,
)

# Shuffle the combined rows so the classes are mixed.
balanced_df = balanced_df.sample(
    frac=1,
    random_state=123,
).reset_index(drop=True)

print(balanced_df["label"].value_counts())
print("Balanced dataset shape:", balanced_df.shape)
```

### How the code works

1. Filter the original DataFrame into ham and spam subsets.
2. Use `sample()` to select 747 ham rows at random.
3. Use `concat()` to combine the selected ham rows with all spam rows.
4. Use `sample(frac=1)` to shuffle all rows. `frac=1` means sample 100% of the rows.
5. Use `reset_index(drop=True)` to create a clean sequential index.

The fixed `random_state` makes the random sampling reproducible: running the same code with the same data and library behavior selects the same rows.

## 10. Converting Labels into Numeric Values

Machine-learning models generally work with numeric targets. The string labels are therefore mapped to integers:

| Text label | Numeric label |
|---|---:|
| `ham` | `0` |
| `spam` | `1` |

```python
label_map = {
    "ham": 0,
    "spam": 1,
}

balanced_df["label"] = balanced_df["label"].map(label_map)

print(balanced_df.head())
print(balanced_df["label"].value_counts())
```

This is a simple label-encoding operation. It creates a numeric target for each message; it does not convert the message text into GPT token IDs.

These are two different mappings:

- **Class-label mapping:** `ham -> 0`, `spam -> 1`.
- **Text tokenization:** converts the message into a sequence of token IDs from the model's tokenizer.

The class label tells the classifier which category is correct. Token IDs represent the text that the model reads.

## 11. Splitting into Training, Validation, and Test Sets

After balancing and label encoding, the dataset is divided into three subsets:

| Split | Fraction | Approximate number of rows |
|---|---:|---:|
| Training | 70% | 1,045 |
| Validation | 10% | 149 |
| Test | 20% | 300 |
| **Total** | **100%** | **1,494** |

The transcript's reported counts are 1,045 training rows, 149 validation rows, and 300 test rows. These add up to 1,494.

### Purpose of each split

**Training set**

Used to update the model parameters during fine-tuning.

**Validation set**

Used during development to monitor model performance and guide decisions such as hyperparameter selection. It should not be used as the final unbiased performance estimate.

**Test set**

Held back until evaluation so it can provide an assessment on examples that were not used for training or model-selection decisions.

### Python implementation

The following two-stage split produces the approximate 70% / 10% / 20% sizes reported in the transcript. Stratification helps preserve the class proportions in each subset.

```python
from sklearn.model_selection import train_test_split

# First separate 70% for training and 30% for temporary evaluation data.
train_df, temp_df = train_test_split(
    balanced_df,
    train_size=0.70,
    random_state=123,
    stratify=balanced_df["label"],
)

# Split the remaining 30% into 10% validation and 20% test.
# Two-thirds of the temporary set goes to test; one-third goes to validation.
val_df, test_df = train_test_split(
    temp_df,
    test_size=2 / 3,
    random_state=123,
    stratify=temp_df["label"],
)

print("Training rows:", len(train_df))
print("Validation rows:", len(val_df))
print("Test rows:", len(test_df))
print("Total rows:", len(train_df) + len(val_df) + len(test_df))
```

For 1,494 rows, the split sizes are expected to be approximately 1,045, 149, and 300. Exact results can depend on rounding behavior and the split implementation.

### Verify the splits

```python
split_total = len(train_df) + len(val_df) + len(test_df)

assert split_total == len(balanced_df), "Some rows are missing or duplicated."
assert set(train_df.index).isdisjoint(val_df.index)
assert set(train_df.index).isdisjoint(test_df.index)
assert set(val_df.index).isdisjoint(test_df.index)

print("All rows are assigned to exactly one split.")

print("\nTraining class counts:")
print(train_df["label"].value_counts())

print("\nValidation class counts:")
print(val_df["label"].value_counts())

print("\nTest class counts:")
print(test_df["label"].value_counts())
```

Checking the total and ensuring the splits do not overlap are useful data-pipeline checks. Inspecting the class counts also confirms that both categories are represented in each split.

## 12. Saving the Processed Splits as CSV Files

The train, validation, and test DataFrames are saved separately so they can be reused by later stages of the project.

```python
output_dir = Path("processed_data")
output_dir.mkdir(parents=True, exist_ok=True)

train_df.to_csv(output_dir / "train.csv", index=False)
val_df.to_csv(output_dir / "validation.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)

print("Saved processed dataset splits to:", output_dir.resolve())
```

### Why save three separate files?

- The training file is used to construct training batches.
- The validation file is used to monitor performance during development.
- The test file is kept for final evaluation.
- Saving the files makes the preprocessing stage reusable and prevents the need to repeat the same operations every time.

`index=False` prevents pandas from writing the DataFrame index as an extra CSV column.

## 13. What Happens in the Next Fine-Tuning Stages

The transcript outlines the remaining work but does not implement it in this part of the project.

### Stage 1: Create DataLoaders

Convert the processed datasets into objects that can provide batches of message inputs and their corresponding labels.

### Stage 2: Initialize the model and load pre-trained weights

Create the GPT model with a configuration compatible with the selected pre-trained checkpoint, then load the pre-trained weights.

### Stage 3: Modify the model for classification

Adapt the end of the architecture so that the model produces class scores rather than next-token predictions. The transcript previews adding a classification neural network and a two-class output.

### Stage 4: Implement evaluation utilities

Create functions to evaluate the model on validation and test data.

### Stage 5: Fine-tune and evaluate

Train the task-specific model using the training split, monitor validation performance, and evaluate the final model on held-out test data.

### Stage 6: Use the model on new messages

Pass unseen SMS messages through the fine-tuned classifier and obtain a predicted class.

## 14. Important Implementation Notes

### 14.1 Balancing by Downsampling Changes the Dataset

The described workflow randomly removes most ham examples so the classes become equal in size. This is convenient for a small educational experiment, but it discards legitimate messages.

A balanced dataset also has a different class distribution from a real SMS inbox, where spam may be much less common. Therefore, performance measured on this balanced test set may not reflect performance in a real deployment environment. For a production classifier, preserve a representative test distribution or separately evaluate on data that reflects the expected real-world class frequencies.

### 14.2 Split Before You Use the Test Set

The test set should remain untouched while training and tuning decisions are made. Repeatedly checking test performance and changing the model based on it turns the test set into part of the development process.

### 14.3 A Classification Head Produces Scores

The transcript previews adding a final neural network that produces two class outputs. In a typical PyTorch implementation, the final layer returns **logits** with shape `(batch_size, 2)`. `nn.CrossEntropyLoss` expects these raw logits and integer class targets; it applies the required log-softmax computation internally. An explicit softmax is generally used when probabilities are needed for display or inference, not before the training loss.

Illustrative shape only:

```python
import torch
import torch.nn as nn

batch_size = 8
hidden_size = 768
num_classes = 2

# A simple classification head mapping one representation per message
# to two class scores: ham (0) and spam (1).
classification_head = nn.Linear(hidden_size, num_classes)

message_representations = torch.randn(batch_size, hidden_size)
class_logits = classification_head(message_representations)

print(class_logits.shape)  # torch.Size([8, 2])
```

This small example illustrates the output head only. It is not the complete fine-tuning model, and the transcript does not yet specify how the GPT sequence representation is selected for classification.

### 14.4 Fine-Tuning Is Not a Guaranteed Solution to Hallucinations

Fine-tuning can improve task behavior when the training examples teach the desired behavior. It does not guarantee that every answer will be correct or that hallucinations will disappear. Evaluation on carefully prepared held-out data is still necessary.

### 14.5 Fine-Tuning and Retrieval Solve Different Problems

Fine-tuning changes model parameters. When an application mainly needs access to a changing collection of private documents, retrieval-based methods can be a better fit because the documents can be retrieved at response time instead of being memorized in model weights. The transcript focuses on fine-tuning; this distinction is useful when choosing an architecture for a real application.

## 15. Key Takeaways

- Fine-tuning is additional training of a pre-trained model on task-specific examples.
- Instruction fine-tuning teaches a model to follow instructions and produce requested outputs.
- Classification fine-tuning trains a model to predict one of a fixed set of classes.
- LoRA and QLoRA are parameter-efficient approaches that reduce the number of model parameters that need to be updated or stored at full precision.
- The SMS Spam Collection dataset contains 4,825 ham and 747 spam messages according to the transcript.
- The educational workflow downsamples ham to 747 examples, producing a balanced dataset of 1,494 messages.
- The balanced dataset is split into approximately 70% training, 10% validation, and 20% test data.
- Labels are encoded as `ham = 0` and `spam = 1`.
- The processed splits are saved as separate CSV files for reuse.
- The model architecture, DataLoaders, training loop, and final evaluation are later stages, not part of the data-preparation implementation described here.

## 16. Glossary

| Term | Meaning |
|---|---|
| Pre-training | Training a model on a broad dataset to learn general patterns. |
| Fine-tuning | Continuing training of a pre-trained model on task-specific data. |
| Domain-specific data | Data associated with a particular subject, organization, or application. |
| Instruction fine-tuning | Training on examples that include instructions and desired responses. |
| Classification fine-tuning | Training a model to predict labels from a fixed class set. |
| PEFT | Parameter-efficient fine-tuning; methods that update a limited subset of parameters. |
| LoRA | Low-Rank Adaptation; trains low-rank adapter updates to selected model weights. |
| QLoRA | LoRA combined with quantization of the frozen base model weights. |
| SMS Spam Collection | A dataset of SMS messages labeled as spam or ham. |
| Ham | A legitimate, non-spam message. |
| Class imbalance | A dataset condition in which some classes have many more examples than others. |
| Downsampling | Reducing the number of examples from a class, often by random selection. |
| Label encoding | Mapping class names to numeric identifiers. |
| Training set | Data used to update model parameters. |
| Validation set | Data used to monitor and tune a model during development. |
| Test set | Held-out data used for final evaluation. |
| DataLoader | A PyTorch utility that provides dataset examples in batches. |
| Logits | Raw, unnormalized scores produced by a model before softmax. |
| Classification head | The final model component that maps a representation to class scores. |
| Hallucination | A generated claim that is unsupported or incorrect. |

## References

- **Source:** Introduction to LLM Finetuning | Python Coding with hands-on-example — https://2outube.com/watch?v=yZpy_hsC1bE
