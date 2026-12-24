# Introduction to LLM Instruction Fine-Tuning: Dataset Loading and Alpaca Prompt Format

## Table of Contents

- [1. From Pre-Training to Instruction Fine-Tuning](#1-from-pre-training-to-instruction-fine-tuning)
  - [1.1 Pre-training and the foundation model](#11-pre-training-and-the-foundation-model)
  - [1.2 Classification fine-tuning vs. instruction fine-tuning](#12-classification-fine-tuning-vs-instruction-fine-tuning)
  - [1.3 Why instruction fine-tuning is useful](#13-why-instruction-fine-tuning-is-useful)
- [2. Supervised Instruction Fine-Tuning](#2-supervised-instruction-fine-tuning)
  - [2.1 Instructions, inputs, and expected outputs](#21-instructions-inputs-and-expected-outputs)
  - [2.2 Why it is called supervised](#22-why-it-is-called-supervised)
- [3. The Instruction Dataset](#3-the-instruction-dataset)
  - [3.1 Dataset structure](#31-dataset-structure)
  - [3.2 Examples from the dataset](#32-examples-from-the-dataset)
  - [3.3 Loading the JSON dataset](#33-loading-the-json-dataset)
  - [3.4 Inspecting individual records](#34-inspecting-individual-records)
- [4. Converting Records into Alpaca Prompt Format](#4-converting-records-into-alpaca-prompt-format)
  - [4.1 Why use a consistent prompt template](#41-why-use-a-consistent-prompt-template)
  - [4.2 The Alpaca-style template](#42-the-alpaca-style-template)
  - [4.3 Handling records with an input field](#43-handling-records-with-an-input-field)
  - [4.4 Handling records without an input field](#44-handling-records-without-an-input-field)
  - [4.5 Formatting the instruction and response](#45-formatting-the-instruction-and-response)
  - [4.6 Inspecting formatted examples](#46-inspecting-formatted-examples)
- [5. Another Prompt Style: User and Assistant Messages](#5-another-prompt-style-user-and-assistant-messages)
- [6. Splitting the Dataset](#6-splitting-the-dataset)
  - [6.1 The 85% / 10% / 5% split](#61-the-85--10--5-split)
  - [6.2 Expected dataset sizes](#62-expected-dataset-sizes)
  - [6.3 A reproducible split in PyTorch](#63-a-reproducible-split-in-pytorch)
  - [6.4 Why train, validation, and test sets are separate](#64-why-train-validation-and-test-sets-are-separate)
- [7. Complete Data Preparation Example](#7-complete-data-preparation-example)
- [8. Common Mistakes and Checks](#8-common-mistakes-and-checks)
- [9. What This Stage Has and Has Not Completed](#9-what-this-stage-has-and-has-not-completed)
- [10. Key Takeaways](#10-key-takeaways)
- [11. Glossary](#11-glossary)
- [References](#references)

---

## 1. From Pre-Training to Instruction Fine-Tuning

An LLM project can be understood as a sequence of stages:

1. Prepare text data and understand the model architecture.
2. Pre-train the model so it learns to predict the next token.
3. Load or use a pre-trained foundation model.
4. Fine-tune the model for a more specific behavior or task.

This stage introduces **instruction fine-tuning**. The goal is to prepare examples that teach a pre-trained language model how to respond to instructions.

### 1.1 Pre-training and the foundation model

During pre-training, a language model learns patterns in text by predicting the next token from the preceding context. The resulting model is commonly called a **pre-trained model** or **foundation model**.

A model trained this way can generate text continuations. However, next-token prediction alone does not guarantee that the model will consistently interpret a user request as a task and produce the kind of answer the user expects.

For example, a user may ask the model to:

- Correct the grammar in a sentence.
- Convert a sentence from passive voice to active voice.
- Make a paragraph shorter.
- Change the tone of a message to sound professional.

Instruction fine-tuning provides examples of these requests paired with the desired responses.

> **Precision note:** Saying that a pre-trained model “cannot follow instructions” is too absolute. A base model may sometimes respond appropriately, but it has not necessarily been specifically trained to follow user instructions reliably. The practical distinction in this project is between learning general text patterns during pre-training and learning the requested instruction-response behavior during supervised fine-tuning.

### 1.2 Classification fine-tuning vs. instruction fine-tuning

These are two different ways to adapt a pre-trained model.

| Aspect | Classification fine-tuning | Instruction fine-tuning |
|---|---|---|
| Input | A text sample, such as an SMS message | An instruction, optionally with extra input |
| Desired output | A class label | A natural-language response |
| Example | Predict `spam` or `not spam` | Correct grammar or translate a sentence |
| Output layer/task | A classification head | Text generation using the language-model vocabulary |
| Main objective | Learn to assign the correct class | Learn to produce responses that complete instructions |

In the previous classification project, the model was adapted to predict one of two labels:

- `0`: not spam
- `1`: spam

In instruction fine-tuning, the model instead receives a request and learns to generate an expected response.

### 1.3 Why instruction fine-tuning is useful

The project aims to adapt a pre-trained model into a personal assistant. Several practical examples show why this is useful.

**Everyday text tasks**

| Instruction | Expected response |
|---|---|
| Convert 45 kilometres to metres | 45 kilometres is 45,000 metres. |
| Provide a synonym for “bright” | Radiant |
| Convert the sentence into active voice | The artist composed the song. |

**Domain-specific assistant examples**

- **E-commerce support:** A company may want an assistant to respond to questions about its return process, refunds, products, and services.
- **Healthcare administration:** An assistant may need to understand a provider's terminology and help with administrative tasks such as appointment scheduling and reminders.

These are motivating examples. The important idea is that the model is trained with examples of the behavior expected in the intended application.

Fine-tuning does not automatically guarantee that every answer will be correct. The quality and suitability of the training data still matter.

---

## 2. Supervised Instruction Fine-Tuning

**Supervised instruction fine-tuning (SFT)** trains a pre-trained language model using examples that contain a request and its desired response.

The dataset supplies the target behavior explicitly. The model is not merely given an instruction; it is also shown what a suitable answer looks like.

### 2.1 Instructions, inputs, and expected outputs

The project represents an instruction example using three fields:

| Field | Meaning | Example |
|---|---|---|
| `instruction` | What task the model should perform | `Edit the following sentence for grammar.` |
| `input` | Additional text or context needed for the task | `he go to the park every day` |
| `output` | The expected response | `He goes to the park every day.` |

The `input` field is optional. Some instructions are complete by themselves.

For example:

```json
{
  "instruction": "What is the antonym of complicated?",
  "input": "",
  "output": "The antonym of complicated is simple."
}
```

Here, the instruction already contains everything needed. No separate input text is necessary.

### 2.2 Why it is called supervised

It is called *supervised* because each training example includes an expected answer.

A simplified view is:

```text
Instruction + optional input
            |
            v
       Language model
            |
            v
     Expected response
```

The training process compares the model's generated token predictions with the desired response tokens and adjusts trainable parameters to reduce the prediction error. The actual batching, tokenization, loss calculation, and optimization steps are separate stages and are not implemented in this dataset-preparation part.

---

## 3. The Instruction Dataset

The project uses a JSON dataset containing **1,100 instruction-response records**.

Each record has an instruction, an output, and sometimes an additional input field.

### 3.1 Dataset structure

The JSON file is a list of dictionaries. Each dictionary represents one training example.

Conceptually:

```json
[
  {
    "instruction": "Edit the following sentence for grammar.",
    "input": "he go to the park every day",
    "output": "He goes to the park every day."
  },
  {
    "instruction": "What is the antonym of complicated?",
    "input": "",
    "output": "The antonym of complicated is simple."
  }
]
```

The displayed records are illustrative examples of the dataset structure; they are not intended to reproduce the entire 1,100-record dataset.

### 3.2 Examples from the dataset

Examples similar to these appear in the dataset:

**Example A — An instruction with additional input**

- Instruction: Identify the correct spelling of the following word.
- Input: `occasion`
- Output: `occasion`

The model needs both the task description and the word to operate on.

**Example B — An instruction without additional input**

- Instruction: What is the antonym of complicated?
- Input: Empty
- Output: The antonym of complicated is simple.

The instruction itself contains the complete request.

**Why the optional field matters**

A formatting function must not assume that every record has non-empty input. It should include the input section when useful and omit it when the input is empty.

### 3.3 Loading the JSON dataset

A helper called `download_and_load_file` can download a JSON file from a URL and load its records.

The dataset URL is not specified here. Therefore, the example accepts the URL as an argument instead of assuming one.

```python
import json
from pathlib import Path
from urllib.request import urlretrieve


def download_and_load_file(url: str, destination: str | Path) -> list[dict]:
    destination = Path(destination)

    # Download the file only when it is not already present.
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(url, destination)

    # Read and parse the JSON file.
    with destination.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise TypeError("The JSON dataset must contain a list of records.")

    return data
```

**How it works**

1. `Path(destination)` represents the location where the JSON file should be stored.
2. `destination.exists()` checks whether the file is already available locally.
3. `urlretrieve()` downloads the file if it is missing.
4. `json.load()` converts the JSON file into Python objects.
5. The type check verifies that the top-level JSON value is a list.

Example use:

```python
DATASET_URL = "REPLACE_WITH_THE_DATASET_URL"
data = download_and_load_file(
    DATASET_URL,
    "instruction-data.json"
)

print("Number of records:", len(data))
```

Replace the placeholder with the actual dataset URL from the project resources. The expected dataset size for this project is **1,100 records**.

### 3.4 Inspecting individual records

After loading the data, inspect individual entries before formatting them.

```python
print("Dataset size:", len(data))

print("\nExample with an input:")
print(data[50])

print("\nExample without an input:")
print(data[999])
```

Python list indexing starts at zero. Therefore, `data[50]` accesses the item at index 50, which is the 51st item in ordinary counting.

Inspecting records helps confirm that:

- The JSON file loaded successfully.
- The data is a list of dictionaries.
- The expected keys are present.
- Some examples have a non-empty `input`.
- Other examples have an empty or missing `input`.

A small validation function can catch malformed records early:

```python
def validate_records(records: list[dict]) -> None:
    required_fields = {"instruction", "output"}

    for index, entry in enumerate(records):
        if not isinstance(entry, dict):
            raise TypeError(f"Record {index} is not a dictionary.")

        missing = required_fields - entry.keys()
        if missing:
            raise ValueError(
                f"Record {index} is missing required fields: {missing}"
            )

        if not isinstance(entry["instruction"], str):
            raise TypeError(f"Record {index}: instruction must be text.")

        if not isinstance(entry["output"], str):
            raise TypeError(f"Record {index}: output must be text.")

        if "input" in entry and not isinstance(entry["input"], str):
            raise TypeError(f"Record {index}: input must be text.")
```

This validation is an additional defensive check. The core workflow is to load the dataset and inspect selected records.

---

## 4. Converting Records into Alpaca Prompt Format

The raw JSON structure is convenient for storing data, but the model needs a consistent text sequence as its input.

The project converts the `instruction`, optional `input`, and expected `output` into an **Alpaca-style prompt**.

### 4.1 Why use a consistent prompt template

Consider two raw records:

```text
Instruction: Correct the grammar.
Input: she walk to school.
Output: She walks to school.
```

```text
Instruction: Give an antonym of complicated.
Input:
Output: Simple.
```

A prompt template turns both records into a predictable structure. This makes the task description and optional context explicit.

The template is a convention, not a special model layer. Its purpose is to provide the model with text in a consistent arrangement.

### 4.2 The Alpaca-style template

The selected Alpaca-style template uses the following wording:

```text
Below is an instruction that describes a task, paired with an input
that provides further context. Write a response that appropriately
completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}
```

The fields have clear roles:

- `### Instruction:` introduces the task.
- `### Input:` provides additional context when it exists.
- `### Response:` marks where the expected answer begins.

The `###` headings are ordinary text markers in the prompt. They are not Python syntax or special neural-network layers.

### 4.3 Handling records with an input field

Suppose a record contains:

```python
entry = {
    "instruction": "Identify the correct spelling of the following word.",
    "input": "occasion",
    "output": "The correct spelling is occasion."
}
```

The prompt portion becomes:

```text
Below is an instruction that describes a task, paired with an input
that provides further context. Write a response that appropriately
completes the request.

### Instruction:
Identify the correct spelling of the following word.

### Input:
occasion

### Response:
```

The desired response is added after the response marker:

```text
The correct spelling is occasion.
```

The complete training text is the prompt followed by the expected response.

### 4.4 Handling records without an input field

Some instructions are self-contained. For these examples, the input section should be omitted rather than printing an unnecessary empty section.

For example:

```python
entry = {
    "instruction": "What is the antonym of complicated?",
    "input": "",
    "output": "The antonym of complicated is simple."
}
```

The prompt portion becomes:

```text
Below is an instruction that describes a task. Write a response
that appropriately completes the request.

### Instruction:
What is the antonym of complicated?

### Response:
```

The desired response is:

```text
The antonym of complicated is simple.
```

The important rule is:

- If `input` contains text, include the input section.
- If `input` is empty or missing, omit the input section.

### 4.5 Formatting the instruction and response

The following implementation separates the prompt from the expected response. This makes it easy to inspect either part and to construct the complete example.

```python
def format_input(entry: dict) -> str:
    instruction = entry["instruction"].strip()
    input_text = entry.get("input", "").strip()

    if input_text:
        prompt = (
            "Below is an instruction that describes a task, paired "
            "with an input that provides further context. "
            "Write a response that appropriately completes the request."
            "\n\n### Instruction:\n"
            f"{instruction}"
            "\n\n### Input:\n"
            f"{input_text}"
        )
    else:
        prompt = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request."
            "\n\n### Instruction:\n"
            f"{instruction}"
        )

    return prompt + "\n\n### Response:\n"


def format_example(entry: dict) -> str:
    prompt = format_input(entry)
    response = entry["output"].strip()

    return prompt + response
```

**What each function does**

| Function | Responsibility |
|---|---|
| `format_input()` | Builds the instruction prompt and ends at the response marker |
| `format_example()` | Adds the expected output to create the complete training text |

The call to `entry.get("input", "")` is important. It returns an empty string when the key is missing, so the formatting function can handle both kinds of record.

The `.strip()` method removes unnecessary whitespace at the beginning and end of each field. It does not remove meaningful words from the text.

### 4.6 Inspecting formatted examples

Test both kinds of records:

```python
example_with_input = format_example(data[50])
example_without_input = format_example(data[999])

print("Example with input:\n")
print(example_with_input)

print("\nExample without input:\n")
print(example_without_input)
```

At this point, each record has been converted from structured JSON fields into a single text sequence containing:

1. The task instruction.
2. Optional context.
3. The response marker.
4. The expected response.

This complete text sequence is what the next data-preparation stages will tokenize and organize into batches.

---

## 5. Another Prompt Style: User and Assistant Messages

An alternative format organizes examples as **user** and **assistant** messages.

In the user/assistant approach, the instruction and optional input are combined into the user message, while the expected answer becomes the assistant message.

For example:

```text
User:
Identify the correct spelling of the following word: occasion.

Assistant:
The correct spelling is occasion.
```

The conceptual difference is:

| Alpaca-style format | User/assistant-style format |
|---|---|
| Has separate instruction and optional input sections | Combines the request and context into the user message |
| Uses a response marker | Uses an assistant-message marker or role |
| Represents a task using a textual template | Represents a conversation using message roles |

The label for this second format is ambiguous: it appears as “53” and is associated with Microsoft, but that wording is not enough to identify a formal format name confidently. This note therefore uses the descriptive term **user/assistant-style format** rather than guessing.

The project proceeds with Alpaca-style formatting because that is the convention selected for this dataset-preparation stage. Experimenting with the alternative format is also encouraged.

---

## 6. Splitting the Dataset

After formatting, the dataset is divided into three subsets:

- Training data
- Testing data
- Validation data

The selected split uses the following proportions.

### 6.1 The 85% / 10% / 5% split

| Subset | Proportion | Purpose |
|---|---:|---|
| Training | 85% | Used to update the model during fine-tuning |
| Testing | 10% | Kept for a final evaluation after model development |
| Validation | 5% | Used to monitor performance and guide model-development decisions |

The split is described in the order **training, testing, validation**.

### 6.2 Expected dataset sizes

The dataset contains 1,100 records.

Training set:

$$
1100 \times 0.85 = 935
$$

Testing set:

$$
1100 \times 0.10 = 110
$$

Validation set:

$$
1100 \times 0.05 = 55
$$


| Subset | Number of records |
|---|---:|
| Training | 935 |
| Testing | 110 |
| Validation | 55 |
| **Total** | **1,100** |

The counts add up to the complete dataset:

$$
935 + 110 + 55 = 1100
$$

### 6.3 A reproducible split in PyTorch

The following is one reproducible PyTorch implementation of the stated split proportions.

```python
import torch
from torch.utils.data import random_split

total_size = len(data)

train_size = int(0.85 * total_size)
test_size = int(0.10 * total_size)
validation_size = total_size - train_size - test_size

train_data, test_data, validation_data = random_split(
    data,
    [train_size, test_size, validation_size],
    generator=torch.Generator().manual_seed(123)
)

print("Training records:", len(train_data))
print("Testing records:", len(test_data))
print("Validation records:", len(validation_data))
```

For 1,100 records, the expected output is:

```text
Training records: 935
Testing records: 110
Validation records: 55
```

**How it works**

1. `len(data)` obtains the total number of records.
2. The first two sizes are calculated from the stated percentages.
3. The validation size receives the remaining records, preventing rounding from accidentally changing the total.
4. `random_split()` randomly assigns records to the three subsets.
5. `manual_seed(123)` makes the random split reproducible. Using the same data order and seed produces the same assignment.

`random_split()` returns PyTorch `Subset` objects. They refer to the original data rather than creating three unrelated copies of every record.

This code is a reproducible implementation of the stated split proportions.

### 6.4 Why train, validation, and test sets are separate

The three subsets have different roles.

**Training set**

The model learns from these examples. Its trainable parameters are updated using the training data.

**Validation set**

The validation set helps monitor how the model performs on examples that are not used for parameter updates. It can help guide development choices.

**Test set**

The test set is held back for a final evaluation. Repeatedly using test results to make development decisions weakens the test set's role as an independent estimate.

The split only works as intended when the roles remain separate. Do not use the test set as if it were additional training data.

---

## 7. Complete Data Preparation Example

This section combines the main operations from the stage into one sequence:

1. Load the JSON records.
2. Check the dataset size and structure.
3. Format each record using the Alpaca-style template.
4. Split the formatted examples into training, testing, and validation subsets.

The dataset URL is intentionally a placeholder because the project material summarized here does not specify the actual URL.

```python
import json
import torch

from pathlib import Path
from urllib.request import urlretrieve
from torch.utils.data import random_split


def download_and_load_file(url: str, destination: str | Path) -> list[dict]:
    destination = Path(destination)

    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(url, destination)

    with destination.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise TypeError("Expected the JSON file to contain a list.")

    return data


def validate_records(records: list[dict]) -> None:
    for index, entry in enumerate(records):
        if not isinstance(entry, dict):
            raise TypeError(f"Record {index} must be a dictionary.")

        if "instruction" not in entry or "output" not in entry:
            raise ValueError(
                f"Record {index} must contain instruction and output."
            )

        if not isinstance(entry["instruction"], str):
            raise TypeError(f"Record {index}: instruction must be a string.")

        if not isinstance(entry["output"], str):
            raise TypeError(f"Record {index}: output must be a string.")

        if "input" in entry and not isinstance(entry["input"], str):
            raise TypeError(f"Record {index}: input must be a string.")


def format_input(entry: dict) -> str:
    instruction = entry["instruction"].strip()
    input_text = entry.get("input", "").strip()

    if input_text:
        prompt = (
            "Below is an instruction that describes a task, paired "
            "with an input that provides further context. "
            "Write a response that appropriately completes the request."
            "\n\n### Instruction:\n"
            f"{instruction}"
            "\n\n### Input:\n"
            f"{input_text}"
        )
    else:
        prompt = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request."
            "\n\n### Instruction:\n"
            f"{instruction}"
        )

    return prompt + "\n\n### Response:\n"


def format_example(entry: dict) -> str:
    return format_input(entry) + entry["output"].strip()


# Replace this placeholder with the actual dataset URL.
DATASET_URL = "REPLACE_WITH_THE_DATASET_URL"

data = download_and_load_file(
    DATASET_URL,
    "instruction-data.json"
)

validate_records(data)

print("Number of records:", len(data))

formatted_data = [
    format_example(entry)
    for entry in data
]

print("\nFormatted example:\n")
print(formatted_data[0])


# Split the formatted examples.
total_size = len(formatted_data)

train_size = int(0.85 * total_size)
test_size = int(0.10 * total_size)
validation_size = total_size - train_size - test_size

train_data, test_data, validation_data = random_split(
    formatted_data,
    [train_size, test_size, validation_size],
    generator=torch.Generator().manual_seed(123)
)

print("\nSplit sizes:")
print("Training:", len(train_data))
print("Testing:", len(test_data))
print("Validation:", len(validation_data))
```

**Important implementation notes**

- Replace the dataset URL placeholder before running the script.
- The formatted examples are still strings. They have not yet been tokenized into token IDs.
- The code splits the already formatted records, so each subset contains complete instruction-response examples.
- The split is random and reproducible with the fixed seed. It does not perform stratification.
- The next stage is to organize the variable-length instruction examples into batches by tokenizing and padding them.

---

## 8. Common Mistakes and Checks

| Mistake | Why it is a problem | Better approach |
|---|---|---|
| Assuming every record has non-empty `input` | Some instructions are self-contained | Use `entry.get("input", "")` and check whether it is empty |
| Forgetting the expected `output` | The supervised target is missing | Validate that every record has an output |
| Combining fields in an inconsistent order | The model sees a different prompt structure across examples | Use one consistent template |
| Including an empty input section unnecessarily | Creates inconsistent or noisy formatting | Omit the input section when no input exists |
| Splitting by percentages without checking counts | Rounding can leave records unassigned or over-assign them | Calculate the final subset as the remainder |
| Using the test set during model development | The test result becomes less independent | Use training and validation for development; reserve testing for final evaluation |
| Treating a formatted string as tokenized input | Text and token IDs are different representations | Tokenize the formatted text in the next data-preparation stage |

### A quick data-preparation checklist

- [ ] The JSON file loads successfully.
- [ ] The dataset contains the expected 1,100 records.
- [ ] Every record has an `instruction` and an `output`.
- [ ] The `input` field may be empty or absent.
- [ ] Both input-present and input-absent examples format correctly.
- [ ] The formatted text contains the response marker.
- [ ] The split sizes add up to the complete dataset.
- [ ] Training, validation, and testing subsets remain separate.

---

## 9. What This Stage Has and Has Not Completed

### Completed in this stage

- Established why instruction fine-tuning is used after pre-training.
- Distinguished classification fine-tuning from instruction fine-tuning.
- Introduced supervised instruction fine-tuning.
- Loaded and inspected a JSON instruction dataset containing 1,100 examples.
- Worked with `instruction`, optional `input`, and expected `output` fields.
- Converted records into the selected Alpaca-style prompt structure.
- Handled examples both with and without additional input.
- Split the examples into 85% training, 10% testing, and 5% validation data.

### Not yet covered in this stage

This stage ends after dataset downloading, formatting, and splitting. It does not yet implement:

- Tokenizing the formatted text.
- Converting tokens into model input IDs.
- Padding or truncating sequences to a consistent length.
- Building training batches and data loaders.
- Loading the model for this instruction-fine-tuning run.
- Computing the training loss or updating model parameters.

These are separate next steps. Formatting creates the text examples; it does not by itself prepare tensors for model training.

---

## 10. Key Takeaways

1. **Pre-training and instruction fine-tuning serve different purposes.** Pre-training teaches general language patterns; instruction fine-tuning teaches the model to respond to task requests using examples.
2. **SFT requires expected responses.** Each training record provides an instruction and its target output, with optional additional input.
3. **The dataset contains 1,100 records.** Its three main fields are `instruction`, `input`, and `output`.
4. **Prompt formatting creates a consistent structure.** The project uses an Alpaca-style template with instruction, optional input, and response sections.
5. **The input field is optional.** The formatter should omit the input section when it is empty or missing.
6. **The split is 85% / 10% / 5%.** For 1,100 records, that produces 935 training, 110 testing, and 55 validation records.
7. **Formatting is not tokenization.** The examples are still text until a tokenizer converts them into token IDs in the next stage.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **Foundation model** | A model pre-trained on broad data that can be adapted to more specific tasks |
| **Pre-training** | Training a language model to learn general text patterns, commonly using next-token prediction |
| **Fine-tuning** | Further training a pre-trained model for a particular task or behavior |
| **Instruction fine-tuning** | Fine-tuning with examples that pair task instructions with desired responses |
| **SFT** | Supervised fine-tuning; training with examples that provide the expected target output |
| **Instruction** | The task or action the model is asked to perform |
| **Input** | Optional context or text the instruction operates on |
| **Output** | The expected response associated with the instruction |
| **Prompt template** | A consistent text structure used to arrange the instruction and context |
| **Alpaca format** | An instruction-prompt convention with explicit instruction, optional input, and response sections |
| **Training set** | Examples used to update model parameters |
| **Validation set** | Held-out examples used to monitor and guide model development |
| **Test set** | Held-out examples reserved for final evaluation |
| **Tokenization** | Converting text into token IDs that a model can process |
| **Padding** | Adding tokens so sequences in a batch have a compatible length |

---

## References

- Source: *Introduction to LLM Instruction Fine-Tuning | Loading Dataset | Alpaca Prompt Format*
- [Original source](https://2outube.com/watch?v=1bLhvqZzdaQ)
