# Evaluating a Fine-Tuned LLM Using Ollama

## Table of Contents

- [1. Overview](#1-overview)
- [2. Why LLM Evaluation Is Different](#2-why-llm-evaluation-is-different)
- [3. The Three Evaluation Approaches](#3-the-three-evaluation-approaches)
  - [3.1 MMLU benchmark](#31-mmlu-benchmark)
  - [3.2 Human preference comparison](#32-human-preference-comparison)
  - [3.3 LLM-as-a-judge](#33-llm-as-a-judge)
- [4. Project Setup and Evaluation Data](#4-project-setup-and-evaluation-data)
- [5. Inspect a Few Test Examples](#5-inspect-a-few-test-examples)
- [6. Extract Responses for the Entire Test Set](#6-extract-responses-for-the-entire-test-set)
  - [6.1 Why remove the prompt from the generated text](#61-why-remove-the-prompt-from-the-generated-text)
  - [6.2 Save responses as JSON](#62-save-responses-as-json)
- [7. Save and Reload the Fine-Tuned Model](#7-save-and-reload-the-fine-tuned-model)
- [8. Install and Run Ollama](#8-install-and-run-ollama)
  - [8.1 Start the Llama 3 evaluator](#81-start-the-llama-3-evaluator)
  - [8.2 Verify the local Ollama service](#82-verify-the-local-ollama-service)
- [9. Call Ollama from Python](#9-call-ollama-from-python)
- [10. Build the LLM-Judge Prompt](#10-build-the-llm-judge-prompt)
- [11. Score the Test Responses](#11-score-the-test-responses)
  - [11.1 Example scores from the transcript](#111-example-scores-from-the-transcript)
  - [11.2 Calculate the average score](#112-calculate-the-average-score)
- [12. Interpreting the Results](#12-interpreting-the-results)
- [13. Ways to Improve the Fine-Tuned Model](#13-ways-to-improve-the-fine-tuned-model)
- [14. Important Limitations of LLM-as-a-Judge](#14-important-limitations-of-llm-as-a-judge)
- [15. Complete Evaluation Workflow](#15-complete-evaluation-workflow)
- [16. Common Mistakes](#16-common-mistakes)
- [17. Key Takeaways](#17-key-takeaways)
- [18. Glossary](#18-glossary)
- [References](#references)

---

## 1. Overview

Fine-tuning is not the final step in building a useful language model. After fine-tuning, we must evaluate whether the model actually follows instructions and produces appropriate answers on data it did not train on.

This project uses two different models for two different jobs:

1. **Fine-tuned GPT-2 Medium (355 million parameters):** the model being evaluated. It generates responses to test instructions.
2. **Llama 3 8B through Ollama:** a separate evaluator model. It compares each generated response with the expected answer and assigns a score.

Ollama is used here to run the evaluator model for inference. The GPT-2 model was fine-tuned separately using the PyTorch training workflow; Ollama is not performing that training in this project.

### Where this stage fits in the project

The instruction fine-tuning workflow has three broad stages:

| Stage | Work completed |
|---|---|
| Data preparation | Download and format instruction examples, tokenize and batch them, create DataLoaders |
| Fine-tuning | Load pre-trained GPT-2 weights and optimize the model on instruction-response data |
| Evaluation | Generate test responses, inspect them, score them, and compare the results |

The dataset contains 1,100 instruction/input/output examples. The split used in the project is:

| Split | Percentage | Examples |
|---|---:|---:|
| Training | 85% | 935 |
| Test | 10% | 110 |
| Validation | 5% | 55 |

The test split is kept separate from training so it can provide an estimate of how the model responds to examples it did not train on.

---

## 2. Why LLM Evaluation Is Different

For a classification problem, evaluation can often compare a predicted class with one known label. For example, a spam classifier predicts either `spam` or `not spam`, so the prediction can be checked directly against the correct label.

Instruction-following tasks are more complicated because many different sentences can be correct answers to the same instruction.

**Example**

- Instruction: Rewrite “The car is very fast” using a simile.
- Reference answer: “The car is as fast as lightning.”
- Another valid answer: “The car is as fast as a bullet.”

The second answer does not exactly match the reference, but it still follows the instruction and expresses the intended comparison. Exact string matching would incorrectly treat it as wrong.

This means evaluation should consider meaning and task completion, not just whether the generated text is identical to the reference answer.

A useful evaluation process has three parts:

1. Extract the fine-tuned model's generated responses.
2. Inspect response quality qualitatively.
3. Assign quantitative scores to make comparison easier.

---

## 3. The Three Evaluation Approaches

The transcript introduces three broad approaches for evaluating instruction-tuned language models.

### 3.1 MMLU benchmark

**MMLU** means *Massive Multitask Language Understanding*. It evaluates a model across a broad range of academic and professional subject areas, including science, humanities, social sciences, and other domains.

The benchmark discussed in the transcript covers 57 subjects. A model is tested on benchmark questions, its answers are compared with the known answers, and an aggregate score is calculated.

**What it tells us:** how well a model handles a broad collection of knowledge and reasoning questions.

**What it does not tell us by itself:** whether the model performs well on every instruction-following task in a particular application. A broad benchmark and a project-specific test set answer different questions.

### 3.2 Human preference comparison

In human evaluation, people inspect answers generated by one or more models and judge which responses are more useful, correct, clear, or appropriate.

For example, a reviewer may compare two answers to the same instruction and prefer the one that follows the request more accurately.

**Advantage:** people can notice nuance, usefulness, and contextual problems that a simple automatic metric may miss.

**Limitation:** human review takes time, and different reviewers may disagree.

### 3.3 LLM-as-a-judge

In this approach, a separate language model evaluates the response generated by the model being tested.

The evaluator receives:

- The instruction and any input context.
- The expected/reference answer.
- The fine-tuned model's response.

It then judges how well the generated response satisfies the request and assigns a score. In this project, the evaluator is Llama 3 8B running locally through Ollama.

**Why use it:** it automates much of the comparison and can evaluate answers that are semantically correct without being word-for-word identical to the reference.

**Important:** an LLM judge is another model making a judgment. Its score is not an objective ground truth. It can make mistakes, favour certain styles, or produce different scores across runs.

---

## 4. Project Setup and Evaluation Data

The fine-tuned model was trained on the training split. Evaluation is then performed on the held-out test split.

Each original test example contains fields similar to:

```python
{
    "instruction": "Rewrite the sentence using a simile.",
    "input": "The car is very fast.",
    "output": "The car is as fast as lightning."
}
```

The `input` field may be empty for tasks that do not need extra context. The `output` field stores the expected response.

After generation, a new field called `model_response` is added:

```python
{
    "instruction": "Rewrite the sentence using a simile.",
    "input": "The car is very fast.",
    "output": "The car is as fast as lightning.",
    "model_response": "The car is as fast as a bullet."
}
```

The transcript saves these records in a separate JSON file, referred to as `instruction-data-with-response.json`. Keeping the reference output and generated response together makes inspection and scoring easier.

---

## 5. Inspect a Few Test Examples

Before scoring every test example, inspect a small sample. The transcript first looks at three test records to understand how the fine-tuned model behaves.

The examples illustrate why qualitative evaluation is useful:

| Task | Expected response | Fine-tuned model response | Qualitative observation |
|---|---|---|---|
| Rewrite a sentence using a simile | “The car is as fast as lightning.” | “The car is as fast as a bullet.” | The wording differs, but the response follows the instruction and is semantically reasonable. |
| Identify the cloud associated with thunderstorms | Cumulonimbus | A long, inaccurate description of thunderstorms | The response does not directly answer the question. |
| Name the author of *Pride and Prejudice* | Jane Austen | George Bernard Shaw | The response is factually incorrect. |

The transcript reports that the fine-tuned model had been trained for one epoch because of hardware limitations. This is context for the reported results, not a general recommendation to use only one epoch.

### Why inspect before scoring?

Manual inspection helps identify failure patterns:

- A model may repeat the input instead of applying the requested transformation.
- A model may produce a fluent but irrelevant answer.
- A model may confidently provide an incorrect fact.
- A model may produce a different but valid answer.

A single numerical score can hide these differences. Keep example-level inspection alongside aggregate results.

---

## 6. Extract Responses for the Entire Test Set

The next step is to generate one response for every instruction in the test split and save those responses.

The high-level process is:

1. Read one record from the test dataset.
2. Format its instruction and optional input using the same prompt template used during fine-tuning.
3. Convert the prompt to token IDs.
4. Generate new tokens with the fine-tuned GPT-2 model.
5. Remove the original prompt tokens from the generated sequence.
6. Decode only the newly generated tokens into text.
7. Store that text in the record's `model_response` field.
8. Repeat for the remaining test records.

### 6.1 Why remove the prompt from the generated text

Autoregressive generation commonly returns the original prompt followed by the newly generated tokens.

For example:

```text
Full generated sequence:
[ prompt tokens ][ newly generated response tokens ]
```

We only want the second part when saving a model response. If the input prompt contains 42 tokens, then the newly generated sequence begins after position 42.

```python
# input_ids has shape (1, prompt_length).
# generated_ids contains the prompt followed by new tokens.
new_token_ids = generated_ids[:, input_ids.shape[1]:]
```

The slice starts at the prompt length and selects the new tokens only.

### 6.2 Save responses as JSON

The example below follows the structure described in the transcript. It assumes that the project already defines the GPT-2 generation helper and token conversion helpers used in the earlier stages.

```python
import json
import torch


def generate_test_responses(
    test_data,
    model,
    tokenizer,
    device,
    max_new_tokens=128,
    context_size=1024,
):
    """Generate and attach one model response to each test example."""
    model.eval()
    results = []

    for entry in test_data:
        # Use the same instruction template used during fine-tuning.
        prompt = format_input(entry)
        input_ids = text_to_token_ids(prompt, tokenizer).to(device)

        with torch.no_grad():
            generated_ids = generate(
                model=model,
                idx=input_ids,
                max_new_tokens=max_new_tokens,
                context_size=context_size,
            )

        # Keep only tokens generated after the input prompt.
        new_token_ids = generated_ids[:, input_ids.shape[1]:]
        model_response = token_ids_to_text(new_token_ids, tokenizer).strip()

        # Copy the record so that the original test data is not mutated.
        result = dict(entry)
        result["model_response"] = model_response
        results.append(result)

    return results


# Generate responses for all records in the held-out test split.
test_results = generate_test_responses(
    test_data=test_data,
    model=model,
    tokenizer=tokenizer,
    device=device,
)

# Save the records with both reference answers and model responses.
output_path = "instruction-data-with-response.json"
with open(output_path, "w", encoding="utf-8") as file:
    json.dump(test_results, file, ensure_ascii=False, indent=2)
```

**How this code works**

- `model.eval()` switches the model to evaluation mode. It disables training-only behaviour such as dropout.
- `torch.no_grad()` avoids storing gradient information during inference, which saves memory.
- `format_input(entry)` builds the prompt from the instruction and optional input.
- `generate(...)` is the generation helper from the earlier GPT-2 project stages.
- `generated_ids[:, input_ids.shape[1]:]` removes the prompt tokens and retains only newly generated tokens.
- `token_ids_to_text(...)` converts the new token IDs back to readable text.
- `dict(entry)` copies the record before adding `model_response`.
- `json.dump(...)` writes all records to a JSON file.

**Expected record structure after this step:**

```json
{
  "instruction": "Rewrite the sentence using a simile.",
  "input": "The car is very fast.",
  "output": "The car is as fast as lightning.",
  "model_response": "The car is as fast as a bullet."
}
```

The exact generated response will depend on the checkpoint, decoding settings, and model implementation.

---

## 7. Save and Reload the Fine-Tuned Model

Fine-tuning can take substantial time and compute. Saving the model weights avoids having to repeat training every time a notebook session ends.

The transcript saves the model's `state_dict`:

```python
import torch

model_path = "gpt2-medium-355M-sft.pth"
torch.save(model.state_dict(), model_path)
```

To load the weights in a later session, first recreate the same GPT-2 architecture and then load the saved state dictionary:

```python
state_dict = torch.load(
    model_path,
    map_location=device,
    weights_only=True,
)
model.load_state_dict(state_dict)
model.to(device)
model.eval()
```

**Meaning of the important arguments**

- `state_dict()` returns the model's learned parameters.
- `torch.save(...)` writes those parameters to disk.
- `map_location=device` maps the tensors to the selected device, such as CPU or CUDA.
- `load_state_dict(...)` copies the saved parameters into the model architecture.
- `model.eval()` prepares the restored model for inference.

The architecture must match the saved weights. A GPT-2 Medium checkpoint cannot be loaded into an incompatible model architecture with different parameter shapes.

**Scope of this checkpoint:** saving only `model.state_dict()` stores the model parameters. It does not, by itself, preserve the optimizer state, training epoch, scheduler state, or other information needed to resume an interrupted training run exactly. A full training-resume checkpoint would need to save those items separately.

---

## 8. Install and Run Ollama

Ollama is the local model runner used for the evaluator in this project. The transcript uses the Llama 3 8B instruction-tuned model.

### 8.1 Start the Llama 3 evaluator

Install Ollama for your operating system using the official [Ollama download page](https://ollama.com/download). Then start the Llama 3 model from a terminal:

```bash
ollama run llama3
```

The first run downloads the model files if they are not already present. In the transcript, the downloaded model occupied approximately 4.7 GB. Treat that as the size observed in that setup, not a universal storage requirement: the exact size depends on the model variant and quantization.

On systems where the local server is not already running, the service can be started with:

```bash
ollama serve
```

The transcript describes starting the service first on Windows and then running the model. On desktop installations, Ollama may already start its local service when the application opens.

Once the model is running, you can send it a simple prompt in the terminal to check that it responds.

### 8.2 Verify the local Ollama service

Ollama exposes a local HTTP API. The following small Python check verifies that the local tags endpoint is reachable:

```python
import requests


def is_ollama_running(base_url="http://localhost:11434"):
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        response.raise_for_status()
        return True
    except requests.RequestException:
        return False


print("Ollama running:", is_ollama_running())
```

Install the `requests` package if it is not already available:

```bash
python -m pip install requests
```

This command runs pip through the Python interpreter selected by `python`. It installs the HTTP client library used by the status-check example.

A `True` result means the local endpoint answered the request. It does not prove that the specific model tag is downloaded; check the available models or try a short query as well.

---

## 9. Call Ollama from Python

Instead of typing every evaluation prompt into a terminal, the notebook can send requests to Ollama through its Python library.

Install or update the library:

```bash
python -m pip install -U ollama
```

Then define a helper function:

```python
from ollama import chat


def query_model(prompt, model_name="llama3"):
    """Send one prompt to a local Ollama model and return its text."""
    response = chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        options={"temperature": 0},
    )
    return response.message.content.strip()
```

**How it works**

- `chat(...)` sends a chat request to the local Ollama service.
- `model_name` selects the evaluator model. The transcript uses `llama3`.
- `messages` contains the prompt to be evaluated.
- `temperature=0` requests less sampling variation. It does not guarantee perfectly identical outputs in every environment.
- `response.message.content` contains the evaluator's generated text.

Test the connection with a simple prompt:

```python
reply = query_model("Explain instruction fine-tuning in one sentence.")
print(reply)
```

If this call fails, check that Ollama is running, that the requested model has been downloaded, and that the model name matches the installed tag.

---

## 10. Build the LLM-Judge Prompt

The evaluator must compare the instruction, the expected answer, and the fine-tuned model's response.

A simple prompt following the transcript's method is:

```text
Given the instruction and the correct output, score the model response.

Instruction and input:
{instruction_and_input}

Correct output:
{reference_answer}

Model response:
{model_response}

Assign a score from 0 to 100, where 100 is the best score.
```

The score should reflect whether the response satisfies the instruction and whether its content is correct. Exact wording should not be required when another answer is semantically valid.

To make the result easier to process automatically, ask the evaluator to return an integer only:

```text
Return only one integer from 0 to 100. Do not include an explanation or any other text.
```

The transcript first demonstrates detailed written feedback, then changes the prompt to request an integer score only so a score can be collected for each test example.

### A more explicit scoring rubric

The transcript's prompt asks for a score but does not define a detailed rubric. For more consistent experiments, a project can define criteria before running the judge. For example:

| Criterion | What to check |
|---|---|
| Instruction compliance | Did the response perform the requested task? |
| Correctness | Is the answer factually or logically correct? |
| Relevance | Does it answer the actual question without unrelated material? |
| Completeness | Does it include the information needed to satisfy the instruction? |

This rubric is an implementation refinement, not a reported part of the original experiment. Keep the same rubric and evaluator model when comparing different model checkpoints.

---

## 11. Score the Test Responses

Once the JSON file contains the instruction, reference output, and generated model response, each record can be sent to the evaluator.

```python
import re


def build_judge_prompt(entry):
    instruction_and_input = format_input(entry)

    return f"""You are evaluating an instruction-following language model.

Compare the candidate response with the reference answer while considering the instruction and input.
A response may be correct even when its wording differs from the reference.
Score task compliance, correctness, relevance, and completeness.

Instruction and input:
{instruction_and_input}

Reference answer:
{entry['output']}

Candidate response:
{entry['model_response']}

Return only one integer from 0 to 100. 100 is the best score.
"""


def extract_integer_score(text):
    match = re.search(r"\b(100|[1-9]?\d)\b", text)
    if match is None:
        raise ValueError(f"No valid 0-100 score found in evaluator output: {text!r}")
    return int(match.group(1))


def score_test_responses(records, evaluator_model="llama3"):
    scored_records = []

    for entry in records:
        prompt = build_judge_prompt(entry)
        judge_text = query_model(prompt, model_name=evaluator_model)
        score = extract_integer_score(judge_text)

        result = dict(entry)
        result["judge_score"] = score
        scored_records.append(result)

    return scored_records


scored_results = score_test_responses(
    test_results,
    evaluator_model="llama3",
)
```

The code uses one judge request per record. This can take time, especially when the evaluator model runs on a CPU. The transcript only ran three examples during its demonstration because of local hardware limitations, then described a separate function for evaluating the full test set on stronger hardware.

### 11.1 Example scores from the transcript

The transcript reports the following scores for its three illustrated examples:

| Example | Model response summary | Llama 3 judge score | Reason given |
|---|---|---:|---|
| Simile | “The car is as fast as a bullet.” | 85/100 | The simile is valid and conveys speed, although the reference wording is more evocative. |
| Thunderstorm cloud | Gives an inaccurate general description instead of naming the cloud | 20/100 | It does not directly identify cumulonimbus and includes inaccurate details. |
| Author of *Pride and Prejudice* | Says George Bernard Shaw | 0/100 | The answer is factually incorrect; the author is Jane Austen. |

These are reported outputs from the example run, not guaranteed scores that every local installation will reproduce.

### 11.2 Calculate the average score

After scoring all records, calculate the mean judge score:

```python
import json

scores = [entry["judge_score"] for entry in scored_results]

if not scores:
    raise ValueError("No scores were produced; the test result list is empty.")

average_score = sum(scores) / len(scores)
print(f"Average judge score: {average_score:.2f}/100")

with open("instruction-data-with-scores.json", "w", encoding="utf-8") as file:
    json.dump(scored_results, file, ensure_ascii=False, indent=2)
```

The average is a compact summary of the evaluator's judgments. It should be interpreted together with the individual records and the evaluation method.

---

## 12. Interpreting the Results

The transcript reports that evaluating the entire test set produced an average LLM-judge score just above 50/100. It also describes the model's evaluation accuracy as approximately 55% in its discussion of the examples.

These values should not be treated as interchangeable:

- **Average judge score** is the mean of subjective scores assigned by Llama 3.
- **Accuracy** normally requires a defined rule for deciding whether an answer is correct or incorrect. The transcript does not fully define how its approximate 55% figure is converted from the judged responses.

The transcript also notes that Ollama's outputs are not entirely deterministic, so scores may vary slightly between runs.

A score just above 50 indicates that the model still makes a meaningful number of mistakes. It is a baseline for future experiments, not proof that the model is ready for deployment.

### What the example results teach us

- A different answer can still be correct. The simile answer using “bullet” is not identical to the reference using “lightning,” but it follows the instruction.
- A fluent answer can still be irrelevant or incorrect. The thunderstorm response sounds explanatory but does not name the required cloud.
- Factual questions need factual checking. Naming the wrong author is a clear failure even if the sentence is grammatically well formed.

---

## 13. Ways to Improve the Fine-Tuned Model

The transcript suggests several directions for improving the GPT-2 fine-tuning results.

### 1. Experiment with training hyperparameters

Try changing:

- Learning rate.
- Batch size.
- Number of epochs.

The transcript's GPT-2 Medium experiment was trained for one epoch because of compute limitations. It reports that additional training changed the example response, but more epochs are not automatically better. Monitor validation performance to detect overfitting.

### 2. Increase the training dataset size

The project uses 1,100 instruction examples, with 85% (935 examples) assigned to training. The transcript suggests trying a larger instruction dataset, including the Stanford Alpaca dataset, which it describes as containing around 52,000 examples.

More data can provide more varied instruction patterns, but dataset quality and relevance matter as much as raw quantity.

### 3. Experiment with prompt formats

The project uses the Alpaca prompt template. Other instruction formats can be tested, but the format used during training should be consistent with the format used when prompting the model at inference time.

### 4. Try a larger base model

The experiment uses GPT-2 Medium with approximately 355 million parameters. The transcript suggests larger GPT-2 variants when sufficient compute is available.

A larger model requires more memory and compute. Larger size alone does not guarantee better task-specific results.

### 5. Explore parameter-efficient fine-tuning

The transcript mentions **LoRA** as a parameter-efficient fine-tuning approach. Instead of updating every model parameter, LoRA trains a smaller set of added parameters while keeping much of the original model fixed.

This can reduce the trainable parameter count and make experimentation more practical. LoRA is introduced here as a further study direction; it is not implemented in this evaluation workflow.

---

## 14. Important Limitations of LLM-as-a-Judge

LLM-as-a-judge is useful for scaling evaluation, but it should not be mistaken for a perfectly objective metric.

### Scores depend on the judge

A different evaluator model or a different prompt may assign different scores to the same response.

### Scores may vary between runs

The transcript explicitly notes that Ollama's scores are not entirely deterministic. A temperature of zero can reduce sampling variation, but it does not guarantee identical outputs across model/runtime configurations.

### The judge may make its own mistakes

The evaluator can misunderstand the task, overlook an error, or reward a plausible-sounding but incorrect answer. It should not be treated as an infallible source of truth.

### The reference answer may not be the only valid answer

The simile example demonstrates why exact string matching is unsuitable for many generation tasks. Evaluation should judge the meaning and instruction compliance, not merely lexical similarity.

### Average scores can hide individual failures

Two models can have similar average scores but very different failure patterns. Preserve per-example scores and manually inspect a sample of high-scoring and low-scoring responses.

### Recommended practice

Use the LLM judge as one evaluation signal alongside human review and task-specific tests. When comparing model versions, keep the test set, judge model, prompt, and scoring criteria fixed.

---

## 15. Complete Evaluation Workflow

```text
Fine-tuned GPT-2 model
        |
        v
Held-out test dataset
        |
        v
Format each instruction and input
        |
        v
Generate a completion with GPT-2
        |
        v
Remove the original prompt tokens
        |
        v
Save instruction + input + reference + model response
        |
        v
Send reference and candidate response to Llama 3 via Ollama
        |
        v
Receive a score from 0 to 100
        |
        v
Save per-example scores and calculate the mean
        |
        v
Inspect failures and plan the next experiment
```

This separates the model being evaluated from the model doing the evaluation:

- GPT-2 generates the candidate answer.
- Llama 3 judges the candidate answer.
- The evaluation script stores and summarizes the judge's output.

---

## 16. Common Mistakes

| Mistake | Why it causes trouble | Better approach |
|---|---|---|
| Evaluating on training examples | The result does not measure performance on unseen examples. | Use the held-out test split for final evaluation. |
| Comparing strings exactly | Different wording may express the same correct answer. | Compare task compliance and meaning. |
| Keeping the prompt in `model_response` | The saved response contains the input instead of only the completion. | Slice generated token IDs after the prompt length. |
| Using the fine-tuned model as its own judge | The evaluation is not independent of the model being tested. | Use a separate evaluator and include human review. |
| Treating the judge score as ground truth | The evaluator can be inconsistent or incorrect. | Treat scores as one signal and inspect examples. |
| Reporting only the average | An average hides particular error types. | Save per-example results and inspect failures. |
| Forgetting to save model weights | A closed session may force training to be repeated. | Save the model `state_dict` after fine-tuning. |
| Loading weights into a different architecture | Parameter shapes or names may not match. | Recreate the same model configuration before loading. |
| Assuming Ollama is fine-tuning GPT-2 | In this workflow Ollama runs the evaluator model for inference. | Fine-tune GPT-2 in the PyTorch training code; use Ollama for judge inference. |

---

## 17. Key Takeaways

1. Fine-tuning must be followed by evaluation; a lower training loss alone does not prove that responses are useful.
2. Instruction-following evaluation is more difficult than classification because multiple outputs may be valid.
3. The project introduces MMLU, human preference comparison, and LLM-as-a-judge as evaluation approaches.
4. Extract and save generated responses for every record in the held-out test set.
5. Remove prompt tokens before saving the generated response.
6. Ollama runs Llama 3 locally to act as the evaluator model in this workflow.
7. The judge scores examples from 0 to 100, and the scores can be averaged for a summary.
8. The reported average score is only a baseline; inspect individual errors and treat LLM-judge scores as subjective.
9. Save the fine-tuned GPT-2 model weights so the model can be restored later.
10. Improve performance through controlled experiments with data quantity and quality, training hyperparameters, prompt format, model size, and parameter-efficient fine-tuning.

---

## 18. Glossary

| Term | Meaning |
|---|---|
| Fine-tuning | Further training a pre-trained model on a more specific dataset or task. |
| Instruction fine-tuning | Training a language model on instruction and desired-response examples so it learns to follow requests. |
| Test set | Held-out examples used to estimate performance after model development. |
| Reference answer | The expected answer stored in the dataset for comparison. |
| Candidate response | The answer generated by the model being evaluated. |
| Qualitative evaluation | Human-readable inspection of whether an answer is useful, relevant, and correct. |
| Quantitative evaluation | Representing performance using numerical measures or scores. |
| MMLU | Massive Multitask Language Understanding, a benchmark covering many subject areas. |
| Human preference evaluation | People compare model answers and express which answer they prefer. |
| LLM-as-a-judge | Using one language model to evaluate the output of another model. |
| Ollama | A tool for running language models locally and accessing them through a local API. |
| Inference | Using an already-trained model to generate outputs. |
| `state_dict` | A PyTorch mapping containing a model's parameters and persistent buffers. |
| LoRA | Low-Rank Adaptation, a parameter-efficient fine-tuning technique. |
| Determinism | Whether repeated runs under the same conditions produce the same result. |

---

## References

- Source transcript: **Evaluating fine-tuned LLM using Ollama** — [2outube transcript](https://2outube.com/watch?v=7m2jV7BOFkA)
- Official Ollama documentation: [Quickstart](https://docs.ollama.com/quickstart)
- Ollama model page: [Llama 3](https://ollama.com/library/llama3)
- Ollama local runtime and API examples: [Ollama documentation](https://docs.ollama.com/)

