# Assignment 3 Report: Sequential Instruction Tuning of a Small LLM

# Sequential Post-Training of LLMs: Instruction Tuning → JSON Specialization

## 1. Setup

**Base Model:** Llama 3.1 8B (4-bit quantized)

### Stage 1: Instruction Tuning

* Dataset: Alpaca (subset of 10,000 examples)
* Method: Supervised Fine-Tuning (SFT) using LoRA
* Objective: Improve general instruction-following capability

### Stage 2: JSON Specialization

* Dataset: Teacher-generated JSON dataset (500 prompts)
* Task Types:

  * json_extraction
  * schema_generation
  * json_classification
  * json_repair
  * tool_call_args
* Objective: Improve structured output (valid JSON generation)

---

## 2. Evaluation Methodology

We evaluate three checkpoints:

* **Checkpoint 0:** Base model (no tuning)
* **Checkpoint 1:** After Stage 1 (Alpaca tuning)
* **Checkpoint 2:** After Stage 2 (JSON tuning)

Evaluation metric:

* **JSON Validity Rate** = (# valid JSON outputs) / (total outputs)

Test set:

* 99 held-out JSON prompts

---

## 3. Results

| Checkpoint | Valid JSON | Total | Validity Rate |
| ---------- | ---------- | ----- | ------------- |
| Base Model | 23         | 99    | 23.23%        |
| Stage 1    | 51         | 99    | 51.52%        |
| Stage 2    | 51         | 99    | 51.52%        |

---

## 4. Analysis

The base model demonstrated weak structured-output capability, producing valid JSON only **23.23%** of the time.

After Stage 1 (instruction tuning on Alpaca), performance improved significantly to **51.52%**, indicating that general instruction tuning enhances formatting and structured output ability.

After Stage 2 (JSON-specific tuning), the validity rate remained **51.52%**. This suggests that:

* Stage 1 already provided strong gains in structured output
* Stage 2 did not further improve JSON validity
* However, Stage 2 successfully preserved existing performance

---

## 5. Forgetting Analysis

A key objective of this assignment is to evaluate whether sequential tuning leads to catastrophic forgetting.

Observations:

* JSON validity did **not decrease** from Stage 1 to Stage 2
* Performance remained stable at **51.52%**

Conclusion:

* No catastrophic forgetting occurred
* Stage 2 preserved previously learned structured-output capability
* However, it did not significantly enhance it further

---

## 6. Qualitative Comparison

From generated outputs:

* **Base Model:**

  * Frequently produced invalid JSON
  * Included extra text, explanations, or formatting errors

* **Stage 1 Model:**

  * Significant improvement in JSON formatting
  * More consistent structure, but still occasional errors

* **Stage 2 Model:**

  * More stable and consistent JSON formatting
  * Reduced randomness in outputs
  * Improvements were subtle compared to Stage 1

Overall:

* Stage 1 → Major improvement
* Stage 2 → Stabilization rather than improvement

---

## 7. Ablation Study

The dataset size for Stage 2 was increased from **25 examples to 500 examples**.

Effects:

* Increased diversity of structured tasks
* Better coverage of JSON formats

However:

* No improvement in JSON validity beyond Stage 1 was observed

Possible reasons:

* Model already saturated in formatting ability after Stage 1
* Teacher-generated data may not be sufficiently complex or challenging
* Hyperparameters (learning rate, training steps) may require tuning

---

## 8. Conclusion

Sequential post-training significantly improved structured output capability:

* JSON validity improved from **23.23% → 51.52%** after Stage 1

Stage 2 tuning:

* Preserved these gains
* Did not introduce catastrophic forgetting
* Did not further improve performance in this configuration

### Future Work

* Improve teacher dataset quality and complexity
* Increase difficulty of JSON tasks
* Tune hyperparameters (learning rate, epochs)
* Explore stronger supervision signals (e.g., strict schema validation loss)

---

## 9. Key Takeaways

* Instruction tuning alone provides major gains in structured output
* Sequential tuning can preserve capabilities without degradation
* Additional specialization requires careful dataset design and tuning

