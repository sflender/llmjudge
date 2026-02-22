# LLM Judge Evaluation Pipeline

An end-to-end pipeline for evaluating how well an LLM can act as a relevance judge on TREC Deep Learning 2019 passage ranking data, measured with Cohen's Kappa against human ground-truth labels.

---

## Overview

Given a query and a passage, the LLM is asked to assign a relevance grade (0–3). The predicted grades are compared to official TREC human assessments using Cohen's Kappa. The pipeline also includes a prompt sensitivity experiment that measures how much Kappa varies across 20 different phrasings of the same instruction.

---

## Setup

**Requirements:** Python 3.9+

```bash
python -m venv .venv
source .venv/bin/activate
pip install openai pandas numpy scikit-learn tqdm matplotlib seaborn ir_datasets
```

Set your OpenAI API key:

```bash
export OPENAI_API_KEY=sk-...
```

---

## Dataset

The pipeline uses the **TREC Deep Learning 2019** passage ranking dataset via [`ir_datasets`](https://ir-datasets.com/). It contains 43 queries with human relevance judgments over MS MARCO passages on a 4-point scale:

| Grade | Meaning |
|-------|---------|
| 0 | Irrelevant — passage has nothing to do with the query |
| 1 | Related — same topic but does **not** answer the query |
| 2 | Highly relevant — directly answers the query |
| 3 | Perfectly relevant — complete, precise answer |

Download the dataset (first run fetches ~1 GB MS MARCO corpus, cached afterwards):

```bash
python download_dataset.py
```

This saves `data/dataset.csv` with 645 query-passage-relevance triples (up to 15 per query, balanced across relevance levels).

---

## Running the Pipeline

```bash
python pipeline.py --model o3-mini --sample-size 50 --no-reuse
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `gpt-4o-mini` | OpenAI model to use |
| `--sample-size` | `50` | Number of pairs to judge (stratified sample) |
| `--no-reuse` | off | Force fresh judgments (ignore cached results) |

**Output files** (all prefixed `results/run_YYYYMMDD_HHMMSS_`):

| File | Contents |
|------|---------|
| `_judgments.csv` | Per-pair query, passage, ground truth, LLM prediction |
| `_metrics.json` | Full metrics dict (kappa, accuracy, confusion matrix) |
| `_report.txt` | Human-readable evaluation report |
| `_confusion_matrix.png` | Heatmap of predicted vs ground-truth grades |

**Supported models** — the pipeline auto-detects model family and adjusts API parameters accordingly:

- Standard chat: `gpt-4o-mini`, `gpt-4o`
- GPT-5.x: `gpt-5`, `gpt-5.2`, `gpt-5.1`, etc.
- Reasoning: `o3-mini`, `o3`, `o4-mini` (uses `max_completion_tokens`, omits `temperature`)

---

## Prompt Sensitivity Experiment

Measures how much Cohen's Kappa varies across 20 different phrasings of the relevance judging instruction, keeping the model and sample fixed.

```bash
python prompt_sensitivity.py
```

Results and a sorted bar chart are saved to `results/prompt_sensitivity_o3-mini/`.

To change the model or sample size, edit the config block at the top of `prompt_sensitivity.py`:

```python
MODEL        = "o3-mini"
SAMPLE_SIZE  = 50
PAIR_WORKERS = 20   # concurrent API threads per prompt
```

---

## File Reference

| File | Purpose |
|------|---------|
| `download_dataset.py` | Fetch TREC DL 2019 dataset via `ir_datasets` |
| `llm_judge.py` | `LLMJudge` class — calls OpenAI API, handles retries and model quirks |
| `kappa_evaluation.py` | `KappaEvaluator` class — Cohen's Kappa, confusion matrix, report |
| `pipeline.py` | End-to-end orchestrator with timestamped run IDs |
| `prompt_sensitivity.py` | 20-prompt sensitivity sweep with threaded API calls and sorted bar chart |

---

## Key Findings

### 1. o3-mini outperforms gpt-5.2 on relevance judging

Evaluated on the same 50 stratified TREC DL 2019 pairs:

| Model | κ unweighted | κ quadratic weighted | Accuracy |
|-------|-------------|---------------------|----------|
| **o3-mini** | **0.364** | **0.723** | **52%** |
| gpt-5.2 | 0.283 | 0.664 | 46% |

The reasoning model (o3-mini) outperforms the newer chat model on every metric. This is consistent with the literature: structured step-by-step reasoning aligns better with the nuanced 0/1/2/3 TREC scale than pure chat-style generation. Upgrading to a newer model version is not a reliable substitute for choosing the right model *family* for the task.

---

### 2. Prompt wording has a larger impact than model choice

Running 20 prompt paraphrases with o3-mini on a fixed 50-sample:

| Metric | Value |
|--------|-------|
| Best prompt (P11 — academic TREC-style) | κ_quad = **0.569** |
| Worst prompt (P02 — 3-line minimal) | κ_quad = **0.346** |
| Range across 20 prompts | **0.223** |
| Std across 20 prompts | **0.051** |

The range across prompts (0.22) is **~4× larger** than the gap between o3-mini and gpt-5.2 (0.06). In other words, prompt engineering has more leverage than model selection for this task.

**What separates good prompts from bad ones:**

- **Winners** (P11_academic, P14_verbose, P01_baseline) all explicitly define the grade 1 vs grade 2 boundary — "topically related but does *not* answer" vs "directly answers the query". This is the hardest distinction for the model to make without guidance.
- **Losers** (P02_minimal, P10_terse) give no guidance on that boundary, causing the model to collapse grades 1 and 2 into a single bucket internally, which inflates disagreement with the ground truth.
- **"Strict judge" framing** (P05) also performs well, matching how TREC annotators are trained: default conservative, require evidence to assign a higher grade.

**Practical recommendation:** Combine formal grade definitions (P11-style) with an explicit conservative-default instruction (P05-style). Based on the trend, a hybrid prompt would likely push κ_quad above 0.60.
