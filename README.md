# NLP Assignment 2 — Email Classification

**Project Classification:** 19.0/20.0

**Group 05**
- Gabriel da Costa Filipe Carvalho (up202208939)
- Valentina Pereira Cadime (up202206262)
- Vasco Ferreira da Rocha Melo (up202207564)


## Overview

This project tackles three-class email classification (**Valid / Phishing / Spam**) using:
1. **Transformer fine-tuning** — DistilBERT, RoBERTa, CyBERT with optional LoRA
2. **LLM prompting** *(bonus)* — Zero-shot and few-shot with local Qwen models via Ollama


## Datasets

### PhishFuzzer dataset (`emails_expanded.json`)
Source: **[DataPhish/PhishFuzzer](https://github.com/DataPhish/PhishFuzzer)** — a synthetic email dataset created with LLM-based entity-seed expansion.

- ~23,000 emails labelled as **Valid**, **Phishing**, or **Spam**
- Mix of human-authored and LLM-generated emails (short / medium / long)
- Fields: `Subject`, `Body`, `Sender`, `URL`, `Type`, `Created by`, `Source`, `Motivation`
- Language-filtered to **~22,400 English emails** before use

Three processed variants are derived from this dataset:

| File | Content | Use |
|---|---|---|
| `data/cleaned/emails_body_only.csv` | Body text only | Transformer & prompting |
| `data/cleaned/emails_all_features.csv` | Subject + Sender + URLs + Body | Transformer & prompting |

### Original dataset (`original_data.pkl`)
Source: **Enron corpus** (from Assignment 1) — pre-tokenised and pre-processed for classical ML. Kept for comparison purposes; the preprocessing (lowercasing, tokenisation, no punctuation) degrades LLM and transformer performance significantly.

| File | Content |
|---|---|
| `data/cleaned/original.csv` | Pre-tokenised email text (labels: 0=Valid, 1=Phishing, 2=Spam) |

> **Disclaimer:** `scripts/stats.py` (dataset balance checker) was adapted from the [PhishFuzzer](https://github.com/DataPhish/PhishFuzzer) repository tooling.

---

## Project Structure

```
NLP_Project2/
├── config.yml                        # Prompting pipeline configuration
├── data/
│   ├── emails_expanded.json          # Raw PhishFuzzer dataset
│   ├── original_data.pkl             # Assignment 1 Enron dataset
│   └── cleaned/                      # Pre-processed CSVs
├── notebooks/
│   ├── data_cleaning.ipynb           # Language filtering & CSV generation
│   ├── transformers.ipynb            # Transformer fine-tuning & LoRA
│   ├── error_analasys.ipynb          # SHAP error analysis (best model)
│   ├── all_models_metrics.ipynb      # Classical ML vs Transformer comparison
│   └── prompting/                    # LLM prompting analysis
│       ├── model_performance_analysis.ipynb
│       ├── original_dataset_comparison.ipynb
│       ├── feature_enrichment_impact.ipynb
│       └── few_shot_k_analysis.ipynb
├── outputs/                          # Transformer training results (CSV summaries)
│   ├── {dataset}/summary.csv
│   └── LoRA/{dataset}/lora_summary.csv
├── results/
│   ├── figures/                      # Presentation figures
│   └── prompting/                    # Prompting run results (JSON)
└── scripts/
    ├── run_prompting.py              # Ollama prompting pipeline
    └── plot_hard_phishing_examples.py
```

---

## Part 1 — Transformer Fine-tuning

**Notebook:** `notebooks/transformers.ipynb`

Three transformer models fine-tuned on three dataset variants (2 epochs, lr=2e-5, 80/10/10 split on ~22,400 emails):

| Model | Description |
|---|---|
| `distilbert-base-uncased` | Fast, lightweight baseline |
| `roberta-base` | Stronger general-purpose model |
| `SynamicTechnologies/CYBERT` | Domain-specific (cybersecurity) |

**LoRA** (Low-Rank Adaptation) was additionally applied to the best-performing baseline per dataset.

### Key results (Macro-F1 on test set)

| Model | Dataset | Macro-F1 | Accuracy |
|---|---|---|---|
| **RoBERTa** | all_features | **0.9746** | 97.45% |
| DistilBERT | original | 0.9745 | 97.94% |
| RoBERTa | original | 0.9734 | 97.80% |
| RoBERTa | body_only | 0.9635 | 96.34% |
| RoBERTa + LoRA | all_features | 0.9470 | — |

---

## Part 2 — Model Comparison & Error Analysis

**Notebooks:** `notebooks/all_models_metrics.ipynb`, `notebooks/error_analasys.ipynb`

Comprehensive comparison of classical ML (from Assignment 1: SVM, Random Forest, Naive Bayes, Logistic Regression) against the transformer models above.

**Key findings:**
- On `all_features`: transformers narrowly edge classical models (+0.0016 F1)
- On `body_only`: SVM (classical) slightly outperforms transformers (-0.0096 F1)
- On `original`: transformers dominate (+0.0976 F1) — classical models benefit from bag-of-words tokenisation

Error analysis uses SHAP on RoBERTa (best model) to explain misclassifications across all six confusion pairs (e.g. Phishing→Valid, Spam→Phishing).

---

## Part 3 — Prompting with Local LLMs *(Bonus)*

Zero-shot and few-shot email classification using local LLMs via **[Ollama](https://ollama.com)**.

### 1. Install Ollama and download a model

Download and install Ollama from **https://ollama.com/download**, then pull a model:

```bash
# Recommended — good balance of speed and accuracy
ollama pull qwen2.5:7b

# Smaller / faster alternatives
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:0.5b
```

Verify available models:
```bash
ollama list
```

### 2. Configure the run

Edit `config.yml` in the project root:

```yaml
model: "qwen2.5:7b"           # ollama model name (must match `ollama list`)

dataset:
  name: "emails_body_only"    # "emails_body_only" | "emails_all_features" | "original"
  sample_size: 200             # number of emails to evaluate (null = entire dataset)
  random_seed: 42              # fixed seed — guarantees identical test set across models

prompting:
  modes:
    - zero_shot                # no examples given
    - few_shot                 # k examples per class injected into the prompt
  few_shot_k: 1                # examples per class (1 = 3 total, 3 = 9 total)

ollama:
  timeout: 120
  temperature: 0.0             # deterministic
  max_tokens: 1024
```

### 3. Run

```bash
python scripts/run_prompting.py
# or explicitly:
python scripts/run_prompting.py --config config.yml
```

Results are saved to `results/prompting/<timestamp>_<model>_<dataset>/`:
```
results/prompting/
└── 20260530_143022_qwen2_5_7b_emails_body_only/
    ├── zero_shot.json
    └── few_shot_k1.json
```

### 4. Key prompting results (Qwen on `emails_body_only`, 198 emails)

| Model | Zero-shot F1 | Few-shot k=1 F1 |
|---|---|---|
| Qwen-7b | 0.719 | 0.653 |
| Qwen-1.5b | 0.462 | 0.441 |
| Qwen-0.5b | 0.213 | 0.194 |

Best prompting result (Qwen-7b, zero-shot) vs best transformer (RoBERTa fine-tuned): **0.719 vs 0.9746** — fine-tuning vastly outperforms prompting on this task.

### 5. Analysis notebooks

All notebooks are in `notebooks/prompting/`:

| Notebook | What it analyses |
|---|---|
| `model_performance_analysis.ipynb` | Accuracy, F1, confusion matrices, latency, cross-model error overlap, prediction bias, universally hard emails — **dataset: `emails_body_only`** |
| `original_dataset_comparison.ipynb` | Performance across all 3 datasets — shows pre-tokenised `original` data degrades LLM classification |
| `feature_enrichment_impact.ipynb` | `emails_body_only` vs `emails_all_features` — effect of adding sender/URL context |
| `few_shot_k_analysis.ipynb` | Effect of k=1/2/3 few-shot examples on performance per model and class |

### 6. Main findings

1. **Model capacity is the primary driver, but prompting strategy adds meaningful gains.** Qwen-0.5b collapses to predicting a single class regardless of prompting mode. Qwen-7b benefits measurably from few-shot examples. The instruction-following capability needed for 3-class classification only emerges at sufficient scale.

2. **Body text alone is insufficient for phishing detection — metadata is the key signal.** Seven emails defeat every model and every configuration when only the body is available. These are professionally-written phishing emails impersonating UPS, Outlook, and postal services, whose body text is indistinguishable from legitimate transactional email. Sender domain and URL are the true discriminative features.
