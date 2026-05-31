# NLP Assignment 2

Group 05:
- Gabriel da Costa Filipe Carvalho (up202208939)
- Valentina Pereira Cadime (up202206262)
- Vasco Ferreira da Rocha Melo (up202207564)

---

## Prompting with Local LLMs (Bonus)

Zero-shot and few-shot email classification using local LLMs via [Ollama](https://ollama.com).

### 1. Install Ollama and download a model

Download and install Ollama from **https://ollama.com/download**, then pull a model:

```bash
# Recommended — good balance of speed and accuracy
ollama pull qwen2.5:7b

# Smaller / faster alternatives
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:0.5b
```

Verify available models at any time:
```bash
ollama list
```

### 2. Configure the run

Edit `config.yml` in the project root:

```yaml
model: "qwen2.5:7b"          # ollama model name (must match `ollama list`)

dataset:
  name: "emails_body_only"   # "emails_body_only" | "emails_all_features" | "original"
  sample_size: 200            # number of emails to evaluate (null = entire dataset)
  random_seed: 42             # fixed seed — guarantees identical test set across models

prompting:
  modes:
    - zero_shot               # no examples given
    - few_shot                # k examples per class injected into the prompt
  few_shot_k: 1               # examples per class (1 = 3 total, 3 = 9 total)

ollama:
  timeout: 120                # seconds per request
  temperature: 0.0            # 0 = deterministic
  max_tokens: 1024
```

**Datasets:**

| Name | Content |
|---|---|
| `emails_body_only` | Email body text only |
| `emails_all_features` | Body + Subject + Sender address + URLs |
| `original` | Assignment 1 dataset (pre-tokenised, degraded for LLMs) |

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

Each record in the JSON includes the true label, predicted label, raw model response, parse errors, API errors, and latency.

### 4. Analyse results — notebooks

All analysis notebooks are in `notebooks/prompting/`:

| Notebook | What it analyses |
|---|---|
| `model_performance_analysis.ipynb` | Accuracy, F1, confusion matrices, latency, cross-model error overlap, prediction bias, and universally hard emails across all models and modes |
| `original_dataset_comparison.ipynb` | Performance comparison across all 3 datasets — proves that the pre-tokenised `original` dataset degrades LLM classification |
| `feature_enrichment_impact.ipynb` | `emails_body_only` vs `emails_all_features` — quantifies whether adding sender/URL context improves classification |
| `few_shot_k_analysis.ipynb` | Effect of the number of few-shot examples (k=1, 2, 3) on performance per model and class |

Open any notebook in Jupyter and run all cells. The notebooks auto-discover all result files in `results/prompting/`.
