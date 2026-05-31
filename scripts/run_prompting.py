"""
Ollama-based email classification via zero-shot and few-shot prompting.

Usage:
    python scripts/run_prompting.py
    python scripts/run_prompting.py --config config.yml
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import yaml

# ── Constants ─────────────────────────────────────────────────────────────────

DATASET_PATHS = {
    "original": "data/cleaned/original.csv",
    "emails_body_only": "data/cleaned/emails_body_only.csv",
    "emails_all_features": "data/cleaned/emails_all_features.csv",
}

INT_TO_LABEL = {0: "Valid", 1: "Phishing", 2: "Spam"}
LABEL_TO_INT = {"valid": 0, "phishing": 1, "spam": 2}

# ── Prompt templates ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an expert email security analyst.
Classify the email below into exactly one of three categories:

- Phishing: designed to deceive the recipient into revealing credentials or clicking malicious links
- Spam: unsolicited bulk email (ads, offers, newsletters) that is NOT phishing
- Valid: legitimate email (work, personal, transactional, notifications)

Respond with ONLY a single word — one of: Phishing, Valid, Spam."""

ZERO_SHOT_TEMPLATE = """\
{system}

Email:
{email}

Classification:"""

FEW_SHOT_TEMPLATE = """\
{system}

Examples:
{examples}
Now classify this email:

Email:
{email}

Classification:"""

EXAMPLE_BLOCK = "Email:\n{email}\nClassification: {label}\n"



def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)




def load_dataset(cfg: dict) -> pd.DataFrame:
    name = cfg["dataset"]["name"]
    path = DATASET_PATHS.get(name)
    if path is None:
        sys.exit(f"[ERROR] Unknown dataset '{name}'. Choose from: {list(DATASET_PATHS)}")
    if not Path(path).exists():
        sys.exit(f"[ERROR] Dataset file not found: {path}")

    df = pd.read_csv(path)
    df.rename(columns={"email": "text", "labels": "label"}, inplace=True)
    df["label_name"] = df["label"].map(INT_TO_LABEL)
    df.dropna(subset=["text", "label"], inplace=True)
    df = df[df["text"].str.strip() != ""]
    print(f"[OK] Loaded {len(df)} records from '{name}'")
    print(f"     Label distribution: {df['label_name'].value_counts().to_dict()}")
    return df


def split_pool_and_test(df: pd.DataFrame, cfg: dict) -> tuple:
    """
    Returns (pool, test) — disjoint subsets.

    Test is sampled FIRST from the full dataset using random_seed, so it is
    always identical across runs regardless of few_shot_k or model changes.
    Pool is then drawn from the remaining (non-test) records.
    """
    seed = cfg["dataset"]["random_seed"]
    k = cfg["prompting"]["few_shot_k"]
    labels = sorted(df["label"].unique())
    sample_size = cfg["dataset"]["sample_size"]

    # ── Step 1: sample test set (deterministic, independent of k) ─────────────
    if sample_size is None:
        test = df
    elif cfg["dataset"]["stratify"]:
        per_class = sample_size // len(labels)
        test_frames = []
        for lbl in labels:
            class_df = df[df["label"] == lbl]
            n = min(per_class, len(class_df))
            test_frames.append(class_df.sample(n=n, random_state=seed))
        test = pd.concat(test_frames).sample(frac=1, random_state=seed).reset_index(drop=True)
    else:
        n = min(sample_size, len(df))
        test = df.sample(n=n, random_state=seed).reset_index(drop=True)

    # ── Step 2: sample pool from records NOT in the test set ──────────────────
    remaining = df.drop(index=test.index, errors="ignore")
    pool_frames = []
    for lbl in labels:
        class_df = remaining[remaining["label"] == lbl]
        if len(class_df) < k:
            sys.exit(f"[ERROR] Not enough samples for pool class {INT_TO_LABEL[lbl]} (need {k}, have {len(class_df)})")
        pool_frames.append(class_df.sample(n=k, random_state=seed))
    pool = pd.concat(pool_frames)

    print(f"[OK] Few-shot pool: {len(pool)} | Test set: {len(test)}")
    return pool, test


# ── Prompts ───────────────────────────────────────────────────────────────────


def build_few_shot_examples(pool: pd.DataFrame) -> str:
    blocks = []
    for _, row in pool.iterrows():
        snippet = row["text"][:500].replace("\n", " ").strip()
        blocks.append(EXAMPLE_BLOCK.format(email=snippet, label=row["label_name"]))
    return "\n".join(blocks)


def build_prompt(mode: str, email_text: str, few_shot_block: str = "") -> str:
    # Truncate email to avoid overflowing model context
    snippet = email_text[:1500].strip()
    if mode == "zero_shot":
        return ZERO_SHOT_TEMPLATE.format(system=SYSTEM_PROMPT, email=snippet)
    return FEW_SHOT_TEMPLATE.format(
        system=SYSTEM_PROMPT, examples=few_shot_block, email=snippet
    )


# ── Ollama API ────────────────────────────────────────────────────────────────


def call_ollama(prompt: str, cfg: dict) -> tuple:
    """Returns (raw_text, api_error). Exactly one is None."""
    url = cfg["ollama"]["base_url"].rstrip("/") + "/api/generate"
    payload = {
        "model": cfg["model"],
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": cfg["ollama"]["temperature"],
            "num_predict": cfg["ollama"]["max_tokens"],
        },
    }
    try:
        resp = requests.post(url, json=payload, timeout=cfg["ollama"]["timeout"])
        resp.raise_for_status()
        return resp.json().get("response", "").strip(), None
    except requests.exceptions.ConnectionError:
        return None, f"ConnectionError: Ollama not reachable at {cfg['ollama']['base_url']}"
    except requests.exceptions.Timeout:
        return None, f"Timeout: exceeded {cfg['ollama']['timeout']}s"
    except requests.exceptions.HTTPError as e:
        return None, f"HTTPError: {e}"
    except Exception as e:
        return None, f"UnexpectedError: {type(e).__name__}: {e}"


# ── Response parsing ──────────────────────────────────────────────────────────


def parse_label(raw: str | None) -> tuple:
    """
    Returns (predicted_label_name, parse_error).
    parse_error is None on clean parse, a string describing the issue otherwise.
    """
    if raw is None:
        return None, "no_response"

    text = raw.strip()

    # Exact first-word match (strips punctuation)
    first_word = re.sub(r"[^a-zA-Z]", "", text.split()[0]) if text else ""
    if first_word.lower() in LABEL_TO_INT:
        return INT_TO_LABEL[LABEL_TO_INT[first_word.lower()]], None

    # Fuzzy: scan entire response for any label keyword
    for name in ("phishing", "valid", "spam"):
        if name in text.lower():
            return INT_TO_LABEL[LABEL_TO_INT[name]], f"fuzzy_match | raw={text[:80]!r}"

    return None, f"no_label_found | raw={raw[:80]!r}"


# ── Runner ────────────────────────────────────────────────────────────────────


def run_mode(
    mode: str,
    test: pd.DataFrame,
    pool: pd.DataFrame,
    cfg: dict,
    out_dir: Path,
) -> list:
    model = cfg["model"]
    dataset = cfg["dataset"]["name"]
    k = cfg["prompting"]["few_shot_k"]
    print(f"\n{'─'*60}")
    print(f"  Mode: {mode}  |  Model: {model}  |  Dataset: {dataset}  |  N={len(test)}" +
          (f"  |  k={k}" if mode == "few_shot" else ""))
    print(f"{'─'*60}")

    few_shot_block = build_few_shot_examples(pool) if mode == "few_shot" else ""
    save_interval = cfg["output"]["save_interval"]
    filename = f"few_shot_k{k}.json" if mode == "few_shot" else "zero_shot.json"
    out_file = out_dir / filename

    results = []
    for i, (_, row) in enumerate(test.iterrows(), 1):
        prompt = build_prompt(mode, str(row["text"]), few_shot_block)
        t0 = time.perf_counter()
        raw, api_error = call_ollama(prompt, cfg)
        latency_ms = round((time.perf_counter() - t0) * 1000)

        predicted, parse_error = parse_label(raw)
        true_label = row["label_name"]
        is_correct = (predicted == true_label) if predicted is not None else None

        result = {
            "idx": int(row.name) if hasattr(row, "name") else i,
            "mode": mode,
            "few_shot_k": k if mode == "few_shot" else None,
            "model": model,
            "dataset": dataset,
            "true_label": true_label,
            "predicted_label": predicted,
            "is_correct": is_correct,
            "raw_response": raw,
            "api_error": api_error,
            "parse_error": parse_error,
            "latency_ms": latency_ms,
        }
        results.append(result)

        if api_error:
            tag = "API_ERR"
        elif parse_error and predicted is None:
            tag = "PARSE_ERR"
        elif parse_error:
            tag = "FUZZY"
        elif is_correct:
            tag = "OK"
        else:
            tag = "WRONG"

        print(
            f"  [{i:>4}/{len(test)}] {tag:<9} "
            f"true={true_label:<10} pred={str(predicted):<10} "
            f"{latency_ms:>5}ms"
        )

        if api_error:
            print(f"           ↳ {api_error}")

        if i % save_interval == 0:
            _checkpoint(results, out_file)

    _checkpoint(results, out_file)
    print(f"\n  [SAVED] {out_file}")
    return results


def _checkpoint(results: list, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


# ── Summary ───────────────────────────────────────────────────────────────────


def print_summary(results: list, mode: str):
    total = len(results)
    api_err = sum(1 for r in results if r["api_error"])
    parse_err = sum(1 for r in results if r["parse_error"] and not r["api_error"])
    valid_preds = [r for r in results if r["is_correct"] is not None]
    correct = sum(1 for r in valid_preds if r["is_correct"])

    print(f"\n  === {mode.upper()} SUMMARY ===")
    print(f"  Total        : {total}")
    print(f"  API errors   : {api_err}")
    print(f"  Parse errors : {parse_err}")
    print(f"  Valid preds  : {len(valid_preds)}")

    if not valid_preds:
        print("  [!] No valid predictions — check API connection and model name.")
        return

    acc = correct / len(valid_preds) * 100
    print(f"  Accuracy     : {correct}/{len(valid_preds)} = {acc:.1f}%")

    for lbl in ("Valid", "Phishing", "Spam"):
        subset = [r for r in valid_preds if r["true_label"] == lbl]
        if not subset:
            continue
        c = sum(1 for r in subset if r["is_correct"])
        print(f"    {lbl:<12}: {c}/{len(subset)} = {c/len(subset)*100:.1f}%")

    wrong = [r for r in valid_preds if not r["is_correct"]]
    if wrong:
        conf = Counter((r["true_label"], r["predicted_label"]) for r in wrong)
        print(f"  Misclassifications ({len(wrong)}):")
        for (t, p), n in conf.most_common():
            print(f"    {t} → {p}: {n}")


# ── Entry point ───────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Run Ollama prompting pipeline for email classification")
    parser.add_argument("--config", default="config.yml", help="Path to config.yml")
    args = parser.parse_args()

    cfg_path = args.config
    if not Path(cfg_path).exists():
        sys.exit(f"[ERROR] Config not found: {cfg_path}")

    cfg = load_config(cfg_path)
    safe_model = re.sub(r"[^a-zA-Z0-9_\-]", "_", cfg["model"])
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_folder = f"{ts}_{safe_model}_{cfg['dataset']['name']}"
    out_dir = Path(cfg["output"]["dir"]) / run_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[CONFIG] model={cfg['model']} | dataset={cfg['dataset']['name']} | modes={cfg['prompting']['modes']}")
    print(f"[OUTPUT] {out_dir}")

    # Verify Ollama is reachable before starting
    try:
        r = requests.get(cfg["ollama"]["base_url"], timeout=5)
        print(f"[OK] Ollama reachable at {cfg['ollama']['base_url']}")
    except Exception:
        print(f"[WARN] Ollama not responding at {cfg['ollama']['base_url']} — will attempt anyway")

    df = load_dataset(cfg)
    pool, test = split_pool_and_test(df, cfg)

    for mode in cfg["prompting"]["modes"]:
        results = run_mode(mode, test, pool, cfg, out_dir)
        print_summary(results, mode)

    print(f"\n[DONE] Results saved to {out_dir}")
    print(f"       Run: python scripts/analyze_prompting.py {out_dir}")


if __name__ == "__main__":
    main()
