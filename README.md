<div align="center">

# Trowa Lab × Unsloth

**A reusable, config-driven LLM fine-tuning harness powered by Unsloth — built for reproducible training, live monitoring, and one-command publishing to Hugging Face.**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-trowa--lab-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/trowa-lab)
[![GitHub Org](https://img.shields.io/badge/GitHub-trowa--lab-181717?style=for-the-badge&logo=github)](https://github.com/trowa-lab)
[![Base Engine](https://img.shields.io/badge/Powered%20By-Unsloth-10B981?style=for-the-badge)](https://github.com/unslothai/unsloth)

</div>

---

## Overview

This repository combines **[Unsloth](https://github.com/unslothai/unsloth)** (fast, memory-efficient LoRA/QLoRA fine-tuning) with **`trowa_train`**, a model-agnostic training harness used across all **Trowa Lab** models.

Instead of rewriting notebooks for every model, swap `model_name` and `dataset_name` (or `train_file`) in a single YAML/JSON config and run the exact same validated pipeline.

---

## Features

### Training Engine (Unsloth)
- 4-bit QLoRA and LoRA fine-tuning with reduced VRAM usage for single-GPU cloud runs
- Compatible with major open-weight families (Qwen, Llama, Mistral, Gemma, DeepSeek, etc.)
- Mixed precision (`bf16` / `fp16`), gradient accumulation, gradient clipping, and warmup + cosine LR schedules

### Reproducibility & Config (`trowa_train/config.py`)
- YAML / JSON configs with CLI overrides — no hardcoded hyperparameters
- Deterministic seeding across Python, NumPy, and PyTorch
- Environment-aware directories (`TROWA_DATA_DIR`, `TROWA_OUTPUT_DIR`, `TROWA_CHECKPOINT_DIR`)
- Automatic `run_config.json` and `env_metadata.json` snapshots (Python, platform, git SHA, package versions)

### Data & Pipeline Safety (`trowa_train/data.py`)
- Fail-fast checks for empty splits, missing columns, blank fields, and `NaN`/`Inf` numeric values
- Normalized SHA-256 train/validation leakage detection
- Unseen validation label detection

### Active Watchdog (`trowa_train/watchdog.py`)
- `NAN_TRAIN_LOSS` / `NAN_VAL_LOSS` critical triggers
- `LOSS_SPIKE` alert when loss exceeds 3× the recent moving average
- `OVERFIT_GAP` alert for persistent validation-minus-training loss gaps
- `PLATEAU` stall detection when validation loss stops improving
- `THROUGHPUT_DROP` warning when samples/sec drops by more than 25%

### Observability & Local Web Dashboard (`trowa_train/metrics.py`, `trowa_train/dashboard.py`)
- Append-only `metrics.jsonl` and SQLite `logs.db`
- `alerts.jsonl`, `worst_cases.json` (top-K highest-loss samples), and `golden_diffs.jsonl`
- Zero-dependency local dashboard showing live status (`HEALTHY` / `WARNING` / `STALLED` / `CRITICAL`), SVG train/val loss curves, alerts, worst-loss cases, and golden-set diffs

---

## Repository Layout

```text
trowa_train/
├── __init__.py            # Public package exports
├── config.py              # RunConfig, YAML/JSON/CLI loading, seeding, metadata
├── data.py                # Schema checks, NaN/Inf guards, leakage detection
├── watchdog.py            # ResultWatchdog active alerts
├── metrics.py             # JSONL + SQLite logging, worst-cases, golden diffs
├── dashboard.py           # Local web dashboard server
├── train.py               # Model-agnostic Unsloth trainer CLI
└── configs/
    └── default.yaml       # Template config for any model
tests/
└── test_trowa_train.py    # Fast CPU fail-fast test suite
```

---

## Quick Start

### 1. Dry-run (CPU only — verifies config, env metadata, and data safety)

```bash
python -m trowa_train.train --config trowa_train/configs/default.yaml --dry-run
```

### 2. Run the CPU test suite

```bash
pytest tests/test_trowa_train.py
```

### 3. Single-batch sanity check (GPU)

```bash
python -m trowa_train.train --config trowa_train/configs/default.yaml --overfit-one-batch
```

### 4. Train and push to Hugging Face

```bash
python -m trowa_train.train \
  --config trowa_train/configs/default.yaml \
  --model-name Qwen/Qwen2.5-14B-Instruct \
  --dataset-name your-org/your-dataset \
  --output-dir runs/qwen-14b-v1 \
  --push-to-hub \
  --hf-repo-id trowa-lab/qwen-14b-v1
```

Resume an interrupted run by adding `--resume`.

### 5. Launch the local dashboard

```bash
python -m trowa_train.dashboard --logdir runs/qwen-14b-v1 --port 7860
```

Open `http://127.0.0.1:7860` in your browser.

---

## Links & Credits

- **Trowa Lab on Hugging Face:** https://huggingface.co/trowa-lab
- **Trowa Lab on GitHub:** https://github.com/trowa-lab
- **Maintainer:** [@abhinav00anand](https://github.com/abhinav00anand)
- **Built on Unsloth:** https://github.com/unslothai/unsloth
