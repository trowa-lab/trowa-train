"""Model-agnostic config-driven fine-tuning CLI for Trowa Lab.

Supports any Hugging Face / Unsloth model via YAML/JSON configs + CLI overrides,
deterministic seeding, fail-fast data validation, watchdog alerts, checkpoint resume,
--dry-run, --overfit-one-batch, and optional push to Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .callbacks import TrowaTrainerCallback
from .checkpoints import CheckpointTracker
from .config import RunConfig, capture_env_metadata, load_config, seed_everything
from .data import check_no_leakage, validate_records
from .metrics import MetricsLogger
from .watchdog import ResultWatchdog


def _load_jsonl(path: str) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trowa Lab model-agnostic trainer")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML or JSON config")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--train-file", type=str, default=None)
    parser.add_argument("--val-file", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--hf-repo-id", type=str, default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="Validate config, env, and data only")
    parser.add_argument(
        "--overfit-one-batch",
        action="store_true",
        help="Run a fast single-batch sanity check before launching full training",
    )
    return parser


def _prepare_run(cfg: RunConfig) -> tuple[MetricsLogger, ResultWatchdog]:
    seed_everything(cfg.seed)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "run_config.json")
    (out / "env_metadata.json").write_text(
        json.dumps(capture_env_metadata(), indent=2) + "\n", encoding="utf-8"
    )
    if cfg.train_file:
        train_rows = _load_jsonl(cfg.train_file)
        validate_records(train_rows, required_columns=[cfg.text_column], split_name="train")
        if cfg.val_file:
            val_rows = _load_jsonl(cfg.val_file)
            validate_records(val_rows, required_columns=[cfg.text_column], split_name="val")
            check_no_leakage(train_rows, val_rows, key_fields=[cfg.text_column])
    return MetricsLogger(out), ResultWatchdog()


def run_training(cfg: RunConfig, *, dry_run: bool = False, resume: bool = False, overfit_one_batch: bool = False) -> int:
    logger, watchdog = _prepare_run(cfg)
    if dry_run:
        logger.log_metrics(0, {"status": "dry_run_ok", "model": cfg.model_name})
        print(f"[dry-run OK] model={cfg.model_name} output_dir={cfg.output_dir}")
        return 0

    try:
        from unsloth import FastLanguageModel  # type: ignore
        from trl import SFTTrainer  # type: ignore
        from transformers import TrainingArguments  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "GPU training dependencies (unsloth, trl, transformers) are not installed in this environment. "
            "Run with --dry-run on CPU or install the training dependencies on your cloud GPU."
        ) from exc

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model_name,
        max_seq_length=cfg.max_seq_length,
        load_in_4bit=cfg.load_in_4bit,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
    )

    from datasets import load_dataset  # type: ignore

    if cfg.train_file:
        data_files = {"train": cfg.train_file}
        if cfg.val_file:
            data_files["validation"] = cfg.val_file
        ds = load_dataset("json", data_files=data_files, streaming=cfg.streaming)
    else:
        ds = load_dataset(cfg.dataset_name, streaming=cfg.streaming)

    train_ds = ds["train"]
    eval_ds = ds.get("validation")
    if overfit_one_batch:
        train_ds = train_ds.select(range(min(cfg.batch_size, len(train_ds))))

    args = TrainingArguments(
        output_dir=cfg.checkpoint_dir,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler,
        max_grad_norm=cfg.max_grad_norm,
        num_train_epochs=1 if overfit_one_batch else cfg.epochs,
        max_steps=60 if overfit_one_batch else -1,
        bf16=cfg.mixed_precision == "bf16",
        fp16=cfg.mixed_precision == "fp16",
        logging_steps=10,
        eval_strategy="steps" if eval_ds is not None and not overfit_one_batch else "no",
        eval_steps=cfg.eval_every_steps,
        save_strategy="steps",
        save_steps=cfg.save_every_steps,
        save_total_limit=3,
        load_best_model_at_end=eval_ds is not None and not overfit_one_batch,
        seed=cfg.seed,
        report_to="none",
    )

    checkpoint_tracker = CheckpointTracker(Path(cfg.output_dir) / "checkpoints_state.json")
    callback = TrowaTrainerCallback(
        logger=logger,
        watchdog=watchdog,
        checkpoint_tracker=checkpoint_tracker,
        batch_size=cfg.batch_size,
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field=cfg.text_column,
        max_seq_length=cfg.max_seq_length,
        args=args,
        callbacks=[callback],
    )
    trainer.train(resume_from_checkpoint=resume)

    if callback.rollback_target:
        print(f"[watchdog rollback] CRITICAL alert halted training; best verified checkpoint: {callback.rollback_target}")
        return 2

    final_dir = Path(cfg.output_dir) / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    if cfg.push_to_hub and cfg.hf_repo_id:
        model.push_to_hub(cfg.hf_repo_id)
        tokenizer.push_to_hub(cfg.hf_repo_id)

    logger.log_alerts([a.to_dict() for a in watchdog.alerts])
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = {
        "model_name": args.model_name,
        "dataset_name": args.dataset_name,
        "train_file": args.train_file,
        "val_file": args.val_file,
        "output_dir": args.output_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "hf_repo_id": args.hf_repo_id,
        "push_to_hub": args.push_to_hub or None,
    }
    cfg = load_config(args.config, overrides=overrides)
    return run_training(
        cfg,
        dry_run=args.dry_run,
        resume=args.resume,
        overfit_one_batch=args.overfit_one_batch,
    )


if __name__ == "__main__":
    sys.exit(main())
