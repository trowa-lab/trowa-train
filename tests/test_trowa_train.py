"""Fast CPU fail-fast tests for trowa_train."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from trowa_train.config import load_config, seed_everything
from trowa_train.dashboard import render_dashboard_html
from trowa_train.data import DataValidationError, check_no_leakage, validate_records
from trowa_train.metrics import MetricsLogger
from trowa_train.train import run_training
from trowa_train.watchdog import ResultWatchdog, WatchdogConfig


def test_config_env_paths_and_determinism(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "run.json"
    cfg_path.write_text(json.dumps({"model_name": "meta-llama/Llama-3.2-3B", "seed": 7}), encoding="utf-8")
    monkeypatch.setenv("TROWA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TROWA_CHECKPOINT_DIR", str(tmp_path / "ckpts"))
    cfg = load_config(cfg_path, overrides={"epochs": 2})
    assert cfg.model_name == "meta-llama/Llama-3.2-3B"
    assert cfg.epochs == 2
    assert cfg.data_dir == str(tmp_path / "data")
    assert cfg.checkpoint_dir == str(tmp_path / "ckpts")

    seed_everything(cfg.seed)
    a = [random.random() for _ in range(5)]
    seed_everything(cfg.seed)
    b = [random.random() for _ in range(5)]
    assert a == b


def test_data_validation_and_leak_detection() -> None:
    train = [{"text": "hello world", "score": 1.0}]
    val = [{"text": "distinct sample", "score": 2.0}]
    validate_records(train, required_columns=["text"], numeric_columns=["score"], split_name="train")
    check_no_leakage(train, val, key_fields=["text"])

    try:
        validate_records([{"text": "ok", "score": math.nan}], required_columns=["text"], numeric_columns=["score"])
        raise AssertionError("expected DataValidationError for NaN")
    except DataValidationError:
        pass

    try:
        check_no_leakage(train, [{"text": "  Hello   World  "}], key_fields=["text"])
        raise AssertionError("expected DataValidationError for leakage")
    except DataValidationError:
        pass


def test_watchdog_triggers() -> None:
    wd = ResultWatchdog(WatchdogConfig(spike_factor=3.0, overfit_gap_threshold=0.5, overfit_patience=2, plateau_patience=2))
    assert wd.status == "HEALTHY"
    for s in range(1, 5):
        assert wd.check_step(step=s, train_loss=1.0, samples_per_sec=10.0) == []

    spike = wd.check_step(step=5, train_loss=5.0, samples_per_sec=5.0)
    codes = {a.code for a in spike}
    assert "LOSS_SPIKE" in codes
    assert "THROUGHPUT_DROP" in codes
    assert wd.status == "CRITICAL"

    nan_alerts = wd.check_step(step=6, train_loss=float("nan"))
    assert any(a.code == "NAN_TRAIN_LOSS" for a in nan_alerts)


def test_metrics_dashboard_and_dry_run(tmp_path: Path) -> None:
    log_dir = tmp_path / "run"
    ml = MetricsLogger(log_dir)
    ml.log_metrics(1, {"train_loss": 1.2, "val_loss": 1.3, "lr": 2e-4, "samples_per_sec": 12.0})
    ml.log_metrics(2, {"train_loss": 0.9, "val_loss": 1.0, "lr": 1.5e-4, "samples_per_sec": 12.5})
    worst = ml.save_worst_cases(2, [{"input": "a", "target": "1", "pred": "0", "loss": 2.5}, {"input": "b", "loss": 0.2}], top_k=1)
    assert len(worst) == 1 and worst[0]["input"] == "a"
    ml.log_golden_diffs(2, [{"input": "hi", "target": "yo", "prev_pred": "x", "pred": "yo"}])
    html_out = render_dashboard_html(log_dir)
    assert "Trowa Lab Dashboard" in html_out
    assert "HEALTHY" in html_out

    cfg = load_config(overrides={"output_dir": str(tmp_path / "dry"), "model_name": "Qwen/Qwen2.5-1.5B-Instruct"})
    assert run_training(cfg, dry_run=True) == 0
    assert (tmp_path / "dry" / "env_metadata.json").is_file()
