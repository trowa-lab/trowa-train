"""Append-only JSONL + SQLite metrics logger, worst-case tracker, and golden-set diffs."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


class MetricsLogger:
    """Writes training telemetry to metrics.jsonl, logs.db, alerts.jsonl, and worst_cases.json."""

    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / "metrics.jsonl"
        self.alerts_path = self.log_dir / "alerts.jsonl"
        self.worst_cases_path = self.log_dir / "worst_cases.json"
        self.golden_diffs_path = self.log_dir / "golden_diffs.jsonl"
        self.db_path = self.log_dir / "logs.db"
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS metrics (
                    step INTEGER,
                    timestamp REAL,
                    train_loss REAL,
                    val_loss REAL,
                    lr REAL,
                    grad_norm REAL,
                    samples_per_sec REAL,
                    vram_mb REAL,
                    payload_json TEXT
                )
                """
            )
            conn.commit()

    def log_metrics(self, step: int, values: Mapping[str, Any]) -> dict[str, Any]:
        entry: dict[str, Any] = {"step": step, "timestamp": time.time(), **values}
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO metrics
                (step, timestamp, train_loss, val_loss, lr, grad_norm, samples_per_sec, vram_mb, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    step,
                    entry["timestamp"],
                    values.get("train_loss"),
                    values.get("val_loss"),
                    values.get("lr"),
                    values.get("grad_norm"),
                    values.get("samples_per_sec"),
                    values.get("vram_mb"),
                    json.dumps(entry),
                ),
            )
            conn.commit()
        return entry

    def log_alerts(self, alerts: Sequence[Mapping[str, Any]]) -> None:
        if not alerts:
            return
        with self.alerts_path.open("a", encoding="utf-8") as fh:
            for alert in alerts:
                fh.write(json.dumps(dict(alert)) + "\n")

    def save_worst_cases(
        self,
        step: int,
        samples: Sequence[Mapping[str, Any]],
        *,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        def _loss_key(sample: Mapping[str, Any]) -> float:
            val = float(sample.get("loss", 0.0))
            return math.inf if math.isnan(val) else val

        ranked = sorted(
            (dict(s) for s in samples),
            key=_loss_key,
            reverse=True,
        )[:top_k]
        payload = {"step": step, "worst_cases": ranked}
        self.worst_cases_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return ranked

    def log_golden_diffs(
        self,
        step: int,
        examples: Sequence[Mapping[str, Any]],
    ) -> None:
        record = {"step": step, "timestamp": time.time(), "examples": [dict(e) for e in examples]}
        with self.golden_diffs_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
