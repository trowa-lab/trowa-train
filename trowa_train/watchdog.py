"""Active training watchdog rules for spikes, NaN/Inf, overfitting, plateaus, and slowdowns."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Alert:
    step: int
    code: str
    severity: str  # "WARNING" | "CRITICAL"
    message: str
    value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "value": self.value,
        }


@dataclass
class WatchdogConfig:
    spike_factor: float = 3.0
    spike_window: int = 10
    overfit_gap_threshold: float = 0.5
    overfit_patience: int = 3
    plateau_min_delta: float = 1e-3
    plateau_patience: int = 5
    throughput_drop_ratio: float = 0.25


class ResultWatchdog:
    """Monitors training/eval steps and emits structured alerts."""

    def __init__(self, config: WatchdogConfig | None = None) -> None:
        self.cfg = config or WatchdogConfig()
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.throughputs: list[float] = []
        self.best_val_loss: float = math.inf
        self._overfit_streak: int = 0
        self._plateau_streak: int = 0
        self.alerts: list[Alert] = []

    @property
    def status(self) -> str:
        if any(a.severity == "CRITICAL" for a in self.alerts):
            return "CRITICAL"
        if any(a.code == "PLATEAU" for a in self.alerts):
            return "STALLED"
        if self.alerts:
            return "WARNING"
        return "HEALTHY"

    def check_step(
        self,
        *,
        step: int,
        train_loss: float,
        val_loss: float | None = None,
        samples_per_sec: float | None = None,
    ) -> list[Alert]:
        new_alerts: list[Alert] = []

        if not math.isfinite(train_loss):
            new_alerts.append(
                Alert(step, "NAN_TRAIN_LOSS", "CRITICAL", f"Non-finite train_loss={train_loss}", None)
            )
            self.alerts.extend(new_alerts)
            return new_alerts

        if len(self.train_losses) >= 3:
            recent = self.train_losses[-self.cfg.spike_window :]
            avg = sum(recent) / len(recent)
            if avg > 0 and train_loss > avg * self.cfg.spike_factor:
                new_alerts.append(
                    Alert(
                        step,
                        "LOSS_SPIKE",
                        "CRITICAL",
                        f"train_loss={train_loss:.4f} > {self.cfg.spike_factor}x moving avg ({avg:.4f})",
                        train_loss,
                    )
                )
        self.train_losses.append(train_loss)

        if val_loss is not None:
            if not math.isfinite(val_loss):
                new_alerts.append(
                    Alert(step, "NAN_VAL_LOSS", "CRITICAL", f"Non-finite val_loss={val_loss}", None)
                )
            else:
                self.val_losses.append(val_loss)
                gap = val_loss - train_loss
                if gap > self.cfg.overfit_gap_threshold:
                    self._overfit_streak += 1
                    if self._overfit_streak >= self.cfg.overfit_patience:
                        new_alerts.append(
                            Alert(
                                step,
                                "OVERFIT_GAP",
                                "WARNING",
                                f"val-train gap {gap:.4f} > {self.cfg.overfit_gap_threshold} "
                                f"for {self._overfit_streak} evals",
                                gap,
                            )
                        )
                else:
                    self._overfit_streak = 0

                if val_loss < self.best_val_loss - self.cfg.plateau_min_delta:
                    self.best_val_loss = val_loss
                    self._plateau_streak = 0
                else:
                    self._plateau_streak += 1
                    if self._plateau_streak >= self.cfg.plateau_patience:
                        new_alerts.append(
                            Alert(
                                step,
                                "PLATEAU",
                                "WARNING",
                                f"val_loss stalled for {self._plateau_streak} evals "
                                f"(best={self.best_val_loss:.4f})",
                                val_loss,
                            )
                        )

        if samples_per_sec is not None and math.isfinite(samples_per_sec) and samples_per_sec > 0:
            if len(self.throughputs) >= 3:
                baseline = sum(self.throughputs[-5:]) / len(self.throughputs[-5:])
                if samples_per_sec < baseline * (1.0 - self.cfg.throughput_drop_ratio):
                    drop = (1.0 - samples_per_sec / baseline) * 100.0
                    new_alerts.append(
                        Alert(
                            step,
                            "THROUGHPUT_DROP",
                            "WARNING",
                            f"throughput dropped {drop:.1f}% ({samples_per_sec:.2f} vs {baseline:.2f} samples/s)",
                            samples_per_sec,
                        )
                    )
            self.throughputs.append(samples_per_sec)

        self.alerts.extend(new_alerts)
        return new_alerts
