"""Trainer callback wiring MetricsLogger, ResultWatchdog, and CheckpointTracker into HF Trainer."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

from .checkpoints import CheckpointTracker
from .metrics import MetricsLogger
from .watchdog import ResultWatchdog

try:
    from transformers import TrainerCallback as _HFBase  # type: ignore
except ImportError:
    class _HFBase:  # type: ignore
        """Minimal fallback base class when transformers is not installed."""


def _gpu_vram_mb() -> float | None:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    except ImportError:
        pass
    return None


class TrowaTrainerCallback(_HFBase):
    """Logs step/eval telemetry, evaluates watchdog rules, and triggers stop on CRITICAL alerts."""

    def __init__(
        self,
        logger: MetricsLogger,
        watchdog: ResultWatchdog,
        checkpoint_tracker: CheckpointTracker | None = None,
        *,
        batch_size: int = 1,
        halt_on_critical: bool = True,
    ) -> None:
        self.logger = logger
        self.watchdog = watchdog
        self.checkpoint_tracker = checkpoint_tracker
        self.batch_size = max(1, int(batch_size))
        self.halt_on_critical = halt_on_critical
        self._last_step_time: float | None = None
        self._last_train_loss: float | None = None
        self.rollback_target: str | None = None

    def _compute_throughput(self) -> float | None:
        now = time.perf_counter()
        if self._last_step_time is None:
            self._last_step_time = now
            return None
        elapsed = now - self._last_step_time
        self._last_step_time = now
        if elapsed <= 0:
            return None
        return round(self.batch_size / elapsed, 4)

    def _handle_alerts(self, alerts: list[Any], control: Any) -> None:
        if not alerts:
            return
        self.logger.log_alerts([a.to_dict() for a in alerts])
        if self.halt_on_critical and any(a.severity == "CRITICAL" for a in alerts):
            if self.checkpoint_tracker is not None:
                self.rollback_target = self.checkpoint_tracker.latest_good_checkpoint()
            if control is not None and hasattr(control, "should_training_stop"):
                control.should_training_stop = True

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return
        step = int(getattr(state, "global_step", 0))
        train_loss = logs.get("loss")
        if train_loss is not None:
            self._last_train_loss = float(train_loss)
        sps = self._compute_throughput()
        payload: dict[str, Any] = {
            "train_loss": self._last_train_loss,
            "lr": logs.get("learning_rate"),
            "grad_norm": logs.get("grad_norm"),
            "samples_per_sec": sps,
            "vram_mb": _gpu_vram_mb(),
        }
        self.logger.log_metrics(step, payload)
        if train_loss is not None:
            alerts = self.watchdog.check_step(
                step=step,
                train_loss=float(train_loss),
                samples_per_sec=sps,
            )
            self._handle_alerts(alerts, control)

    def on_evaluate(
        self,
        args: Any,
        state: Any,
        control: Any,
        metrics: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not metrics:
            return
        step = int(getattr(state, "global_step", 0))
        val_loss = metrics.get("eval_loss")
        self.logger.log_metrics(step, {"train_loss": self._last_train_loss, "val_loss": val_loss})
        if self._last_train_loss is not None and val_loss is not None:
            alerts = self.watchdog.check_step(
                step=step,
                train_loss=self._last_train_loss,
                val_loss=float(val_loss),
            )
            self._handle_alerts(alerts, control)

    def on_save(
        self,
        args: Any,
        state: Any,
        control: Any,
        **kwargs: Any,
    ) -> None:
        if self.checkpoint_tracker is None or args is None:
            return
        step = int(getattr(state, "global_step", 0))
        ckpt_dir = Path(getattr(args, "output_dir", "checkpoints")) / f"checkpoint-{step}"
        if ckpt_dir.is_dir():
            val_loss = self.watchdog.val_losses[-1] if self.watchdog.val_losses else None
            self.checkpoint_tracker.record(ckpt_dir, step=step, val_loss=val_loss)
