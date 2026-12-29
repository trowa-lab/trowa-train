"""trowa_train: reusable, config-driven LLM fine-tuning harness for Trowa Lab."""

from .callbacks import TrowaTrainerCallback
from .checkpoints import CheckpointTracker, verify_checkpoint_manifest, write_checkpoint_manifest
from .config import RunConfig, capture_env_metadata, load_config, seed_everything
from .data import DataValidationError, check_no_leakage, validate_records
from .evaluation import build_golden_diffs, compute_slice_metrics, extract_worst_cases
from .metrics import MetricsLogger
from .watchdog import Alert, ResultWatchdog, WatchdogConfig

__all__ = [
    "Alert",
    "CheckpointTracker",
    "DataValidationError",
    "MetricsLogger",
    "ResultWatchdog",
    "RunConfig",
    "TrowaTrainerCallback",
    "WatchdogConfig",
    "build_golden_diffs",
    "capture_env_metadata",
    "check_no_leakage",
    "compute_slice_metrics",
    "extract_worst_cases",
    "load_config",
    "seed_everything",
    "validate_records",
    "verify_checkpoint_manifest",
    "write_checkpoint_manifest",
]
