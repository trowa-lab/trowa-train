"""Config-driven run management, environment-aware paths, and deterministic seeding."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RunConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    dataset_name: str = ""
    train_file: str = ""
    val_file: str = ""
    text_column: str = "text"
    label_column: str = ""
    slice_column: str = ""
    streaming: bool = False

    epochs: int = 3
    batch_size: int = 2
    grad_accum_steps: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    lr_scheduler: str = "cosine"
    max_grad_norm: float = 1.0
    mixed_precision: str = "bf16"
    seed: int = 42

    eval_every_steps: int = 100
    save_every_steps: int = 100
    early_stopping_patience: int = 5
    golden_set_size: int = 20
    worst_cases_top_k: int = 10

    data_dir: str = ""
    output_dir: str = "runs/default"
    checkpoint_dir: str = ""
    hf_repo_id: str = ""
    push_to_hub: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def resolve_paths(self) -> "RunConfig":
        """Fill directory fields from env vars when unset in config."""
        if not self.data_dir:
            self.data_dir = os.environ.get("TROWA_DATA_DIR", "data")
        if not self.output_dir or self.output_dir == "runs/default":
            self.output_dir = os.environ.get("TROWA_OUTPUT_DIR", self.output_dir)
        if not self.checkpoint_dir:
            self.checkpoint_dir = os.environ.get(
                "TROWA_CHECKPOINT_DIR", str(Path(self.output_dir) / "checkpoints")
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out


def _parse_yaml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to load YAML configs; install pyyaml or use a .json config."
        ) from exc
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root in {path} must be a mapping")
    return data


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> RunConfig:
    """Load RunConfig from YAML/JSON and apply CLI overrides."""
    raw: dict[str, Any] = {}
    if path is not None:
        raw = _parse_yaml_or_json(Path(path))
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                raw[k] = v

    known = {f.name for f in RunConfig.__dataclass_fields__.values() if f.name != "extra"}
    cfg_kwargs: dict[str, Any] = {}
    extra: dict[str, Any] = dict(raw.get("extra") or {})
    for k, v in raw.items():
        if k == "extra":
            continue
        if k in known:
            cfg_kwargs[k] = v
        else:
            extra[k] = v
    cfg_kwargs["extra"] = extra
    return RunConfig(**cfg_kwargs).resolve_paths()


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch (when installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def capture_env_metadata() -> dict[str, Any]:
    """Capture Python, platform, git SHA, and installed ML package versions."""
    git_sha = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_sha = proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass

    versions: dict[str, str | None] = {}
    for pkg in ("torch", "transformers", "peft", "trl", "datasets", "unsloth", "numpy"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = None

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_sha": git_sha,
        "packages": versions,
    }
