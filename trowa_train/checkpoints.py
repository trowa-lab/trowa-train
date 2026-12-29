"""Checkpoint integrity manifests, best-vs-last tracking, and watchdog rollback lookup."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checkpoint_manifest(checkpoint_dir: str | Path, *, step: int, val_loss: float | None = None) -> Path:
    """Write a SHA-256 manifest for all files in a checkpoint directory."""
    root = Path(checkpoint_dir)
    files: dict[str, str] = {}
    for entry in sorted(root.iterdir()):
        if entry.is_file() and entry.name != "manifest.json":
            files[entry.name] = _sha256_file(entry)
    manifest = {"step": step, "val_loss": val_loss, "files": files}
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def verify_checkpoint_manifest(checkpoint_dir: str | Path) -> bool:
    """Verify every file listed in manifest.json exists and matches its SHA-256 digest."""
    root = Path(checkpoint_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    if not files:
        return False
    for name, expected in files.items():
        fp = root / name
        if not fp.is_file() or _sha256_file(fp) != expected:
            return False
    return True


class CheckpointTracker:
    """Tracks last and best verified checkpoints so bad runs can roll back safely."""

    def __init__(self, state_path: str | Path) -> None:
        self.state_path = Path(state_path)
        self.best_val_loss: float = math.inf
        self.best_checkpoint: str | None = None
        self.last_checkpoint: str | None = None
        self.history: list[dict[str, Any]] = []
        if self.state_path.is_file():
            self._load()

    def _load(self) -> None:
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.best_val_loss = float(data.get("best_val_loss", math.inf))
        self.best_checkpoint = data.get("best_checkpoint")
        self.last_checkpoint = data.get("last_checkpoint")
        self.history = list(data.get("history") or [])

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(
                {
                    "best_val_loss": None if math.isinf(self.best_val_loss) else self.best_val_loss,
                    "best_checkpoint": self.best_checkpoint,
                    "last_checkpoint": self.last_checkpoint,
                    "history": self.history,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def record(self, checkpoint_dir: str | Path, *, step: int, val_loss: float | None = None) -> bool:
        """Record a checkpoint with its integrity manifest. Returns True if it is a new best."""
        root = Path(checkpoint_dir)
        write_checkpoint_manifest(root, step=step, val_loss=val_loss)
        path_str = str(root)
        self.last_checkpoint = path_str
        is_best = False
        if val_loss is not None and math.isfinite(val_loss) and val_loss < self.best_val_loss:
            self.best_val_loss = float(val_loss)
            self.best_checkpoint = path_str
            is_best = True
        self.history.append({"step": step, "path": path_str, "val_loss": val_loss, "is_best": is_best})
        self._save()
        return is_best

    def latest_good_checkpoint(self) -> str | None:
        """Return the best verified checkpoint if available, else the most recent verified one."""
        candidates = []
        if self.best_checkpoint:
            candidates.append(self.best_checkpoint)
        for entry in reversed(self.history):
            if entry["path"] not in candidates:
                candidates.append(entry["path"])
        for cand in candidates:
            if verify_checkpoint_manifest(cand):
                return cand
        return None
