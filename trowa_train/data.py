"""Data schema checks, NaN/Inf detection, and train/val leakage guards."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence


class DataValidationError(ValueError):
    """Raised when dataset schema, values, or train/val separation fail validation."""


def _is_bad_number(value: object) -> bool:
    return isinstance(value, float) and (math.isnan(value) or math.isinf(value))


def record_fingerprint(record: Mapping[str, object], key_fields: Sequence[str]) -> str:
    """Compute a normalized SHA-256 fingerprint for exact deduplication and leak checks."""
    parts = []
    for field in key_fields:
        val = record.get(field, "")
        norm = " ".join(str(val).strip().lower().split())
        parts.append(f"{field}={norm}")
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def validate_records(
    records: Sequence[Mapping[str, object]],
    *,
    required_columns: Sequence[str],
    numeric_columns: Sequence[str] = (),
    split_name: str = "dataset",
) -> None:
    """Fail fast on empty splits, missing columns, None/empty required fields, or NaN/Inf."""
    if not records:
        raise DataValidationError(f"{split_name}: dataset is empty")

    for idx, row in enumerate(records):
        for col in required_columns:
            if col not in row:
                raise DataValidationError(f"{split_name}[{idx}]: missing required column {col!r}")
            val = row[col]
            if val is None or (isinstance(val, str) and not val.strip()):
                raise DataValidationError(f"{split_name}[{idx}]: empty value in column {col!r}")
            if _is_bad_number(val):
                raise DataValidationError(f"{split_name}[{idx}]: NaN/Inf in column {col!r}")
        for col in numeric_columns:
            if col in row and row[col] is not None:
                val = row[col]
                if not isinstance(val, (int, float)) or isinstance(val, bool) or _is_bad_number(val):
                    raise DataValidationError(
                        f"{split_name}[{idx}]: invalid numeric value {val!r} in column {col!r}"
                    )


def check_no_leakage(
    train_records: Iterable[Mapping[str, object]],
    val_records: Iterable[Mapping[str, object]],
    *,
    key_fields: Sequence[str],
) -> None:
    """Raise DataValidationError if any normalized train record appears in validation."""
    train_hashes = {record_fingerprint(r, key_fields) for r in train_records}
    for idx, row in enumerate(val_records):
        fp = record_fingerprint(row, key_fields)
        if fp in train_hashes:
            raise DataValidationError(
                f"data leak detected: val[{idx}] matches a training record on {list(key_fields)}"
            )


def check_no_unseen_labels(
    train_records: Iterable[Mapping[str, object]],
    val_records: Iterable[Mapping[str, object]],
    *,
    label_column: str,
) -> None:
    """Raise DataValidationError if validation contains labels absent from training."""
    train_labels = {r[label_column] for r in train_records if label_column in r}
    for idx, row in enumerate(val_records):
        if label_column in row and row[label_column] not in train_labels:
            raise DataValidationError(
                f"unseen validation label at val[{idx}]: {row[label_column]!r}"
            )
