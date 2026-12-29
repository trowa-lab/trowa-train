"""Per-slice metrics, regression detection, golden-set diffs, and worst-case extraction."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence


def compute_slice_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    slice_key: str = "slice",
    loss_key: str = "loss",
    correct_key: str = "correct",
    prev_best_slices: Mapping[str, Mapping[str, Any]] | None = None,
    regression_tolerance: float = 1e-3,
) -> dict[str, dict[str, Any]]:
    """Aggregate average loss and accuracy per slice, flagging regressions vs. previous best."""
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        label = str(row.get(slice_key, "default"))
        buckets[label].append(row)

    results: dict[str, dict[str, Any]] = {}
    prev = prev_best_slices or {}
    for label, rows in sorted(buckets.items()):
        losses = [float(r[loss_key]) for r in rows if loss_key in r and r[loss_key] is not None]
        avg_loss = (sum(losses) / len(losses)) if losses else None

        correct_vals = [bool(r[correct_key]) for r in rows if correct_key in r and r[correct_key] is not None]
        accuracy = (sum(correct_vals) / len(correct_vals)) if correct_vals else None

        regressed = False
        if label in prev:
            prev_loss = prev[label].get("avg_loss")
            prev_acc = prev[label].get("accuracy")
            if avg_loss is not None and prev_loss is not None and avg_loss > float(prev_loss) + regression_tolerance:
                regressed = True
            if accuracy is not None and prev_acc is not None and accuracy < float(prev_acc) - regression_tolerance:
                regressed = True

        results[label] = {
            "count": len(rows),
            "avg_loss": round(avg_loss, 6) if avg_loss is not None else None,
            "accuracy": round(accuracy, 6) if accuracy is not None else None,
            "regressed": regressed,
        }
    return results


def build_golden_diffs(
    golden_items: Sequence[Mapping[str, Any]],
    *,
    previous_preds: Mapping[str, str] | None = None,
    id_key: str = "id",
) -> list[dict[str, Any]]:
    """Pair current golden-set predictions against previous best predictions."""
    prev = previous_preds or {}
    diffs: list[dict[str, Any]] = []
    for idx, item in enumerate(golden_items):
        item_id = str(item.get(id_key, idx))
        pred = str(item.get("pred", ""))
        prev_pred = str(prev.get(item_id, ""))
        diffs.append(
            {
                "id": item_id,
                "input": str(item.get("input", "")),
                "target": str(item.get("target", "")),
                "prev_pred": prev_pred,
                "pred": pred,
                "changed": bool(prev_pred and prev_pred != pred),
            }
        )
    return diffs


def extract_worst_cases(
    samples: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 10,
    loss_key: str = "loss",
) -> list[dict[str, Any]]:
    """Return top-K highest-loss validation samples sorted descending by loss."""
    return sorted(
        (dict(s) for s in samples),
        key=lambda s: float(s.get(loss_key, 0.0)),
        reverse=True,
    )[:top_k]
