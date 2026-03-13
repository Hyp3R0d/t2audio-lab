"""Report writing helpers for evaluation outputs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from t2audio.utils.audio_io import save_json


def build_metric_summary(records: list[dict[str, Any]], numeric_keys: list[str]) -> dict[str, dict[str, float]]:
    """Build mean, p50, and p90 summaries for numeric fields."""

    summary: dict[str, dict[str, float]] = {}
    for key in numeric_keys:
        values = [float(record[key]) for record in records if record.get(key) is not None]
        if not values:
            continue
        values.sort()
        summary[key] = {
            "mean": round(sum(values) / len(values), 8),
            "p50": round(_percentile(values, 0.50), 8),
            "p90": round(_percentile(values, 0.90), 8),
        }
    return summary


def write_metrics_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write the full JSON metrics report."""

    return save_json(path, payload)


def write_table_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> Path:
    """Write a flat CSV table for per-sample metrics."""

    output_path = Path(path)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    return output_path


def _percentile(sorted_values: list[float], percentile: float) -> float:
    """Compute a simple linear-interpolated percentile from sorted values."""

    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    rank = percentile * (len(sorted_values) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = rank - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)
