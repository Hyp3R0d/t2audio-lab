"""Regression comparison helpers for golden signatures and tolerances."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def compare_with_golden(
    current_records: list[dict[str, Any]],
    golden_records: dict[str, Any],
    tolerances: dict[str, float],
) -> tuple[bool, list[dict[str, Any]]]:
    """Compare current regression results with golden references."""

    failures: list[dict[str, Any]] = []
    all_passed = True

    for record in current_records:
        key = build_regression_key(record)
        golden = golden_records.get(key)
        if golden is None:
            all_passed = False
            failures.append(
                {
                    "key": key,
                    "status": "missing_golden",
                    "message": "Golden entry does not exist.",
                }
            )
            continue

        signature_matches = record.get("signature_int16") == golden.get("signature_int16")
        stat_diffs = _compare_stats(record, golden, tolerances)
        if signature_matches and not stat_diffs:
            continue
        if stat_diffs:
            all_passed = False
            failures.append(
                {
                    "key": key,
                    "status": "stats_out_of_tolerance",
                    "signature_matches": signature_matches,
                    "diffs": stat_diffs,
                }
            )
        else:
            failures.append(
                {
                    "key": key,
                    "status": "signature_changed_within_tolerance",
                    "signature_matches": False,
                    "diffs": [],
                }
            )
    return all_passed, failures


def build_regression_key(record: dict[str, Any]) -> str:
    """Build a stable key for a regression sample."""

    return f"{record.get('prompt', '')}||seed={record.get('seed', 0)}||duration={record.get('duration_s', 0.0)}"


def load_golden_json(path: str | Path) -> dict[str, Any]:
    """Load a golden signatures JSON file if it exists."""

    golden_path = Path(path)
    if not golden_path.exists():
        return {}
    return json.loads(golden_path.read_text(encoding="utf-8"))


def save_golden_json(path: str | Path, records: list[dict[str, Any]]) -> Path:
    """Write the current regression records as golden signatures."""

    golden_payload = {
        build_regression_key(record): {
            "prompt": record.get("prompt", ""),
            "seed": int(record.get("seed", 0)),
            "duration_s": float(record.get("duration_s", 0.0)),
            "sample_rate": int(record.get("sample_rate", 0)),
            "signature_int16": record.get("signature_int16", ""),
            "stats": {
                "mean": float(record.get("mean", 0.0)),
                "std": float(record.get("std", 0.0)),
                "peak": float(record.get("peak", 0.0)),
                "rms": float(record.get("rms", 0.0)),
                "silence_ratio": float(record.get("silence_ratio", 0.0)),
            },
        }
        for record in records
    }
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(golden_payload, indent=2, ensure_ascii=True, sort_keys=True), encoding="utf-8")
    return output_path


def _compare_stats(
    current: dict[str, Any],
    golden: dict[str, Any],
    tolerances: dict[str, float],
) -> list[dict[str, Any]]:
    """Compare stats with absolute or relative tolerances."""

    diffs: list[dict[str, Any]] = []
    golden_stats = dict(golden.get("stats", {}))

    mean_abs = abs(float(current.get("mean", 0.0)) - float(golden_stats.get("mean", 0.0)))
    if mean_abs > float(tolerances.get("mean_abs", 1e-4)):
        diffs.append({"metric": "mean", "difference": mean_abs, "tolerance": float(tolerances.get("mean_abs", 1e-4))})

    std_diff = _relative_diff(float(current.get("std", 0.0)), float(golden_stats.get("std", 0.0)))
    if std_diff > float(tolerances.get("std_rel", 0.05)):
        diffs.append({"metric": "std", "difference": std_diff, "tolerance": float(tolerances.get("std_rel", 0.05))})

    peak_abs = abs(float(current.get("peak", 0.0)) - float(golden_stats.get("peak", 0.0)))
    if peak_abs > float(tolerances.get("peak_abs", 0.02)):
        diffs.append({"metric": "peak", "difference": peak_abs, "tolerance": float(tolerances.get("peak_abs", 0.02))})

    rms_diff = _relative_diff(float(current.get("rms", 0.0)), float(golden_stats.get("rms", 0.0)))
    if rms_diff > float(tolerances.get("rms_rel", 0.10)):
        diffs.append({"metric": "rms", "difference": rms_diff, "tolerance": float(tolerances.get("rms_rel", 0.10))})

    silence_abs = abs(float(current.get("silence_ratio", 0.0)) - float(golden_stats.get("silence_ratio", 0.0)))
    if silence_abs > float(tolerances.get("silence_ratio_abs", 0.10)):
        diffs.append(
            {
                "metric": "silence_ratio",
                "difference": silence_abs,
                "tolerance": float(tolerances.get("silence_ratio_abs", 0.10)),
            }
        )
    return diffs


def _relative_diff(current: float, golden: float) -> float:
    """Compute safe relative difference."""

    return abs(current - golden) / max(abs(golden), 1e-8)
