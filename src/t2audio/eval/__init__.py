"""Evaluation and regression helpers for t2audio."""

from .metrics import compute_audio_stats, compute_clap_similarity, compute_signature_int16, get_last_clap_status
from .regression import compare_with_golden, load_golden_json, save_golden_json
from .reporter import build_metric_summary, write_metrics_json, write_table_csv

__all__ = [
    "build_metric_summary",
    "compare_with_golden",
    "compute_audio_stats",
    "compute_clap_similarity",
    "compute_signature_int16",
    "get_last_clap_status",
    "load_golden_json",
    "save_golden_json",
    "write_metrics_json",
    "write_table_csv",
]
