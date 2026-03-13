"""Batch evaluation entrypoint for text-to-audio generation."""

from __future__ import annotations

import argparse
import platform
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from t2audio.eval import (
    build_metric_summary,
    compute_audio_stats,
    compute_clap_similarity,
    compute_signature_int16,
    get_last_clap_status,
    write_metrics_json,
    write_table_csv,
)
from t2audio.pipelines.t2audio_pipeline import T2AudioPipeline
from t2audio.utils.audio_io import create_run_dir, ensure_dir, save_wav
from t2audio.utils.config import load_yaml_config
from t2audio.utils.logging import setup_logger
from t2audio.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    """Parse CLI args for evaluation."""

    parser = argparse.ArgumentParser(description="Evaluate text-to-audio generation quality and alignment.")
    parser.add_argument("--config", type=str, required=True, help="Path to eval YAML config.")
    return parser.parse_args()


def main() -> None:
    """Run batch generation and write evaluation reports."""

    args = parse_args()
    config = load_yaml_config(args.config)
    eval_cfg = dict(config.get("eval", {}))
    metrics_cfg = dict(config.get("metrics", {}))
    output_cfg = dict(config.get("output", {}))

    output_root = ROOT_DIR / str(output_cfg.get("output_dir", "outputs"))
    run_dir = create_run_dir(output_root, str(output_cfg.get("run_name", "m5_eval")))
    eval_dir = ensure_dir(run_dir / "eval")
    samples_dir = ensure_dir(eval_dir / "samples")
    logger = setup_logger(run_dir / "log.txt", logger_name="t2audio.eval")

    prompts = load_prompts(config=config)
    max_samples = int(eval_cfg.get("max_samples", len(prompts)))
    prompts = prompts[:max_samples]
    if not prompts:
        raise ValueError("No prompts found for evaluation. Provide eval.prompts or eval.prompts_file.")

    runtime_cfg = build_pipeline_config(eval_cfg)
    pipeline = T2AudioPipeline.from_config(runtime_cfg, logger=logger)

    records: list[dict[str, Any]] = []
    clap_texts: list[str] = []
    clap_waveforms: list[Any] = []
    clap_record_indices: list[int] = []
    seed_base = int(eval_cfg.get("seed_base", 42))
    negative_prompt = str(eval_cfg.get("negative_prompt", "Low quality."))
    stats_cfg = dict(metrics_cfg.get("audio_stats", {}))

    for prompt_index, prompt_entry in enumerate(prompts):
        prompt = str(prompt_entry.get("prompt", "")).strip()
        if not prompt:
            continue
        seed = int(prompt_entry.get("seed", seed_base + prompt_index))
        duration_s = float(prompt_entry.get("duration_s", eval_cfg.get("audio_length_in_s", 5.0)))
        set_global_seed(seed)

        waveforms, sample_rate, generation_meta = pipeline.generate(
            prompt=prompt,
            negative_prompt=str(prompt_entry.get("negative_prompt", negative_prompt)),
            duration_s=duration_s,
            seed=seed,
            steps=int(eval_cfg.get("num_inference_steps", 25)),
            guidance=float(eval_cfg.get("guidance_scale", 2.5)),
            num_waveforms=int(eval_cfg.get("num_waveforms_per_prompt", 1)),
        )

        for waveform_index, waveform in enumerate(waveforms):
            stats = compute_audio_stats(
                waveform=waveform,
                sr=sample_rate,
                silence_threshold=float(stats_cfg.get("silence_threshold", 1e-4)),
                clip_threshold=float(stats_cfg.get("clip_threshold", 0.99)),
            )
            record = {
                "sample_id": f"{prompt_index:04d}_{waveform_index:02d}",
                "prompt": prompt,
                "negative_prompt": str(prompt_entry.get("negative_prompt", negative_prompt)),
                "seed": seed,
                "duration_s": duration_s,
                "sample_rate": sample_rate,
                "backend_used": generation_meta.get("backend_used", ""),
                "fallback_to_stub": bool(generation_meta.get("fallback_to_stub", False)),
                "lora_path": generation_meta.get("lora_path", ""),
                "lora_scale": generation_meta.get("lora_scale", 1.0),
                "lora_loaded": bool(generation_meta.get("lora_loaded", False)),
                "signature_int16": compute_signature_int16(waveform),
                "clap_sim": None,
                **stats,
            }
            records.append(record)
            if bool(metrics_cfg.get("clap", {}).get("enabled", True)):
                clap_texts.append(prompt)
                clap_waveforms.append(waveform)
                clap_record_indices.append(len(records) - 1)

    clap_enabled = bool(metrics_cfg.get("clap", {}).get("enabled", True))
    clap_scores: list[float] | None = None
    if clap_enabled and clap_texts:
        clap_scores = compute_clap_similarity(
            texts=clap_texts,
            waveforms=clap_waveforms,
            sr=int(eval_cfg.get("target_sr", eval_cfg.get("sample_rate", 16000))),
            clap_model_id=str(metrics_cfg.get("clap", {}).get("model_id", "laion/clap-htsat-unfused")),
            device=str(eval_cfg.get("device", "auto")),
        )
        if clap_scores is not None:
            for record_index, score in zip(clap_record_indices, clap_scores):
                records[record_index]["clap_sim"] = float(score)
        clap_status = get_last_clap_status()
    else:
        clap_status = {
            "available": False,
            "reason": "CLAP disabled in config." if not clap_enabled else "No waveforms available for CLAP.",
            "model_id": str(metrics_cfg.get("clap", {}).get("model_id", "")),
            "device": str(eval_cfg.get("device", "auto")),
        }

    save_representative_samples(
        samples_dir=samples_dir,
        records=records,
        pipeline=pipeline,
        eval_cfg=eval_cfg,
        negative_prompt=negative_prompt,
        logger=logger,
    )

    summary = build_metric_summary(
        records=records,
        numeric_keys=[
            "clap_sim",
            "mean",
            "std",
            "peak",
            "rms",
            "silence_ratio",
            "clipping_ratio",
            "effective_duration_s",
        ],
    )

    metrics_payload = {
        "config_path": str(Path(args.config).resolve()),
        "output_dir": str(eval_dir),
        "num_records": len(records),
        "clap_available": bool(clap_status.get("available", False)),
        "clap_status": clap_status,
        "environment": collect_environment_info(),
        "config": config,
        "records": records,
        "summary": summary,
    }
    write_metrics_json(eval_dir / "metrics.json", metrics_payload)
    write_table_csv(
        eval_dir / "table.csv",
        rows=records,
        fieldnames=[
            "sample_id",
            "prompt",
            "negative_prompt",
            "seed",
            "duration_s",
            "sample_rate",
            "backend_used",
            "fallback_to_stub",
            "lora_loaded",
            "lora_path",
            "lora_scale",
            "clap_sim",
            "mean",
            "std",
            "peak",
            "rms",
            "silence_ratio",
            "clipping_ratio",
            "effective_duration_s",
            "signature_int16",
        ],
    )

    logger.info("Evaluation finished with %s records", len(records))
    print("Evaluation summary:")
    for metric_name, values in summary.items():
        print(f"  {metric_name}: mean={values['mean']:.6f} p50={values['p50']:.6f} p90={values['p90']:.6f}")
    print(f"Outputs written to: {eval_dir}")


def load_prompts(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Load evaluation prompts from inline YAML or a text file."""

    eval_cfg = dict(config.get("eval", {}))
    inline_prompts = list(eval_cfg.get("prompts", []))
    if inline_prompts:
        return [item if isinstance(item, dict) else {"prompt": str(item)} for item in inline_prompts]

    prompts_file = eval_cfg.get("prompts_file")
    if prompts_file is None:
        return []

    path = Path(prompts_file)
    if not path.is_absolute():
        path = ROOT_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"Prompts file not found: {path}")

    prompts: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        prompt = line.strip()
        if not prompt or prompt.startswith("#"):
            continue
        prompts.append({"prompt": prompt})
    return prompts


def build_pipeline_config(eval_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build a runtime pipeline config from the eval config section."""

    return {
        "backend": eval_cfg.get("backend", "diffusers"),
        "pipeline_type": eval_cfg.get("pipeline_type", "audioldm2"),
        "model_id": eval_cfg.get("model_id", "cvssp/audioldm2"),
        "device": eval_cfg.get("device", "auto"),
        "dtype": eval_cfg.get("dtype", "auto"),
        "sample_rate": int(eval_cfg.get("target_sr", eval_cfg.get("sample_rate", 16000))),
        "lora_path": eval_cfg.get("lora_path"),
        "lora_scale": float(eval_cfg.get("lora_scale", 1.0)),
    }


def save_representative_samples(
    samples_dir: Path,
    records: list[dict[str, Any]],
    pipeline: T2AudioPipeline,
    eval_cfg: dict[str, Any],
    negative_prompt: str,
    logger: Any,
) -> None:
    """Save representative audio samples for manual inspection."""

    if not records:
        return

    save_topk = max(1, int(eval_cfg.get("save_topk", 5)))
    score_key = "clap_sim" if any(record.get("clap_sim") is not None for record in records) else "rms"
    sortable = [(float(record.get(score_key) or 0.0), record) for record in records]
    sortable.sort(key=lambda item: item[0], reverse=True)

    selected_records = sortable[:save_topk] + sortable[-save_topk:]
    seen_ids: set[str] = set()

    for _, record in selected_records:
        sample_id = str(record["sample_id"])
        if sample_id in seen_ids:
            continue
        seen_ids.add(sample_id)
        waveforms, sample_rate, _ = pipeline.generate(
            prompt=record["prompt"],
            negative_prompt=record.get("negative_prompt", negative_prompt),
            duration_s=float(record["duration_s"]),
            seed=int(record["seed"]),
            steps=int(eval_cfg.get("num_inference_steps", 25)),
            guidance=float(eval_cfg.get("guidance_scale", 2.5)),
            num_waveforms=1,
        )
        sample_path = samples_dir / f"{sample_id}.wav"
        save_wav(sample_path, waveforms[0], sample_rate)
        logger.info("Saved representative sample to %s", sample_path)


def collect_environment_info() -> dict[str, Any]:
    """Collect runtime package and device info."""

    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": _safe_package_version("torch"),
        "diffusers_version": _safe_package_version("diffusers"),
        "transformers_version": _safe_package_version("transformers"),
        "peft_version": _safe_package_version("peft"),
    }
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["mps_available"] = bool(
        getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    )
    return info


def _safe_package_version(package_name: str) -> str:
    """Return installed package version or a placeholder."""

    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return "not_installed"


if __name__ == "__main__":
    main()
