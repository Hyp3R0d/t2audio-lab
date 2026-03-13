"""Regression testing entrypoint for text-to-audio generation."""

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
    compare_with_golden,
    compute_audio_stats,
    compute_signature_int16,
    load_golden_json,
    save_golden_json,
)
from t2audio.pipelines.t2audio_pipeline import T2AudioPipeline
from t2audio.utils.audio_io import create_run_dir, ensure_dir, save_json, save_wav
from t2audio.utils.config import load_yaml_config
from t2audio.utils.logging import setup_logger
from t2audio.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    """Parse CLI args for regression testing."""

    parser = argparse.ArgumentParser(description="Run deterministic regression checks for text-to-audio generation.")
    parser.add_argument("--config", type=str, required=True, help="Path to regression YAML config.")
    parser.add_argument("--update_golden", action="store_true", help="Update the golden signatures JSON.")
    return parser.parse_args()


def main() -> None:
    """Run regression generation and compare with golden references."""

    args = parse_args()
    config = load_yaml_config(args.config)
    regression_cfg = dict(config.get("regression", {}))
    tolerances = dict(config.get("tolerances", {}))
    golden_cfg = dict(config.get("golden", {}))
    output_cfg = dict(config.get("output", {}))

    output_root = ROOT_DIR / str(output_cfg.get("output_dir", "outputs"))
    run_dir = create_run_dir(output_root, str(output_cfg.get("run_name", "m5_regression")))
    regression_dir = ensure_dir(run_dir / "regression")
    samples_dir = ensure_dir(regression_dir / "samples")
    logger = setup_logger(run_dir / "log.txt", logger_name="t2audio.regression")

    runtime_cfg = build_pipeline_config(regression_cfg)
    pipeline = T2AudioPipeline.from_config(runtime_cfg, logger=logger)
    records: list[dict[str, Any]] = []

    prompts = list(regression_cfg.get("prompts", []))
    if not prompts:
        raise ValueError("regression.prompts must contain at least one prompt entry.")

    for prompt_index, prompt_entry in enumerate(prompts):
        prompt = str(prompt_entry.get("prompt", "")).strip()
        if not prompt:
            raise ValueError(f"Prompt at index {prompt_index} is empty.")

        seed = int(prompt_entry.get("seed", prompt_index))
        duration_s = float(prompt_entry.get("duration_s", 5.0))
        set_global_seed(seed)
        waveforms, sample_rate, generation_meta = pipeline.generate(
            prompt=prompt,
            negative_prompt=str(prompt_entry.get("negative_prompt", regression_cfg.get("negative_prompt", "Low quality."))),
            duration_s=duration_s,
            seed=seed,
            steps=int(regression_cfg.get("num_inference_steps", 25)),
            guidance=float(regression_cfg.get("guidance_scale", 2.5)),
            num_waveforms=int(regression_cfg.get("num_waveforms_per_prompt", 1)),
        )
        if not waveforms:
            raise RuntimeError(f"No waveform returned for regression prompt: {prompt}")

        waveform = waveforms[0]
        sample_path = samples_dir / f"{prompt_index:04d}.wav"
        save_wav(sample_path, waveform, sample_rate)

        stats = compute_audio_stats(
            waveform=waveform,
            sr=sample_rate,
            silence_threshold=1e-4,
            clip_threshold=0.99,
        )
        record = {
            "prompt": prompt,
            "seed": seed,
            "duration_s": duration_s,
            "sample_rate": int(sample_rate),
            "signature_int16": compute_signature_int16(waveform),
            "fallback_to_stub": bool(generation_meta.get("fallback_to_stub", False)),
            "backend_used": generation_meta.get("backend_used", ""),
            "lora_path": generation_meta.get("lora_path", ""),
            "lora_scale": generation_meta.get("lora_scale", 1.0),
            "lora_loaded": bool(generation_meta.get("lora_loaded", False)),
            "output_path": str(sample_path),
            **stats,
        }
        validate_basic_expectations(record)
        records.append(record)

    report_payload = {
        "config_path": str(Path(args.config).resolve()),
        "output_dir": str(regression_dir),
        "environment": collect_environment_info(),
        "records": records,
    }

    golden_path = Path(golden_cfg.get("golden_json", "tests/golden_signatures.json"))
    if not golden_path.is_absolute():
        golden_path = ROOT_DIR / golden_path
    should_update_golden = bool(args.update_golden or golden_cfg.get("update_golden", False))

    if should_update_golden:
        save_golden_json(golden_path, records)
        report_payload["golden_updated"] = True
        save_json(regression_dir / "report.json", report_payload)
        logger.info("Golden signatures updated at %s", golden_path)
        print(f"Updated golden signatures: {golden_path}")
        return

    failures: list[dict[str, Any]] = []
    if bool(golden_cfg.get("enabled", True)):
        golden_records = load_golden_json(golden_path)
        passed, failures = compare_with_golden(records, golden_records, tolerances)
        report_payload["golden_path"] = str(golden_path)
        report_payload["passed"] = passed
        report_payload["failures"] = failures
        save_json(regression_dir / "report.json", report_payload)
        if not passed:
            logger.error("Regression test failed with %s hard failure(s)", len(failures))
            for failure in failures:
                logger.error("Regression diff: %s", failure)
            print("Regression failed.")
            for failure in failures:
                print(failure)
            raise SystemExit(1)
        logger.info("Regression passed with %s soft diff(s)", len(failures))
        print("Regression passed.")
        if failures:
            print("Soft diffs within tolerance:")
            for failure in failures:
                print(failure)
    else:
        save_json(regression_dir / "report.json", report_payload)
        logger.info("Golden comparison disabled. Current regression report saved.")
        print("Golden comparison disabled. Report saved.")


def build_pipeline_config(regression_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build a runtime pipeline config from regression settings."""

    return {
        "backend": regression_cfg.get("backend", "diffusers"),
        "pipeline_type": regression_cfg.get("pipeline_type", "audioldm2"),
        "model_id": regression_cfg.get("model_id", "cvssp/audioldm2"),
        "device": regression_cfg.get("device", "auto"),
        "dtype": regression_cfg.get("dtype", "auto"),
        "sample_rate": int(regression_cfg.get("sample_rate", 16000)),
        "lora_path": regression_cfg.get("lora_path"),
        "lora_scale": float(regression_cfg.get("lora_scale", 1.0)),
    }


def validate_basic_expectations(record: dict[str, Any]) -> None:
    """Validate file existence, duration, and sample rate expectations."""

    output_path = Path(record["output_path"])
    if not output_path.exists():
        raise FileNotFoundError(f"Expected output file does not exist: {output_path}")
    if int(record["sample_rate"]) <= 0:
        raise ValueError(f"Invalid sample rate in regression output: {record['sample_rate']}")
    duration_diff = abs(float(record["duration_s"]) - float(record["effective_duration_s"]))
    if float(record["duration_s"]) <= 0:
        raise ValueError("Regression duration_s must be positive.")
    if float(record["num_samples"]) <= 0:
        raise ValueError("Regression output has zero samples.")
    if duration_diff > max(0.75, float(record["duration_s"]) * 0.75):
        raise ValueError(f"Regression output effective duration is unexpectedly short: {record}")


def collect_environment_info() -> dict[str, Any]:
    """Collect package and runtime device info."""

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
