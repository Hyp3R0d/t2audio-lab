"""CLI entrypoint for text-to-audio inference."""

from __future__ import annotations

import argparse
import platform
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from t2audio.pipelines.t2audio_pipeline import T2AudioPipeline
from t2audio.utils.audio_io import create_run_dir, save_json, save_wav
from t2audio.utils.config import load_yaml_config
from t2audio.utils.logging import setup_logger
from t2audio.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description="Run text-to-audio inference.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--backend", type=str, default=None, help="Override backend: diffusers or stub.")
    parser.add_argument("--model_id", type=str, default=None, help="Override HuggingFace model id.")
    parser.add_argument("--prompt", type=str, default=None, help="Override prompt.")
    parser.add_argument("--negative_prompt", type=str, default=None, help="Override negative prompt.")
    parser.add_argument("--seed", type=int, default=None, help="Override seed.")
    parser.add_argument("--duration_s", type=float, default=None, help="Override audio length in seconds.")
    parser.add_argument("--duration", type=float, default=None, help="Alias for --duration_s.")
    parser.add_argument("--steps", type=int, default=None, help="Override inference steps.")
    parser.add_argument("--guidance", type=float, default=None, help="Override guidance scale.")
    parser.add_argument("--num_waveforms", type=int, default=None, help="Override number of waveforms.")
    parser.add_argument("--lora_path", type=str, default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--lora_scale", type=float, default=None, help="Optional LoRA scale.")
    parser.add_argument("--run-name", type=str, default=None, help="Override output run name.")
    return parser.parse_args()


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply CLI overrides to the loaded YAML configuration."""

    merged = dict(config)
    output_cfg = dict(merged.get("output", {}))
    merged["output"] = output_cfg

    overrides = {
        "backend": args.backend,
        "model_id": args.model_id,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "seed": args.seed,
        "audio_length_in_s": args.duration_s if args.duration_s is not None else args.duration,
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance,
        "num_waveforms_per_prompt": args.num_waveforms,
        "lora_path": args.lora_path,
        "lora_scale": args.lora_scale,
    }
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value

    if args.run_name is not None:
        output_cfg["run_name"] = args.run_name
    return merged


def collect_environment_info() -> dict[str, Any]:
    """Collect lightweight runtime environment metadata."""

    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": _safe_package_version("torch"),
        "diffusers_version": _safe_package_version("diffusers"),
        "transformers_version": _safe_package_version("transformers"),
        "accelerate_version": _safe_package_version("accelerate"),
        "torchaudio_version": _safe_package_version("torchaudio"),
        "peft_version": _safe_package_version("peft"),
        "safetensors_version": _safe_package_version("safetensors"),
    }

    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["mps_available"] = bool(
            getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        )
    except ImportError:
        info["cuda_available"] = False
        info["mps_available"] = False

    return info


def main() -> None:
    """Run one inference job and save artifacts."""

    args = parse_args()
    config = apply_overrides(load_yaml_config(args.config), args)

    output_cfg = dict(config.get("output", {}))
    output_root = ROOT_DIR / str(output_cfg.get("root_dir", "outputs"))
    run_name = str(output_cfg.get("run_name", "m2_demo"))
    run_dir = create_run_dir(output_root, run_name=run_name)
    logger = setup_logger(run_dir / "log.txt")

    logger.info("Loaded config from %s", Path(args.config).resolve())
    logger.info("Run directory: %s", run_dir)
    logger.info(
        "Requested backend=%s pipeline_type=%s model_id=%s lora_path=%s",
        config.get("backend", "diffusers"),
        config.get("pipeline_type", "audioldm2"),
        config.get("model_id", "cvssp/audioldm2"),
        config.get("lora_path", ""),
    )

    seed = int(config.get("seed", 0))
    set_global_seed(seed)

    pipeline = T2AudioPipeline.from_config(config, logger=logger)
    waveforms, sample_rate, generation_meta = pipeline.generate(
        prompt=str(config.get("prompt", "high quality rain sound in a forest")),
        negative_prompt=config.get("negative_prompt"),
        duration_s=float(config.get("audio_length_in_s", 5.0)),
        seed=seed,
        steps=int(config.get("num_inference_steps", 25)),
        guidance=float(config.get("guidance_scale", 2.5)),
        num_waveforms=int(config.get("num_waveforms_per_prompt", 1)),
    )

    artifacts: dict[str, Any] = {"log": "log.txt"}
    if bool(output_cfg.get("save_wav", True)):
        for index, waveform in enumerate(waveforms):
            wav_name = f"audio_{index}.wav"
            save_wav(run_dir / wav_name, waveform, sample_rate)
            artifacts[f"audio_{index}"] = wav_name
            logger.info("Saved waveform %s to %s", index, run_dir / wav_name)

    metadata = {
        "config_path": str(Path(args.config).resolve()),
        "output_dir": str(run_dir),
        "run_name": run_name,
        "artifacts": artifacts,
        "generation": generation_meta,
        "environment": collect_environment_info(),
    }

    if bool(output_cfg.get("save_metadata", True)):
        save_json(run_dir / "metadata.json", metadata)
        logger.info("Saved metadata to %s", run_dir / "metadata.json")


def _safe_package_version(package_name: str) -> str:
    """Return the installed package version or a clear placeholder."""

    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return "not_installed"


if __name__ == "__main__":
    main()
