"""Gradio web demo for text-to-audio generation."""

from __future__ import annotations

import platform
import sys
import time
import zipfile
from collections import OrderedDict
from importlib import metadata as importlib_metadata
from pathlib import Path
from threading import Lock
from typing import Any

import gradio as gr


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from t2audio.pipelines.t2audio_pipeline import T2AudioPipeline
from t2audio.utils.audio_io import create_run_dir, save_json, save_wav
from t2audio.utils.config import load_yaml_config
from t2audio.utils.logging import setup_logger
from t2audio.utils.seed import set_global_seed


CONFIG_PATH = ROOT_DIR / "configs" / "infer.yaml"
MAX_AUDIO_PLAYERS = 4
PIPELINE_CACHE_SIZE = 2
PIPELINE_CACHE: OrderedDict[tuple[str, str, str, str, str, str, float], T2AudioPipeline] = OrderedDict()
PIPELINE_CACHE_LOCK = Lock()


def load_default_config() -> dict[str, Any]:
    """Load the default inference config from disk."""

    return load_yaml_config(CONFIG_PATH)


def get_pipeline_from_cache(
    config: dict[str, Any],
    logger: Any,
) -> tuple[T2AudioPipeline, bool, tuple[str, str, str, str, str, str, float]]:
    """Return a cached pipeline instance or create one."""

    key = (
        str(config.get("backend", "diffusers")),
        str(config.get("pipeline_type", "audioldm2")),
        str(config.get("model_id", "cvssp/audioldm2")),
        str(config.get("device", "auto")),
        str(config.get("dtype", "auto")),
        str(config.get("lora_path", "")),
        float(config.get("lora_scale", 1.0)),
    )

    with PIPELINE_CACHE_LOCK:
        pipeline = PIPELINE_CACHE.get(key)
        if pipeline is not None:
            PIPELINE_CACHE.move_to_end(key)
            pipeline.set_logger(logger)
            return pipeline, True, key

        pipeline = T2AudioPipeline.from_config(config, logger=logger)
        PIPELINE_CACHE[key] = pipeline
        while len(PIPELINE_CACHE) > PIPELINE_CACHE_SIZE:
            PIPELINE_CACHE.popitem(last=False)
        return pipeline, False, key


def build_runtime_config(
    prompt: str,
    negative_prompt: str,
    duration_s: float,
    seed: int,
    steps: int,
    guidance: float,
    num_waveforms: int,
    backend: str,
    pipeline_type: str,
    model_id: str,
    device: str,
    dtype: str,
    lora_path: str,
    lora_scale: float,
) -> dict[str, Any]:
    """Merge UI inputs on top of the repository default config."""

    config = dict(load_default_config())
    output_cfg = dict(config.get("output", {}))
    config["output"] = output_cfg

    config.update(
        {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "audio_length_in_s": float(duration_s),
            "seed": int(seed),
            "num_inference_steps": int(steps),
            "guidance_scale": float(guidance),
            "num_waveforms_per_prompt": int(num_waveforms),
            "backend": backend,
            "pipeline_type": pipeline_type,
            "model_id": model_id,
            "device": device,
            "dtype": dtype,
            "lora_path": lora_path.strip() or None,
            "lora_scale": float(lora_scale),
        }
    )
    output_cfg.setdefault("root_dir", "outputs")
    output_cfg.setdefault("run_name", "m2_demo")
    output_cfg["save_log"] = True
    output_cfg["save_metadata"] = True
    output_cfg["save_wav"] = True
    return config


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
        "gradio_version": _safe_package_version("gradio"),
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


def default_form_values() -> list[Any]:
    """Return default values for the UI inputs."""

    cfg = load_default_config()
    return [
        str(cfg.get("prompt", "high quality rain sound in a forest")),
        str(cfg.get("negative_prompt", "Low quality.")),
        float(cfg.get("audio_length_in_s", 5.0)),
        int(cfg.get("seed", 42)),
        int(cfg.get("num_inference_steps", 25)),
        float(cfg.get("guidance_scale", 2.5)),
        int(cfg.get("num_waveforms_per_prompt", 1)),
        str(cfg.get("backend", "diffusers")),
        str(cfg.get("pipeline_type", "audioldm2")),
        str(cfg.get("model_id", "cvssp/audioldm2")),
        str(cfg.get("device", "auto")),
        _ui_dtype_value(str(cfg.get("dtype", "auto"))),
        str(cfg.get("lora_path", "")),
        float(cfg.get("lora_scale", 1.0)),
    ]


def clear_outputs() -> list[Any]:
    """Clear output components while leaving the form intact."""

    outputs: list[Any] = []
    for _ in range(MAX_AUDIO_PLAYERS):
        outputs.append(gr.update(value=None, visible=False))
    outputs.extend(
        [
            gr.update(value=None, visible=False),
            gr.update(value=[]),
            {},
            [],
            "",
            "",
        ]
    )
    return outputs


def on_generate(
    prompt: str,
    negative_prompt: str,
    duration_s: float,
    seed: int,
    steps: int,
    guidance: float,
    num_waveforms: int,
    backend: str,
    pipeline_type: str,
    model_id: str,
    device: str,
    dtype: str,
    lora_path: str,
    lora_scale: float,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
) -> list[Any]:
    """Generate audio from the Gradio UI and persist artifacts."""

    duration_s = min(10.0, max(2.0, float(duration_s)))
    steps = min(100, max(5, int(steps)))
    guidance = min(10.0, max(0.0, float(guidance)))
    num_waveforms = min(MAX_AUDIO_PLAYERS, max(1, int(num_waveforms)))

    progress(0.02, desc="Loading config")
    config = build_runtime_config(
        prompt=prompt,
        negative_prompt=negative_prompt,
        duration_s=duration_s,
        seed=seed,
        steps=steps,
        guidance=guidance,
        num_waveforms=num_waveforms,
        backend=backend,
        pipeline_type=pipeline_type,
        model_id=model_id,
        device=device,
        dtype=dtype,
        lora_path=lora_path,
        lora_scale=lora_scale,
    )

    output_cfg = dict(config.get("output", {}))
    run_dir = create_run_dir(ROOT_DIR / str(output_cfg.get("root_dir", "outputs")), output_cfg.get("run_name", "m2_demo"))
    logger = setup_logger(run_dir / "log.txt")

    progress(0.10, desc="Preparing pipeline")
    pipeline, cache_hit, cache_key = get_pipeline_from_cache(config, logger=logger)
    logger.info("Pipeline cache %s for key=%s", "hit" if cache_hit else "miss", cache_key)

    progress(0.20, desc="Seeding")
    set_global_seed(int(seed))

    progress(0.30, desc="Generating audio")
    generation_started_at = time.perf_counter()
    waveforms, sample_rate, generation_meta = pipeline.generate(
        prompt=prompt,
        negative_prompt=negative_prompt,
        duration_s=duration_s,
        seed=int(seed),
        steps=steps,
        guidance=guidance,
        num_waveforms=num_waveforms,
    )
    generation_elapsed_s = time.perf_counter() - generation_started_at

    progress(0.75, desc="Saving outputs")
    save_started_at = time.perf_counter()
    audio_paths: list[Path] = []
    artifact_paths: list[str] = []
    for index, waveform in enumerate(waveforms):
        audio_path = run_dir / f"audio_{index}.wav"
        save_wav(audio_path, waveform, sample_rate)
        audio_paths.append(audio_path)
        artifact_paths.append(str(audio_path))
        logger.info("Saved waveform %s to %s", index, audio_path)

    zip_path: Path | None = None
    if len(audio_paths) > 1:
        zip_path = run_dir / "audios.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
            for audio_path in audio_paths:
                zip_file.write(audio_path, arcname=audio_path.name)
        artifact_paths.append(str(zip_path))
        logger.info("Saved batch zip to %s", zip_path)

    save_elapsed_s = time.perf_counter() - save_started_at
    generation_meta.setdefault("stage_times", {})
    generation_meta["stage_times"]["save_s"] = round(save_elapsed_s, 4)
    generation_meta["cache_hit"] = cache_hit
    generation_meta["generation_elapsed_s"] = round(generation_elapsed_s, 4)

    metadata = {
        "config_path": str(CONFIG_PATH.resolve()),
        "output_dir": str(run_dir),
        "run_name": str(output_cfg.get("run_name", "m2_demo")),
        "artifacts": {
            **{f"audio_{index}": path.name for index, path in enumerate(audio_paths)},
            "zip_path": zip_path.name if zip_path is not None else "",
            "log": "log.txt",
        },
        "generation": generation_meta,
        "environment": collect_environment_info(),
        "ui_inputs": {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "duration_s": duration_s,
            "seed": int(seed),
            "steps": steps,
            "guidance": guidance,
            "num_waveforms": num_waveforms,
            "backend": backend,
            "pipeline_type": pipeline_type,
            "model_id": model_id,
            "device": device,
            "dtype": dtype,
            "lora_path": lora_path,
            "lora_scale": float(lora_scale),
        },
    }

    metadata_path = run_dir / "metadata.json"
    save_json(metadata_path, metadata)
    artifact_paths.extend([str(metadata_path), str(run_dir / "log.txt")])
    logger.info("Saved metadata to %s", metadata_path)

    progress(0.95, desc="Preparing results")
    stats_rows = generation_meta.get("waveform_stats", [])
    status_message = build_status_message(
        generation_meta=generation_meta,
        sample_rate=sample_rate,
        cache_hit=cache_hit,
        run_dir=run_dir,
    )
    stats_table_rows = [
        [
            row.get("num_samples", 0),
            row.get("duration_s", 0.0),
            row.get("mean", 0.0),
            row.get("std", 0.0),
            row.get("peak", 0.0),
            row.get("rms", 0.0),
            row.get("min", 0.0),
            row.get("max", 0.0),
        ]
        for row in stats_rows
    ]

    audio_updates: list[Any] = []
    for index in range(MAX_AUDIO_PLAYERS):
        if index < len(audio_paths):
            audio_updates.append(gr.update(value=str(audio_paths[index]), visible=True))
        else:
            audio_updates.append(gr.update(value=None, visible=False))

    zip_update = gr.update(value=str(zip_path), visible=zip_path is not None)
    outputs: list[Any] = audio_updates
    outputs.extend(
        [
            zip_update,
            artifact_paths,
            metadata,
            stats_table_rows,
            status_message,
            str(run_dir),
        ]
    )
    progress(1.0, desc="Done")
    return outputs


def build_status_message(
    generation_meta: dict[str, Any],
    sample_rate: int,
    cache_hit: bool,
    run_dir: Path,
) -> str:
    """Build a human-readable status summary for the UI."""

    fallback = bool(generation_meta.get("fallback_to_stub", generation_meta.get("FALLBACK_TO_STUB", False)))
    lora_loaded = bool(generation_meta.get("lora_loaded", False))
    if fallback:
        status = "Status: generation completed with fallback to stub."
    else:
        status = "Status: generation completed successfully."

    parts = [
        status,
        f"Run directory: {run_dir}",
        f"Backend used: {generation_meta.get('backend_used', 'unknown')}",
        f"Sample rate: {sample_rate}",
        f"Cache hit: {cache_hit}",
        f"LoRA loaded: {lora_loaded}",
    ]

    stage_times = generation_meta.get("stage_times", {})
    if stage_times:
        parts.append(
            "Stage times: load={load_s}s diffusion={diffusion_s}s save={save_s}s".format(
                load_s=stage_times.get("load_s", 0.0),
                diffusion_s=stage_times.get("diffusion_s", 0.0),
                save_s=stage_times.get("save_s", 0.0),
            )
        )

    if generation_meta.get("lora_path"):
        parts.append(f"LoRA path: {generation_meta.get('lora_path')}")
    if generation_meta.get("lora_error"):
        parts.append(f"LoRA error: {generation_meta.get('lora_error')}")
    if fallback:
        parts.append(f"Fallback reason: {generation_meta.get('fallback_reason', '')}")

    return "\n".join(parts)


def _ui_dtype_value(dtype_name: str) -> str:
    """Map internal dtype naming to UI dropdown values."""

    if dtype_name == "float16":
        return "fp16"
    if dtype_name == "float32":
        return "fp32"
    return dtype_name


def _safe_package_version(package_name: str) -> str:
    """Return the installed package version or a clear placeholder."""

    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return "not_installed"


def build_app() -> gr.Blocks:
    """Create the Gradio application."""

    defaults = default_form_values()

    with gr.Blocks(title="t2audio-lab Demo") as demo:
        gr.Markdown(
            """
            # t2audio-lab
            Text-to-SFX demo using AudioLDM, AudioLDM2, or toy LoRA adapters.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(label="Prompt", lines=3, value=defaults[0], placeholder="rain hitting a window at night")
                negative_prompt = gr.Textbox(label="Negative Prompt", lines=2, value=defaults[1])
                duration_s = gr.Slider(label="Duration (s)", minimum=2, maximum=10, step=0.5, value=defaults[2])
                seed = gr.Number(label="Seed", value=defaults[3], precision=0)
                steps = gr.Slider(label="Steps", minimum=5, maximum=100, step=1, value=defaults[4])
                guidance = gr.Slider(label="Guidance", minimum=0, maximum=10, step=0.1, value=defaults[5])
                num_waveforms = gr.Slider(
                    label="Num Waveforms",
                    minimum=1,
                    maximum=MAX_AUDIO_PLAYERS,
                    step=1,
                    value=min(MAX_AUDIO_PLAYERS, defaults[6]),
                )
                backend = gr.Dropdown(label="Backend", choices=["diffusers", "stub"], value=defaults[7])
                pipeline_type = gr.Dropdown(label="Pipeline Type", choices=["audioldm2", "audioldm"], value=defaults[8])
                model_id = gr.Textbox(label="Model ID", value=defaults[9])
                device = gr.Dropdown(label="Device", choices=["auto", "cuda", "cpu"], value=defaults[10])
                dtype = gr.Dropdown(label="DType", choices=["auto", "fp16", "fp32"], value=defaults[11])
                lora_path = gr.Textbox(label="LoRA Path", value=defaults[12], placeholder="outputs/<run_id>/lora")
                lora_scale = gr.Slider(label="LoRA Scale", minimum=0.0, maximum=2.0, step=0.05, value=defaults[13])

                with gr.Row():
                    generate_button = gr.Button("Generate", variant="primary")
                    load_defaults_button = gr.Button("Load Default Config")
                    clear_button = gr.Button("Clear")

            with gr.Column(scale=1):
                status_box = gr.Textbox(label="Status", lines=8, interactive=False)
                output_dir_box = gr.Textbox(label="Output Directory", interactive=False)
                audio_outputs = [
                    gr.Audio(label=f"Audio {index}", type="filepath", visible=False)
                    for index in range(MAX_AUDIO_PLAYERS)
                ]
                zip_file = gr.File(label="Batch ZIP", visible=False)
                artifact_files = gr.Files(label="Artifacts")
                stats_table = gr.Dataframe(
                    label="Waveform Stats",
                    headers=["num_samples", "duration_s", "mean", "std", "peak", "rms", "min", "max"],
                    datatype=["number"] * 8,
                    interactive=False,
                    wrap=True,
                )
                metadata_json = gr.JSON(label="Metadata")

        generate_button.click(
            fn=on_generate,
            inputs=[
                prompt,
                negative_prompt,
                duration_s,
                seed,
                steps,
                guidance,
                num_waveforms,
                backend,
                pipeline_type,
                model_id,
                device,
                dtype,
                lora_path,
                lora_scale,
            ],
            outputs=audio_outputs + [zip_file, artifact_files, metadata_json, stats_table, status_box, output_dir_box],
        )

        load_defaults_button.click(
            fn=default_form_values,
            outputs=[
                prompt,
                negative_prompt,
                duration_s,
                seed,
                steps,
                guidance,
                num_waveforms,
                backend,
                pipeline_type,
                model_id,
                device,
                dtype,
                lora_path,
                lora_scale,
            ],
        )

        clear_button.click(
            fn=clear_outputs,
            outputs=audio_outputs + [zip_file, artifact_files, metadata_json, stats_table, status_box, output_dir_box],
        )

    return demo.queue()


def main() -> None:
    """Launch the Gradio application."""

    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
