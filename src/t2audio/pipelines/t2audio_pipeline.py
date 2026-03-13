"""Text-to-audio generation pipeline with diffusers, stub, and toy LoRA backends."""

from __future__ import annotations

import logging
import math
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from t2audio.models.diffusion_spec import (
    DiffusersDiffusionAdapter,
    DummySpectrogramDiffusion,
    NoiseScheduler,
    instantiate_toy_denoiser,
    load_toy_lora_metadata,
)
from t2audio.models.text_encoder import DiffusersTextEncoderAdapter, SimpleTextEncoder, encode_texts_to_tensor
from t2audio.models.vocoder import DiffusersVocoderAdapter, DummyVocoder


DEFAULT_AUDIO_SAMPLE_RATE = 16000


@dataclass
class PipelineRuntimeConfig:
    """Runtime settings for pipeline construction and generation."""

    backend: str = "diffusers"
    pipeline_type: str = "audioldm2"
    model_id: str = "cvssp/audioldm2"
    device: str = "auto"
    dtype: str = "auto"
    sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE
    lora_path: str | None = None
    lora_scale: float = 1.0


class T2AudioPipeline:
    """Composable text-to-audio pipeline with backend fallback support."""

    def __init__(
        self,
        runtime_config: PipelineRuntimeConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self.runtime_config = runtime_config
        self.logger = logger or logging.getLogger("t2audio")
        self.backend = runtime_config.backend.lower()
        self.pipeline_type = runtime_config.pipeline_type.lower()
        self.model_id = runtime_config.model_id
        self.device = self._resolve_device(runtime_config.device)
        self.dtype = self._resolve_dtype(runtime_config.dtype, self.device)
        self.torch_dtype = self._resolve_torch_dtype(self.dtype)
        self.sample_rate = runtime_config.sample_rate
        self.lora_path = str(runtime_config.lora_path) if runtime_config.lora_path else ""
        self.lora_scale = float(runtime_config.lora_scale)

        self.diffusers_pipeline: Any | None = None
        self.text_encoder = SimpleTextEncoder(device=self.device)
        self.diffusion = DummySpectrogramDiffusion(device=self.device)
        self.vocoder = DummyVocoder(sample_rate=self.sample_rate, device=self.device)

        self.text_encoder_adapter: DiffusersTextEncoderAdapter | None = None
        self.diffusion_adapter: DiffusersDiffusionAdapter | None = None
        self.vocoder_adapter: DiffusersVocoderAdapter | None = None

        self._diffusers_lora_applied = False
        self._toy_lora_model: Any | None = None
        self._toy_lora_metadata: dict[str, Any] | None = None
        self._toy_scheduler: NoiseScheduler | None = None
        self._lora_status = {
            "lora_path": self.lora_path,
            "lora_scale": self.lora_scale,
            "lora_loaded": False,
            "lora_backend": "",
            "lora_error": "",
        }

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        logger: logging.Logger | None = None,
    ) -> T2AudioPipeline:
        """Build a pipeline from a repository config dictionary."""

        output_cfg = cfg.get("output", {})
        sample_rate = int(cfg.get("sample_rate", output_cfg.get("sample_rate", DEFAULT_AUDIO_SAMPLE_RATE)))
        runtime_config = PipelineRuntimeConfig(
            backend=str(cfg.get("backend", "diffusers")),
            pipeline_type=str(cfg.get("pipeline_type", "audioldm2")),
            model_id=str(cfg.get("model_id", "cvssp/audioldm2")),
            device=str(cfg.get("device", "auto")),
            dtype=str(cfg.get("dtype", "auto")),
            sample_rate=sample_rate,
            lora_path=cfg.get("lora_path"),
            lora_scale=float(cfg.get("lora_scale", 1.0)),
        )
        pipeline = cls(runtime_config=runtime_config, logger=logger)
        if pipeline.backend == "diffusers":
            pipeline._initialize_diffusers_adapters(load_pipeline=False)
        if pipeline.lora_path:
            pipeline._prepare_lora_runtime()
        return pipeline

    def set_logger(self, logger: logging.Logger | None) -> None:
        """Replace the active logger for this pipeline instance."""

        if logger is not None:
            self.logger = logger

    def generate(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        duration_s: float = 5.0,
        seed: int = 0,
        steps: int = 25,
        guidance: float = 2.5,
        num_waveforms: int = 1,
    ) -> tuple[list[list[float]], int, dict[str, Any]]:
        """Generate audio waveforms from text."""

        if self._toy_lora_metadata is not None:
            return self._generate_with_toy_lora(
                prompt=prompt,
                negative_prompt=negative_prompt,
                duration_s=duration_s,
                seed=seed,
                steps=steps,
                guidance=guidance,
                num_waveforms=num_waveforms,
            )

        if self.backend == "stub":
            self.logger.warning("FALLBACK_TO_STUB: true")
            self.logger.warning("Fallback reason: backend explicitly set to stub")
            return self._generate_with_stub(
                prompt=prompt,
                negative_prompt=negative_prompt,
                duration_s=duration_s,
                seed=seed,
                steps=steps,
                guidance=guidance,
                num_waveforms=num_waveforms,
                fallback_reason="backend explicitly set to stub",
            )

        try:
            return self._generate_with_diffusers(
                prompt=prompt,
                negative_prompt=negative_prompt,
                duration_s=duration_s,
                seed=seed,
                steps=steps,
                guidance=guidance,
                num_waveforms=num_waveforms,
            )
        except Exception as exc:  # pragma: no cover - exercised only when runtime dependencies exist
            self.logger.exception("Diffusers generation failed. Falling back to stub backend.")
            self.logger.warning("FALLBACK_TO_STUB: true")
            self.logger.warning("Fallback reason: %s", exc)
            return self._generate_with_stub(
                prompt=prompt,
                negative_prompt=negative_prompt,
                duration_s=duration_s,
                seed=seed,
                steps=steps,
                guidance=guidance,
                num_waveforms=num_waveforms,
                fallback_reason=f"{type(exc).__name__}: {exc}",
                traceback_text=traceback.format_exc(),
            )

    def _generate_with_diffusers(
        self,
        prompt: str,
        negative_prompt: str | None,
        duration_s: float,
        seed: int,
        steps: int,
        guidance: float,
        num_waveforms: int,
    ) -> tuple[list[list[float]], int, dict[str, Any]]:
        """Run real audio generation through a diffusers pipeline."""

        load_started_at = time.perf_counter()
        had_pipeline = self.diffusers_pipeline is not None
        self._initialize_diffusers_adapters(load_pipeline=True)
        load_time_s = 0.0 if had_pipeline else (time.perf_counter() - load_started_at)
        assert self.diffusers_pipeline is not None
        self._apply_diffusers_lora_if_needed()

        generator_device = "cuda" if self.device.startswith("cuda") else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(seed)

        pipe = self.diffusers_pipeline
        diffusion_started_at = time.perf_counter()
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            audio_length_in_s=float(duration_s),
            num_inference_steps=int(steps),
            guidance_scale=float(guidance),
            num_waveforms_per_prompt=int(num_waveforms),
            generator=generator,
            output_type="np",
        )
        diffusion_time_s = time.perf_counter() - diffusion_started_at

        raw_audios = getattr(result, "audios", None)
        if raw_audios is None and isinstance(result, tuple) and result:
            raw_audios = result[0]
        if raw_audios is None:
            raise RuntimeError("Diffusers pipeline returned no audio data.")

        waveforms = self._normalize_generated_audios(raw_audios)
        sample_rate, assumed = self._infer_sample_rate(pipe, duration_s=duration_s, waveform=waveforms[0])

        meta = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": int(seed),
            "audio_length_in_s": float(duration_s),
            "num_inference_steps": int(steps),
            "guidance_scale": float(guidance),
            "num_waveforms_per_prompt": int(num_waveforms),
            "backend_requested": self.backend,
            "backend_used": "diffusers",
            "pipeline_type": self.pipeline_type,
            "model_id": self.model_id,
            "device": self.device,
            "dtype": self.dtype,
            "torch_dtype": self.dtype,
            "sample_rate": int(sample_rate),
            "assumed_sample_rate": bool(assumed),
            "FALLBACK_TO_STUB": False,
            "fallback_to_stub": False,
            "fallback_reason": "",
            "fallback_traceback": "",
            "waveform_stats": [self._compute_waveform_stats(waveform, sample_rate) for waveform in waveforms],
            "component_adapters": self._collect_adapter_metadata(prompt=prompt, negative_prompt=negative_prompt),
            "stage_times": {
                "load_s": round(load_time_s, 4),
                "diffusion_s": round(diffusion_time_s, 4),
                "save_s": 0.0,
            },
            **self._lora_status,
        }
        self.logger.info("FALLBACK_TO_STUB: false")
        self.logger.info("Generated %s waveform(s) with diffusers backend", len(waveforms))
        self.logger.info("Stage times: load_s=%.4f diffusion_s=%.4f", load_time_s, diffusion_time_s)
        return waveforms, sample_rate, meta

    def _generate_with_toy_lora(
        self,
        prompt: str,
        negative_prompt: str | None,
        duration_s: float,
        seed: int,
        steps: int,
        guidance: float,
        num_waveforms: int,
    ) -> tuple[list[list[float]], int, dict[str, Any]]:
        """Generate audio using the toy LoRA inference path."""

        if self._toy_lora_model is None or self._toy_lora_metadata is None:
            raise RuntimeError("Toy LoRA metadata was requested but the model is not initialized.")

        init_started_at = time.perf_counter()
        scheduler = self._toy_scheduler or NoiseScheduler(
            num_train_timesteps=int(self._toy_lora_metadata["toy_model"]["max_timesteps"])
        )
        self._toy_scheduler = scheduler
        scheduler.set_timesteps(steps, self.device)
        load_time_s = time.perf_counter() - init_started_at

        n_mels = int(self._toy_lora_metadata["toy_model"]["n_mels"])
        hop_length = int(self._toy_lora_metadata.get("data", {}).get("hop_length", 160))
        frames = max(8, int(duration_s * self.sample_rate / hop_length))
        text_dim = int(self._toy_lora_metadata["toy_model"]["text_embedding_dim"])

        waveforms: list[list[float]] = []
        diffusion_started_at = time.perf_counter()
        for waveform_index in range(num_waveforms):
            generator = torch.Generator(device="cpu").manual_seed(seed + waveform_index)
            latents = torch.randn((1, 1, n_mels, frames), generator=generator, dtype=torch.float32, device=self.device)
            text_embeddings = encode_texts_to_tensor([f"{prompt}||{negative_prompt or ''}"], text_dim, self.device)

            for timestep in scheduler.timesteps:
                timestep_tensor = (
                    timestep.unsqueeze(0).to(self.device)
                    if isinstance(timestep, torch.Tensor)
                    else torch.tensor([int(timestep)], device=self.device, dtype=torch.long)
                )
                with torch.no_grad():
                    noise_pred = self._toy_lora_model(latents, timestep_tensor, text_embeddings)
                noise_pred = noise_pred * max(self.lora_scale, 1e-6)
                scheduler_output = scheduler.step(noise_pred, timestep_tensor[0], latents)
                latents = getattr(scheduler_output, "prev_sample", None)
                if latents is None:
                    latents = getattr(scheduler_output, "latents", scheduler_output)

            mel_latent = latents.squeeze(0).squeeze(0).detach().cpu()
            waveform = self.vocoder.decode(
                latents=mel_latent.tolist(),
                duration_s=duration_s,
                sample_rate=self.sample_rate,
            )
            waveforms.append(self._postprocess(waveform, sr=self.sample_rate, duration_s=duration_s))
        diffusion_time_s = time.perf_counter() - diffusion_started_at

        meta = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": int(seed),
            "audio_length_in_s": float(duration_s),
            "num_inference_steps": int(steps),
            "guidance_scale": float(guidance),
            "num_waveforms_per_prompt": int(num_waveforms),
            "backend_requested": self.backend,
            "backend_used": "toy_mel_lora",
            "pipeline_type": self.pipeline_type,
            "model_id": self.model_id,
            "device": self.device,
            "dtype": self.dtype,
            "torch_dtype": self.dtype,
            "sample_rate": int(self.sample_rate),
            "assumed_sample_rate": False,
            "FALLBACK_TO_STUB": False,
            "fallback_to_stub": False,
            "fallback_reason": "",
            "fallback_traceback": "",
            "waveform_stats": [self._compute_waveform_stats(waveform, self.sample_rate) for waveform in waveforms],
            "component_adapters": {
                "text_encoder": {"encoder_type": "hash_tensor"},
                "diffusion": {"adapter_type": "toy_mel_diffusion"},
                "vocoder": {"vocoder_type": "stub_procedural"},
            },
            "stage_times": {
                "load_s": round(load_time_s, 4),
                "diffusion_s": round(diffusion_time_s, 4),
                "save_s": 0.0,
            },
            **self._lora_status,
            "toy_lora_metadata": self._toy_lora_metadata,
        }
        self.logger.info("Using toy LoRA inference path from %s", self.lora_path)
        return waveforms, self.sample_rate, meta

    def _generate_with_stub(
        self,
        prompt: str,
        negative_prompt: str | None,
        duration_s: float,
        seed: int,
        steps: int,
        guidance: float,
        num_waveforms: int,
        fallback_reason: str,
        traceback_text: str | None = None,
    ) -> tuple[list[list[float]], int, dict[str, Any]]:
        """Run deterministic stub generation."""

        diffusion_started_at = time.perf_counter()
        waveforms: list[list[float]] = []
        for index in range(num_waveforms):
            encoded = self.text_encoder.encode(prompt=prompt, negative_prompt=negative_prompt)
            latent_output = self.diffusion.sample(
                text_embeddings=encoded.embeddings,
                duration_s=duration_s,
                sample_rate=self.sample_rate,
                steps=steps,
                guidance_scale=guidance,
                seed=seed + index,
            )
            waveform = self.vocoder.decode(
                latents=latent_output.latents,
                duration_s=duration_s,
                sample_rate=self.sample_rate,
            )
            if self.lora_path:
                waveform = self._apply_stub_lora_hint(waveform)
            waveforms.append(self._postprocess(waveform, sr=self.sample_rate, duration_s=duration_s))
        diffusion_time_s = time.perf_counter() - diffusion_started_at

        meta = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": int(seed),
            "audio_length_in_s": float(duration_s),
            "num_inference_steps": int(steps),
            "guidance_scale": float(guidance),
            "num_waveforms_per_prompt": int(num_waveforms),
            "backend_requested": self.backend,
            "backend_used": "stub",
            "pipeline_type": self.pipeline_type,
            "model_id": self.model_id,
            "device": self.device,
            "dtype": self.dtype,
            "torch_dtype": self.dtype,
            "sample_rate": int(self.sample_rate),
            "assumed_sample_rate": False,
            "FALLBACK_TO_STUB": True,
            "fallback_to_stub": True,
            "fallback_reason": fallback_reason,
            "fallback_traceback": traceback_text or "",
            "waveform_stats": [self._compute_waveform_stats(waveform, self.sample_rate) for waveform in waveforms],
            "component_adapters": {
                "text_encoder": {"encoder_type": "stub_hash"},
                "diffusion": {"diffusion_type": "stub"},
                "vocoder": {"vocoder_type": "stub_procedural"},
            },
            "stage_times": {
                "load_s": 0.0,
                "diffusion_s": round(diffusion_time_s, 4),
                "save_s": 0.0,
            },
            **self._lora_status,
        }
        self.logger.info("Stage times: load_s=0.0000 diffusion_s=%.4f", diffusion_time_s)
        return waveforms, self.sample_rate, meta

    def _prepare_lora_runtime(self) -> None:
        """Prepare LoRA loading metadata without failing pipeline construction."""

        lora_root = Path(self.lora_path)
        if not lora_root.exists():
            self._lora_status["lora_error"] = f"LoRA path does not exist: {lora_root}"
            return

        toy_metadata_path = lora_root / "toy_lora_metadata.json"
        if toy_metadata_path.exists():
            try:
                self._toy_lora_metadata = load_toy_lora_metadata(toy_metadata_path)
                self._toy_lora_model = self._load_toy_lora_model(lora_root, self._toy_lora_metadata)
                self._lora_status.update(
                    {
                        "lora_loaded": True,
                        "lora_backend": "toy_mel_diffusion",
                        "lora_error": "",
                    }
                )
            except Exception as exc:
                self._lora_status["lora_error"] = f"Failed to load toy LoRA: {exc}"
            return

        self._lora_status["lora_backend"] = "diffusers_or_peft"

    def _load_toy_lora_model(self, lora_root: Path, metadata: dict[str, Any]) -> Any:
        """Load a toy PEFT adapter for inference."""

        base_model = instantiate_toy_denoiser(metadata["toy_model"]).to(self.device)
        try:
            from peft import PeftModel

            model = PeftModel.from_pretrained(base_model, str(lora_root))
            model.eval()
            return model
        except Exception as exc:
            raise RuntimeError(f"Failed to load PEFT toy LoRA adapter from {lora_root}: {exc}") from exc

    def _initialize_diffusers_adapters(self, load_pipeline: bool) -> None:
        """Create diffusers pipeline adapters, loading the full pipeline if requested."""

        if load_pipeline and self.diffusers_pipeline is None:
            self.diffusers_pipeline = self._load_diffusers_pipeline()
        if self.diffusers_pipeline is not None:
            self.text_encoder_adapter = DiffusersTextEncoderAdapter(self.diffusers_pipeline)
            self.diffusion_adapter = DiffusersDiffusionAdapter(self.diffusers_pipeline)
            self.vocoder_adapter = DiffusersVocoderAdapter(self.diffusers_pipeline)

    def _load_diffusers_pipeline(self) -> Any:
        """Load a diffusers AudioLDM-style pipeline."""

        if self.pipeline_type not in {"audioldm", "audioldm2"}:
            raise ValueError(f"Unsupported pipeline_type: {self.pipeline_type}")

        try:
            if self.pipeline_type == "audioldm2":
                from diffusers import AudioLDM2Pipeline as DiffusersPipeline
            else:
                from diffusers import AudioLDMPipeline as DiffusersPipeline
        except ImportError as exc:
            raise ImportError(
                "diffusers is required for backend='diffusers'. Install dependencies from requirements.txt."
            ) from exc

        kwargs: dict[str, Any] = {}
        if self.torch_dtype is not None:
            kwargs["torch_dtype"] = self.torch_dtype

        pipe = DiffusersPipeline.from_pretrained(self.model_id, **kwargs)
        if hasattr(pipe, "set_progress_bar_config"):
            pipe.set_progress_bar_config(disable=True)
        if hasattr(pipe, "to"):
            pipe = pipe.to(self.device)

        self.logger.info(
            "Loaded diffusers pipeline: type=%s model_id=%s device=%s dtype=%s",
            self.pipeline_type,
            self.model_id,
            self.device,
            self.dtype,
        )
        return pipe

    def _apply_diffusers_lora_if_needed(self) -> None:
        """Load diffusers-native LoRA weights if configured."""

        if not self.lora_path or self._diffusers_lora_applied or self.diffusers_pipeline is None:
            return
        lora_root = Path(self.lora_path)
        if not lora_root.exists() or (lora_root / "toy_lora_metadata.json").exists():
            return

        try:
            if hasattr(self.diffusers_pipeline, "load_lora_weights"):
                self.diffusers_pipeline.load_lora_weights(str(lora_root))
                if hasattr(self.diffusers_pipeline, "fuse_lora"):
                    self.diffusers_pipeline.fuse_lora(lora_scale=self.lora_scale)
                self._lora_status.update(
                    {
                        "lora_loaded": True,
                        "lora_backend": "diffusers",
                        "lora_error": "",
                    }
                )
                self._diffusers_lora_applied = True
                self.logger.info("Loaded diffusers LoRA from %s", lora_root)
                return
            self._lora_status["lora_error"] = "Diffusers pipeline does not expose load_lora_weights."
        except Exception as exc:
            self._lora_status["lora_error"] = f"Failed to load diffusers LoRA: {exc}"
            self.logger.warning(self._lora_status["lora_error"])

    def _apply_stub_lora_hint(self, waveform: list[float]) -> list[float]:
        """Apply a deterministic waveform modulation when only stub inference is available."""

        scale = max(0.0, self.lora_scale)
        return [sample * (1.0 + 0.05 * scale) for sample in waveform]

    def _collect_adapter_metadata(self, prompt: str, negative_prompt: str | None) -> dict[str, Any]:
        """Collect lightweight metadata from component adapters."""

        text_meta = {}
        diffusion_meta = {}
        vocoder_meta = {}

        if self.text_encoder_adapter is not None:
            encoded = self.text_encoder_adapter.encode(prompt=prompt, negative_prompt=negative_prompt)
            if encoded is not None:
                text_meta = encoded.metadata
        if self.diffusion_adapter is not None:
            diffusion_meta = {
                "adapter_type": "diffusers",
                "has_unet": self.diffusion_adapter.unet is not None,
                "has_scheduler": self.diffusion_adapter.scheduler is not None,
            }
        if self.vocoder_adapter is not None:
            vocoder_meta = {
                "adapter_type": "diffusers",
                "has_vocoder": self.vocoder_adapter.vocoder is not None,
                "has_vae": self.vocoder_adapter.vae is not None,
            }

        return {
            "text_encoder": text_meta,
            "diffusion": diffusion_meta,
            "vocoder": vocoder_meta,
        }

    def _infer_sample_rate(self, pipe: Any, duration_s: float, waveform: list[float]) -> tuple[int, bool]:
        """Infer the sample rate from known pipeline attributes."""

        candidates = [
            getattr(pipe, "sample_rate", None),
            getattr(getattr(pipe, "vocoder", None), "sample_rate", None),
            getattr(getattr(getattr(pipe, "vocoder", None), "config", None), "sampling_rate", None),
            getattr(getattr(getattr(pipe, "vae", None), "config", None), "sampling_rate", None),
            getattr(getattr(pipe, "mel", None), "sample_rate", None),
        ]
        for candidate in candidates:
            if isinstance(candidate, int) and candidate > 0:
                return candidate, False

        inferred_from_shape = int(round(len(waveform) / max(duration_s, 1e-6)))
        if inferred_from_shape > 0:
            return inferred_from_shape, True
        return DEFAULT_AUDIO_SAMPLE_RATE, True

    def _normalize_generated_audios(self, audios: Any) -> list[list[float]]:
        """Normalize diffusers output into a list of mono float waveforms."""

        data = audios.tolist() if hasattr(audios, "tolist") else audios
        if not isinstance(data, list):
            raise TypeError(f"Unsupported audio output type: {type(audios)!r}")
        if not data:
            return []

        if isinstance(data[0], (int, float)):
            return [self._to_float_list(data)]

        first = data[0]
        if isinstance(first, list) and first and isinstance(first[0], (int, float)):
            return [self._to_float_list(item) for item in data]

        if isinstance(first, list) and first and isinstance(first[0], list):
            waveforms: list[list[float]] = []
            for item in data:
                channels = [self._to_float_list(channel) for channel in item]
                num_samples = min(len(channel) for channel in channels) if channels else 0
                waveform = []
                for sample_idx in range(num_samples):
                    waveform.append(sum(channel[sample_idx] for channel in channels) / max(1, len(channels)))
                waveforms.append(waveform)
            return waveforms

        raise TypeError("Unsupported diffusers audio output shape.")

    def _postprocess(self, waveform: list[float], sr: int, duration_s: float) -> list[float]:
        """Normalize and force the waveform to a fixed duration."""

        num_samples = max(1, int(sr * duration_s))
        if len(waveform) > num_samples:
            waveform = waveform[:num_samples]
        elif len(waveform) < num_samples:
            waveform = waveform + [0.0] * (num_samples - len(waveform))

        peak = max(max(abs(sample) for sample in waveform), 1e-6)
        return [0.95 * sample / peak for sample in waveform]

    def _compute_waveform_stats(self, waveform: list[float], sample_rate: int) -> dict[str, Any]:
        """Compute stable waveform statistics for regression checks."""

        if not waveform:
            return {
                "num_samples": 0,
                "duration_s": 0.0,
                "mean": 0.0,
                "std": 0.0,
                "peak": 0.0,
                "rms": 0.0,
                "min": 0.0,
                "max": 0.0,
            }

        num_samples = len(waveform)
        mean = sum(waveform) / num_samples
        variance = sum((value - mean) ** 2 for value in waveform) / num_samples
        peak = max(abs(value) for value in waveform)
        rms = math.sqrt(sum(value * value for value in waveform) / num_samples)
        return {
            "num_samples": num_samples,
            "duration_s": round(num_samples / max(1, sample_rate), 10),
            "mean": round(mean, 10),
            "std": round(math.sqrt(variance), 10),
            "peak": round(peak, 10),
            "rms": round(rms, 10),
            "min": round(min(waveform), 10),
            "max": round(max(waveform), 10),
        }

    def _resolve_device(self, requested: str) -> str:
        """Resolve the runtime device string."""

        requested_lower = requested.lower()
        if requested_lower != "auto":
            return requested_lower
        if torch.cuda.is_available():
            return "cuda"
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(self, requested: str, device: str) -> str:
        """Resolve the runtime dtype string."""

        requested_lower = requested.lower()
        if requested_lower == "fp16":
            requested_lower = "float16"
        elif requested_lower == "fp32":
            requested_lower = "float32"

        if requested_lower != "auto":
            if device == "cpu" and requested_lower in {"float16", "bfloat16"}:
                return "float32"
            return requested_lower

        if device.startswith("cuda"):
            return "float16"
        if device == "mps":
            return "float16"
        return "float32"

    def _resolve_torch_dtype(self, dtype_name: str) -> Any | None:
        """Resolve torch dtype for pipeline loading."""

        mapping = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }
        return mapping.get(dtype_name, torch.float32)

    def _to_float_list(self, values: list[Any]) -> list[float]:
        """Convert a numeric list to float values."""

        return [float(value) for value in values]
