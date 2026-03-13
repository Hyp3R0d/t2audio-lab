"""Diffusion models, schedulers, and toy LoRA-compatible training components."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn

from t2audio.models.text_encoder import encode_texts_to_tensor


DEFAULT_TOY_TEXT_DIM = 256
DEFAULT_TOY_HIDDEN_DIM = 128
DEFAULT_TOY_NUM_TIMESTEPS = 1000


@dataclass
class DiffusionOutput:
    """Container for generated latent spectrograms."""

    latents: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class DiffusionSpecModel(Protocol):
    """Protocol for spectrogram diffusion backends."""

    def sample(self, *args: Any, **kwargs: Any) -> DiffusionOutput | Any:
        """Sample from the diffusion model."""

    def denoise(self, latents: Any, *args: Any, **kwargs: Any) -> Any:
        """Run one denoising path on existing latents."""


class DummySpectrogramDiffusion:
    """Deterministic spectrogram generator used by the stub backend."""

    def __init__(self, n_mels: int = 64, hop_length: int = 256, device: str = "cpu") -> None:
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.device = device

    def sample(
        self,
        text_embeddings: list[float] | torch.Tensor,
        duration_s: float,
        sample_rate: int,
        steps: int,
        guidance_scale: float,
        seed: int,
    ) -> DiffusionOutput:
        """Generate latent spectrograms from text features."""

        if isinstance(text_embeddings, torch.Tensor):
            text_values = text_embeddings.flatten().tolist()
        else:
            text_values = list(text_embeddings)

        frames = max(8, int(duration_s * sample_rate / self.hop_length))
        rng = random.Random(seed)
        text_mean = sum(text_values) / max(1, len(text_values))
        latents: list[list[float]] = []

        for mel_idx in range(self.n_mels):
            mel_row: list[float] = []
            mel_factor = 0.25 + (mel_idx / max(1, self.n_mels - 1))
            for frame_idx in range(frames):
                time_pos = frame_idx / max(1, frames - 1)
                noise = rng.uniform(-1.0, 1.0)
                harmonic = math.sin(2.0 * math.pi * mel_factor * time_pos * max(1, steps))
                value = 0.65 * noise + 0.25 * harmonic + 0.10 * guidance_scale * text_mean
                mel_row.append(math.tanh(value))
            latents.append(mel_row)

        return DiffusionOutput(
            latents=latents,
            metadata={"diffusion_type": "stub", "n_mels": self.n_mels, "frames": frames},
        )

    def denoise(self, latents: Any, *args: Any, **kwargs: Any) -> Any:
        """Return the input latents unchanged for the stub backend."""

        return latents


class DiffusersDiffusionAdapter:
    """Adapter around a diffusers text-to-audio pipeline."""

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline
        self.unet = getattr(pipeline, "unet", None)
        self.scheduler = getattr(pipeline, "scheduler", None)

    def sample(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate sampling to the underlying diffusers pipeline."""

        return self.pipeline(*args, **kwargs)

    def denoise(self, latents: Any, *args: Any, **kwargs: Any) -> Any:
        """Placeholder denoise hook for later training milestones."""

        raise NotImplementedError(
            "DiffusersDiffusionAdapter.denoise is reserved for training-time integration."
        )


class ToyCrossAttentionBlock(nn.Module):
    """A tiny attention-like block exposing LoRA-friendly target module names."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.to_q = nn.Linear(hidden_dim, hidden_dim)
        self.to_k = nn.Linear(hidden_dim, hidden_dim)
        self.to_v = nn.Linear(hidden_dim, hidden_dim)
        self.to_out = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.norm = nn.GroupNorm(8, hidden_dim)

    def forward(self, features: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = features.shape
        pooled = features.mean(dim=(-1, -2))
        q = self.to_q(condition)
        k = self.to_k(pooled)
        v = self.to_v(pooled)
        scale = float(channels) ** -0.5
        attention = torch.sigmoid((q * k) * scale)
        mixed = self.to_out(attention * v).view(batch_size, channels, 1, 1)
        return self.norm(features + mixed)


class ToyMelDenoiser(nn.Module):
    """A lightweight mel denoiser used for LoRA training and inference fallback."""

    def __init__(
        self,
        n_mels: int = 64,
        text_embedding_dim: int = DEFAULT_TOY_TEXT_DIM,
        hidden_dim: int = DEFAULT_TOY_HIDDEN_DIM,
        max_timesteps: int = DEFAULT_TOY_NUM_TIMESTEPS,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.text_embedding_dim = text_embedding_dim
        self.hidden_dim = hidden_dim
        self.max_timesteps = max_timesteps

        self.input_proj = nn.Conv2d(1, hidden_dim, kernel_size=3, padding=1)
        self.mid_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.output_proj = nn.Conv2d(hidden_dim, 1, kernel_size=3, padding=1)
        self.time_embed = nn.Embedding(max_timesteps, hidden_dim)
        self.text_proj = nn.Linear(text_embedding_dim, hidden_dim)
        self.attn = ToyCrossAttentionBlock(hidden_dim)
        self.activation = nn.SiLU()

    def forward(self, noisy_mel: torch.Tensor, timesteps: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        """Predict diffusion noise from noisy mels and text embeddings."""

        hidden = self.activation(self.input_proj(noisy_mel))
        timestep_features = self.time_embed(timesteps.clamp(min=0, max=self.max_timesteps - 1))
        text_features = self.text_proj(text_embeddings)
        condition = timestep_features + text_features
        hidden = self.attn(hidden, condition)
        hidden = self.activation(self.mid_conv(hidden))
        return self.output_proj(hidden)


class NoiseScheduler:
    """Scheduler wrapper that uses diffusers DDPMScheduler when available."""

    def __init__(
        self,
        num_train_timesteps: int = DEFAULT_TOY_NUM_TIMESTEPS,
        beta_schedule: str = "squaredcos_cap_v2",
        prediction_type: str = "epsilon",
    ) -> None:
        self.num_train_timesteps = num_train_timesteps
        self.beta_schedule = beta_schedule
        self.prediction_type = prediction_type

        try:
            from diffusers import DDPMScheduler

            self.scheduler = DDPMScheduler(
                num_train_timesteps=num_train_timesteps,
                beta_schedule=beta_schedule,
                prediction_type=prediction_type,
            )
            self.backend = "diffusers"
        except Exception:
            self.scheduler = _FallbackNoiseScheduler(num_train_timesteps=num_train_timesteps)
            self.backend = "fallback"

    @property
    def timesteps(self) -> torch.Tensor:
        """Return current scheduler timesteps."""

        return self.scheduler.timesteps

    def set_timesteps(self, num_inference_steps: int, device: torch.device | str) -> None:
        """Prepare timesteps for inference."""

        self.scheduler.set_timesteps(num_inference_steps)
        if hasattr(self.scheduler, "timesteps") and isinstance(self.scheduler.timesteps, torch.Tensor):
            self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    def add_noise(self, samples: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Add noise to clean samples at selected timesteps."""

        return self.scheduler.add_noise(samples, noise, timesteps)

    def step(self, model_output: torch.Tensor, timestep: torch.Tensor | int, sample: torch.Tensor) -> Any:
        """Step the scheduler during inference."""

        return self.scheduler.step(model_output, timestep, sample)


class _FallbackNoiseScheduler:
    """A minimal diffusion scheduler used if diffusers is unavailable."""

    def __init__(self, num_train_timesteps: int = DEFAULT_TOY_NUM_TIMESTEPS) -> None:
        self.num_train_timesteps = num_train_timesteps
        self.timesteps = torch.arange(num_train_timesteps - 1, -1, -1, dtype=torch.long)
        betas = torch.linspace(1e-4, 0.02, num_train_timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        self.alpha_cumprod = torch.cumprod(alphas, dim=0)

    def set_timesteps(self, num_inference_steps: int) -> None:
        self.timesteps = torch.linspace(
            self.num_train_timesteps - 1,
            0,
            steps=num_inference_steps,
            dtype=torch.long,
        )

    def add_noise(self, samples: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha_cumprod[timesteps].view(-1, 1, 1, 1).to(samples.device)
        return alpha.sqrt() * samples + (1.0 - alpha).sqrt() * noise

    def step(self, model_output: torch.Tensor, timestep: torch.Tensor | int, sample: torch.Tensor) -> DiffusionOutput:
        if isinstance(timestep, torch.Tensor):
            timestep_value = int(timestep.item())
        else:
            timestep_value = int(timestep)
        alpha = self.alpha_cumprod[timestep_value].to(sample.device)
        pred_prev = (sample - (1.0 - alpha).sqrt() * model_output) / alpha.sqrt().clamp(min=1e-6)
        return DiffusionOutput(latents=pred_prev)


def prepare_toy_training_batch(
    batch: dict[str, Any],
    device: torch.device | str,
    text_embedding_dim: int = DEFAULT_TOY_TEXT_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare mel tensors and hashed text embeddings for toy training."""

    if "mel" not in batch:
        raise KeyError("Toy LoRA training requires batch['mel']; set data.return_mel=true.")
    mel = batch["mel"].to(device=device, dtype=torch.float32)
    if mel.ndim == 3:
        mel = mel.unsqueeze(1)
    text_embeddings = encode_texts_to_tensor(list(batch["caption"]), text_embedding_dim, device)
    return mel, text_embeddings


def create_toy_denoiser_config(
    n_mels: int,
    text_embedding_dim: int = DEFAULT_TOY_TEXT_DIM,
    hidden_dim: int = DEFAULT_TOY_HIDDEN_DIM,
    max_timesteps: int = DEFAULT_TOY_NUM_TIMESTEPS,
) -> dict[str, Any]:
    """Return a serializable config for toy denoiser reconstruction."""

    return {
        "n_mels": int(n_mels),
        "text_embedding_dim": int(text_embedding_dim),
        "hidden_dim": int(hidden_dim),
        "max_timesteps": int(max_timesteps),
    }


def instantiate_toy_denoiser(config: dict[str, Any]) -> ToyMelDenoiser:
    """Instantiate a toy denoiser from a saved config."""

    return ToyMelDenoiser(
        n_mels=int(config.get("n_mels", 64)),
        text_embedding_dim=int(config.get("text_embedding_dim", DEFAULT_TOY_TEXT_DIM)),
        hidden_dim=int(config.get("hidden_dim", DEFAULT_TOY_HIDDEN_DIM)),
        max_timesteps=int(config.get("max_timesteps", DEFAULT_TOY_NUM_TIMESTEPS)),
    )


def save_toy_lora_metadata(path: str | Path, payload: dict[str, Any]) -> Path:
    """Save toy LoRA metadata required for inference reconstruction."""

    output_path = Path(path)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True, sort_keys=True), encoding="utf-8")
    return output_path


def load_toy_lora_metadata(path: str | Path) -> dict[str, Any]:
    """Load toy LoRA metadata from disk."""

    return json.loads(Path(path).read_text(encoding="utf-8"))
