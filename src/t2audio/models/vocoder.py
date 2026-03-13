"""Vocoder interfaces and adapters."""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Vocoder(Protocol):
    """Protocol for spectrogram-to-waveform decoders."""

    def decode(self, *args: Any, **kwargs: Any) -> Any:
        """Decode a latent representation into waveforms."""


class DummyVocoder:
    """Procedural fallback vocoder for the stub backend."""

    def __init__(self, sample_rate: int = 16000, device: str = "cpu") -> None:
        self.sample_rate = sample_rate
        self.device = device

    def decode(
        self,
        latents: list[list[float]],
        duration_s: float,
        sample_rate: int | None = None,
    ) -> list[float]:
        """Decode latent spectrograms into mono audio."""

        target_sr = sample_rate or self.sample_rate
        num_samples = max(1, int(target_sr * duration_s))
        envelope_frames = [sum(frame_values) / max(1, len(frame_values)) for frame_values in zip(*latents)]
        waveform = [0.0] * num_samples

        band_count = min(8, len(latents))
        for band_idx in range(band_count):
            band = latents[band_idx]
            amplitude = max(0.05, min(1.0, abs(sum(band) / max(1, len(band)))))
            mean = sum(band) / max(1, len(band))
            variance = sum((value - mean) ** 2 for value in band) / max(1, len(band))
            frequency = 110.0 + band_idx * 95.0 + math.sqrt(variance) * 30.0
            phase = band[0] * math.pi

            for sample_idx in range(num_samples):
                t = sample_idx / target_sr if target_sr > 0 else 0.0
                waveform[sample_idx] += amplitude * math.sin(2.0 * math.pi * frequency * t + phase)

        waveform = [value / max(1, band_count) for value in waveform]
        envelope = self._interpolate(envelope_frames, num_samples)
        return [sample * (0.5 * (env + 1.0)) for sample, env in zip(waveform, envelope)]

    def _interpolate(self, values: list[float], target_size: int) -> list[float]:
        """Linearly interpolate a short sequence to the target size."""

        if not values:
            return [0.0] * target_size
        if len(values) == 1:
            return [values[0]] * target_size

        output: list[float] = []
        max_index = len(values) - 1
        for target_idx in range(target_size):
            position = (target_idx / max(1, target_size - 1)) * max_index
            left = int(math.floor(position))
            right = min(max_index, left + 1)
            alpha = position - left
            interpolated = (1.0 - alpha) * values[left] + alpha * values[right]
            output.append(interpolated)
        return output


class DiffusersVocoderAdapter:
    """Adapter for vocoder modules owned by a diffusers pipeline."""

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline
        self.vocoder = getattr(pipeline, "vocoder", None)
        self.vae = getattr(pipeline, "vae", None)

    def decode(self, latents: Any, *args: Any, **kwargs: Any) -> Any:
        """Placeholder decode hook for later training milestones."""

        raise NotImplementedError(
            "DiffusersVocoderAdapter.decode is reserved for lower-level latent decoding."
        )
