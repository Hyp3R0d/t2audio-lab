"""Evaluation metrics for text-to-audio generation."""

from __future__ import annotations

import hashlib
from typing import Any

import torch
import torch.nn.functional as F


_CLAP_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}
_LAST_CLAP_STATUS: dict[str, Any] = {
    "available": False,
    "reason": "CLAP not attempted yet.",
    "model_id": "",
    "device": "",
}


def compute_audio_stats(
    waveform: Any,
    sr: int,
    silence_threshold: float,
    clip_threshold: float,
) -> dict[str, float]:
    """Compute basic quality statistics for a waveform."""

    tensor = _to_waveform_tensor(waveform)
    if tensor.numel() == 0:
        return {
            "num_samples": 0.0,
            "duration_s": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "peak": 0.0,
            "rms": 0.0,
            "silence_ratio": 1.0,
            "clipping_ratio": 0.0,
            "effective_duration_s": 0.0,
        }

    num_samples = float(tensor.numel())
    abs_tensor = tensor.abs()
    silence_mask = abs_tensor <= float(silence_threshold)
    clipping_mask = abs_tensor >= float(clip_threshold)
    non_silent_ratio = float((~silence_mask).float().mean().item())

    return {
        "num_samples": num_samples,
        "duration_s": float(num_samples / max(int(sr), 1)),
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "peak": float(abs_tensor.max().item()),
        "rms": float(torch.sqrt(torch.mean(tensor * tensor)).item()),
        "silence_ratio": float(silence_mask.float().mean().item()),
        "clipping_ratio": float(clipping_mask.float().mean().item()),
        "effective_duration_s": float(non_silent_ratio * (num_samples / max(int(sr), 1))),
    }


def compute_signature_int16(waveform: Any) -> str:
    """Compute a stable SHA256 signature from int16-quantized waveform samples."""

    tensor = _to_waveform_tensor(waveform).clamp(min=-1.0, max=1.0)
    quantized = torch.round(tensor * 32767.0).to(dtype=torch.int16).cpu().numpy()
    return hashlib.sha256(quantized.tobytes()).hexdigest()


def compute_clap_similarity(
    texts: list[str],
    waveforms: list[Any],
    sr: int,
    clap_model_id: str,
    device: str,
) -> list[float] | None:
    """Compute CLAP text-audio cosine similarities, or return None on fallback."""

    global _LAST_CLAP_STATUS

    if not texts or not waveforms:
        _LAST_CLAP_STATUS = {
            "available": False,
            "reason": "No texts or waveforms were provided.",
            "model_id": clap_model_id,
            "device": device,
        }
        return None

    try:
        processor, model = _get_clap_components(clap_model_id=clap_model_id, device=device)
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        _LAST_CLAP_STATUS = {
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "model_id": clap_model_id,
            "device": device,
        }
        return None

    try:  # pragma: no cover - depends on runtime environment
        audio_arrays = [_to_waveform_tensor(waveform).cpu().numpy() for waveform in waveforms]
        audio_inputs = processor(audios=audio_arrays, sampling_rate=sr, return_tensors="pt", padding=True)
        text_inputs = processor(text=texts, return_tensors="pt", padding=True)
        audio_inputs = {key: value.to(model.device) for key, value in audio_inputs.items()}
        text_inputs = {key: value.to(model.device) for key, value in text_inputs.items()}

        with torch.no_grad():
            audio_features = model.get_audio_features(**audio_inputs)
            text_features = model.get_text_features(**text_inputs)
        audio_features = F.normalize(audio_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        scores = torch.sum(audio_features * text_features, dim=-1).detach().cpu().tolist()
        _LAST_CLAP_STATUS = {
            "available": True,
            "reason": "",
            "model_id": clap_model_id,
            "device": str(model.device),
        }
        return [float(score) for score in scores]
    except Exception as exc:  # pragma: no cover - depends on runtime environment
        _LAST_CLAP_STATUS = {
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "model_id": clap_model_id,
            "device": device,
        }
        return None


def get_last_clap_status() -> dict[str, Any]:
    """Return metadata about the most recent CLAP scoring attempt."""

    return dict(_LAST_CLAP_STATUS)


def _get_clap_components(clap_model_id: str, device: str) -> tuple[Any, Any]:
    """Load and cache CLAP processor/model instances."""

    cache_key = (clap_model_id, device)
    if cache_key in _CLAP_CACHE:
        return _CLAP_CACHE[cache_key]

    from transformers import AutoProcessor, ClapModel

    runtime_device = _resolve_device(device)
    processor = AutoProcessor.from_pretrained(clap_model_id)
    model = ClapModel.from_pretrained(clap_model_id).to(runtime_device)
    model.eval()
    _CLAP_CACHE[cache_key] = (processor, model)
    return processor, model


def _resolve_device(requested: str) -> str:
    """Resolve runtime device for metrics models."""

    requested_lower = str(requested).lower()
    if requested_lower != "auto":
        return requested_lower
    if torch.cuda.is_available():
        return "cuda"
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def _to_waveform_tensor(waveform: Any) -> torch.Tensor:
    """Convert common waveform containers into a flat float tensor."""

    if isinstance(waveform, torch.Tensor):
        tensor = waveform.detach().cpu().to(dtype=torch.float32)
    else:
        tensor = torch.as_tensor(waveform, dtype=torch.float32)

    while tensor.ndim > 1:
        tensor = tensor[0]
    return tensor.contiguous().view(-1)
