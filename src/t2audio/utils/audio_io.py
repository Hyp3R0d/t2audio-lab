"""Audio IO, dataset CSV parsing, and preprocessing helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import wave
from array import array
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import torch

try:  # pragma: no cover - optional dependency for dataset features
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None

try:  # pragma: no cover - optional dependency for dataset features
    import torchaudio
except ImportError:  # pragma: no cover
    torchaudio = None


AUDIO_PATH_COLUMNS = ["path", "audio_path", "file", "filename", "wav", "audio"]
CAPTION_COLUMNS = ["caption", "text", "prompt", "description"]
ID_COLUMNS = ["id", "uid", "item_id", "audio_id", "sample_id"]


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def create_run_dir(root_dir: str | Path, run_name: str) -> Path:
    """Create an output directory using the required naming convention."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sanitized = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in run_name.strip())
    sanitized = sanitized or "run"
    return ensure_dir(Path(root_dir) / f"{timestamp}_{sanitized}")


def save_wav(path: str | Path, waveform: Any, sample_rate: int) -> Path:
    """Save a mono float waveform as 16-bit PCM WAV."""

    samples = _flatten_waveform(waveform)
    pcm_values = [int(max(-1.0, min(1.0, sample)) * 32767.0) for sample in samples]
    pcm = array("h", pcm_values)

    output_path = Path(path)
    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return output_path


def save_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Save JSON metadata with stable formatting."""

    output_path = Path(path)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True, sort_keys=True)
    return output_path


def read_captions_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    """Read a captions CSV file with automatic column detection."""

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header row: {path}")

        field_map = {field.strip().lower(): field for field in reader.fieldnames if field is not None}
        audio_field = _find_matching_field(field_map, AUDIO_PATH_COLUMNS)
        caption_field = _find_matching_field(field_map, CAPTION_COLUMNS)
        id_field = _find_matching_field(field_map, ID_COLUMNS, required=False)

        if audio_field is None:
            raise ValueError(
                f"Could not identify audio path column in {path}. "
                f"Expected one of {AUDIO_PATH_COLUMNS}, found {reader.fieldnames}."
            )
        if caption_field is None:
            raise ValueError(
                f"Could not identify caption column in {path}. "
                f"Expected one of {CAPTION_COLUMNS}, found {reader.fieldnames}."
            )

        records: list[dict[str, Any]] = []
        for row_index, row in enumerate(reader):
            audio_path = str(row.get(audio_field, "")).strip()
            caption = str(row.get(caption_field, "")).strip()
            if not audio_path or not caption:
                continue
            sample_id = str(row.get(id_field, "")).strip() if id_field is not None else ""
            records.append(
                {
                    "id": sample_id or None,
                    "path": audio_path,
                    "caption": caption,
                    "row_index": row_index,
                    "raw": row,
                }
            )
    return records


def resolve_audio_path(root_dir: str | Path, relative_or_absolute_path: str | Path) -> Path:
    """Resolve an audio path against dataset-standard locations."""

    root = Path(root_dir)
    candidate = Path(relative_or_absolute_path)
    if candidate.is_absolute():
        return candidate

    search_paths = [
        root / "audio" / candidate,
        root / candidate,
    ]
    for path in search_paths:
        if path.exists():
            return path
    return search_paths[0]


def load_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    """Load an audio file and return a mono float tensor `[1, T]` and sample rate."""

    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    errors: list[str] = []

    if sf is not None:
        try:
            waveform, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
            tensor = torch.as_tensor(waveform, dtype=torch.float32)
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            elif tensor.ndim == 2:
                tensor = tensor.transpose(0, 1)
            else:
                raise RuntimeError(f"Unsupported audio tensor rank from soundfile: {tensor.ndim}")
            if tensor.shape[0] > 1:
                tensor = tensor.mean(dim=0, keepdim=True)
            return tensor.contiguous(), int(sample_rate)
        except Exception as exc:  # pragma: no cover - depends on local audio codecs
            errors.append(f"soundfile: {exc}")

    if torchaudio is not None:
        try:
            waveform, sample_rate = torchaudio.load(str(audio_path))
            waveform = waveform.to(dtype=torch.float32)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            return waveform.contiguous(), int(sample_rate)
        except Exception as exc:  # pragma: no cover - depends on local backend
            errors.append(f"torchaudio: {exc}")

    dependency_hint = (
        "Install `soundfile` or `torchaudio` to enable dataset audio loading."
        if sf is None and torchaudio is None
        else "Verify the audio file format and backend availability."
    )
    raise RuntimeError(f"Failed to load audio from {audio_path}. {'; '.join(errors)} {dependency_hint}")


def resample_mono(waveform: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    """Convert waveform to mono and resample if needed."""

    waveform = waveform.to(dtype=torch.float32)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2:
        raise ValueError(f"Expected waveform rank 2, got shape {tuple(waveform.shape)}")
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr == target_sr:
        return waveform.contiguous()
    if torchaudio is None:
        raise ImportError("torchaudio is required for resampling. Install `torchaudio` to continue.")
    resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
    return resampler(waveform).contiguous()


def trim_or_pad(
    waveform: torch.Tensor,
    target_sr: int,
    duration_s: float,
    pad_mode: str = "repeat",
) -> torch.Tensor:
    """Trim or pad waveform to a fixed duration."""

    if duration_s <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")

    target_samples = max(1, int(round(duration_s * target_sr)))
    current_samples = int(waveform.shape[-1])
    if current_samples == target_samples:
        return waveform
    if current_samples > target_samples:
        start = max(0, (current_samples - target_samples) // 2)
        return waveform[..., start : start + target_samples]

    padding_needed = target_samples - current_samples
    if current_samples == 0:
        return torch.zeros((1, target_samples), dtype=waveform.dtype)

    if pad_mode == "zeros":
        return torch.nn.functional.pad(waveform, (0, padding_needed), mode="constant", value=0.0)
    if pad_mode == "repeat":
        repeats = (target_samples + current_samples - 1) // current_samples
        return waveform.repeat(1, repeats)[..., :target_samples]
    raise ValueError(f"Unsupported pad_mode '{pad_mode}'. Use 'repeat' or 'zeros'.")


def compute_mel_spectrogram(
    waveform: torch.Tensor,
    sr: int,
    n_mels: int = 64,
    hop_length: int = 160,
    win_length: int = 400,
    fmin: float = 20.0,
    fmax: float = 8000.0,
    power: float = 2.0,
) -> torch.Tensor:
    """Compute a mel spectrogram shaped `[n_mels, frames]`."""

    if torchaudio is None:
        raise ImportError("torchaudio is required for mel spectrogram computation.")

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=win_length,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=fmin,
        f_max=fmax,
        power=power,
    )
    return mel_transform(waveform).squeeze(0).to(dtype=torch.float32)


def build_mel_cache_path(
    cache_dir: str | Path,
    sample_id: str,
    target_sr: int,
    n_mels: int,
    hop_length: int,
    win_length: int,
    fmin: float,
    fmax: float,
    duration_s: float,
) -> Path:
    """Build a mel cache path whose key includes preprocessing parameters."""

    cache_key = hashlib.sha256(
        f"{target_sr}|{n_mels}|{hop_length}|{win_length}|{fmin}|{fmax}|{duration_s}".encode("utf-8")
    ).hexdigest()[:12]
    return Path(cache_dir) / f"{sample_id}_{cache_key}.pt"


def summarize_waveform(waveform: torch.Tensor, sample_rate: int) -> dict[str, float]:
    """Compute waveform summary statistics for inspection."""

    if waveform.ndim == 2:
        waveform = waveform.squeeze(0)
    waveform = waveform.to(dtype=torch.float32)
    if waveform.numel() == 0:
        return {
            "num_samples": 0.0,
            "duration_s": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "peak": 0.0,
        }

    return {
        "num_samples": float(waveform.numel()),
        "duration_s": float(waveform.numel() / max(sample_rate, 1)),
        "mean": float(waveform.mean().item()),
        "std": float(waveform.std(unbiased=False).item()),
        "peak": float(waveform.abs().max().item()),
    }


def _flatten_waveform(waveform: Any) -> list[float]:
    """Convert common waveform containers into a flat list of floats."""

    if hasattr(waveform, "detach"):
        waveform = waveform.detach().cpu()
    if hasattr(waveform, "tolist"):
        waveform = waveform.tolist()

    while isinstance(waveform, list) and waveform and isinstance(waveform[0], list):
        waveform = waveform[0]

    if isinstance(waveform, list):
        return [float(sample) for sample in waveform]
    if isinstance(waveform, Iterable):
        return [float(sample) for sample in waveform]
    raise TypeError(f"Unsupported waveform type: {type(waveform)!r}")


def _find_matching_field(
    field_map: dict[str, str],
    candidates: list[str],
    required: bool = True,
) -> str | None:
    """Find a matching original field name from a normalized field map."""

    for candidate in candidates:
        match = field_map.get(candidate.lower())
        if match is not None:
            return match
    if required:
        return None
    return None
