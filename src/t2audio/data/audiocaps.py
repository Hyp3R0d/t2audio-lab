"""Dataset loaders for AudioCaps and shared captioned-audio dataset logic."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from t2audio.utils.audio_io import (
    build_mel_cache_path,
    compute_mel_spectrogram,
    ensure_dir,
    load_audio,
    read_captions_csv,
    resample_mono,
    resolve_audio_path,
    trim_or_pad,
)


@dataclass
class CaptionedAudioRecord:
    """Single captioned-audio item resolved from a CSV row."""

    sample_id: str
    path: Path
    caption: str
    raw: dict[str, Any]


class BaseCaptionedAudioDataset(Dataset[dict[str, Any]]):
    """Shared captioned-audio dataset implementation used across datasets."""

    def __init__(
        self,
        root_dir: str | Path,
        csv_path: str | Path,
        dataset_name: str,
        split: str | None = None,
        target_sr: int = 16000,
        duration_s: float = 5.0,
        pad_mode: str = "repeat",
        return_audio: bool = True,
        return_mel: bool = False,
        n_mels: int = 64,
        hop_length: int = 160,
        win_length: int = 400,
        fmin: float = 20.0,
        fmax: float = 8000.0,
        cache_mel: bool = False,
        min_duration_s: float = 0.1,
        min_peak: float = 1e-4,
        max_peak: float = 5.0,
        audio_subdir: str = "audio",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.csv_path = Path(csv_path)
        self.dataset_name = dataset_name
        self.split = split
        self.target_sr = int(target_sr)
        self.duration_s = float(duration_s)
        self.pad_mode = pad_mode
        self.return_audio = return_audio
        self.return_mel = return_mel
        self.n_mels = int(n_mels)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length)
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.cache_mel = bool(cache_mel)
        self.min_duration_s = float(min_duration_s)
        self.min_peak = float(min_peak)
        self.max_peak = float(max_peak)
        self.audio_subdir = audio_subdir
        self._mel_cache: dict[str, torch.Tensor] = {}

        self._validate_config()
        self.records = self._build_records()
        if not self.records:
            raise ValueError(
                f"No valid samples found for dataset='{self.dataset_name}' in {self.csv_path}. "
                f"Check that the CSV paths point to existing files under {self.root_dir / self.audio_subdir}."
            )

        self.mel_cache_dir = self.root_dir / ".cache" / "mel"
        if self.cache_mel:
            ensure_dir(self.mel_cache_dir)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return a fixed-format sample dictionary for training or evaluation."""

        attempts = 0
        current_index = index
        last_error: Exception | None = None
        while attempts < len(self.records):
            record = self.records[current_index]
            try:
                waveform, sample_rate = load_audio(record.path)
                raw_duration = waveform.shape[-1] / max(sample_rate, 1)
                raw_peak = float(waveform.abs().max().item()) if waveform.numel() > 0 else 0.0
                self._validate_audio_quality(record, raw_duration, raw_peak)

                waveform = resample_mono(waveform, sample_rate, self.target_sr)
                waveform = trim_or_pad(waveform, self.target_sr, self.duration_s, self.pad_mode)

                sample = {
                    "audio": waveform if self.return_audio else torch.empty((1, 0), dtype=torch.float32),
                    "sr": self.target_sr,
                    "caption": record.caption,
                    "path": str(record.path),
                    "duration_s": float(waveform.shape[-1] / self.target_sr),
                    "id": record.sample_id,
                }
                if self.return_mel:
                    sample["mel"] = self._get_or_compute_mel(record.sample_id, waveform)
                return sample
            except Exception as exc:
                last_error = exc
                attempts += 1
                current_index = (current_index + 1) % len(self.records)

        raise RuntimeError(
            f"Failed to load a valid sample from dataset='{self.dataset_name}' after {attempts} attempts."
        ) from last_error

    def get_sample_info(self, index: int) -> dict[str, Any]:
        """Return record metadata without loading audio."""

        record = self.records[index]
        return {
            "id": record.sample_id,
            "path": str(record.path),
            "caption": record.caption,
            "split": self.split,
            "dataset": self.dataset_name,
        }

    def _validate_config(self) -> None:
        """Validate dataset configuration and filesystem preconditions."""

        if not self.root_dir.exists():
            raise FileNotFoundError(
                f"Dataset root directory not found: {self.root_dir}. "
                f"Expected a directory such as data/{self.dataset_name}/ or data/custom/."
            )
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Caption CSV not found: {self.csv_path}. "
                f"For dataset='{self.dataset_name}', expected CSV file at this path."
            )
        if not (2.0 <= self.duration_s <= 10.0):
            raise ValueError(f"duration_s must be within [2, 10], got {self.duration_s}")
        if self.pad_mode not in {"repeat", "zeros"}:
            raise ValueError(f"Unsupported pad_mode '{self.pad_mode}'. Use 'repeat' or 'zeros'.")

    def _build_records(self) -> list[CaptionedAudioRecord]:
        """Load CSV rows and resolve them into audio records."""

        records: list[CaptionedAudioRecord] = []
        rows = read_captions_csv(self.csv_path)
        for row in rows:
            resolved_path = resolve_audio_path(self.root_dir, row["path"])
            if not resolved_path.exists():
                continue
            sample_id = row.get("id") or self._make_sample_id(resolved_path, row["caption"])
            records.append(
                CaptionedAudioRecord(
                    sample_id=str(sample_id),
                    path=resolved_path,
                    caption=str(row["caption"]),
                    raw=dict(row.get("raw", {})),
                )
            )
        return records

    def _validate_audio_quality(self, record: CaptionedAudioRecord, duration_s: float, peak: float) -> None:
        """Apply simple quality checks before returning a training sample."""

        if duration_s < self.min_duration_s:
            raise ValueError(
                f"Sample '{record.sample_id}' is too short ({duration_s:.3f}s). Minimum is {self.min_duration_s:.3f}s."
            )
        if peak < self.min_peak:
            raise ValueError(
                f"Sample '{record.sample_id}' appears silent (peak={peak:.6f}). Minimum peak is {self.min_peak:.6f}."
            )
        if peak > self.max_peak:
            raise ValueError(
                f"Sample '{record.sample_id}' has abnormal peak={peak:.4f}. Maximum allowed peak is {self.max_peak:.4f}."
            )

    def _get_or_compute_mel(self, sample_id: str, waveform: torch.Tensor) -> torch.Tensor:
        """Load mel from cache or compute it from the waveform."""

        if sample_id in self._mel_cache:
            return self._mel_cache[sample_id]

        cache_path = build_mel_cache_path(
            cache_dir=self.mel_cache_dir,
            sample_id=sample_id,
            target_sr=self.target_sr,
            n_mels=self.n_mels,
            hop_length=self.hop_length,
            win_length=self.win_length,
            fmin=self.fmin,
            fmax=self.fmax,
            duration_s=self.duration_s,
        )
        if self.cache_mel and cache_path.exists():
            mel = torch.load(cache_path, map_location="cpu")
            self._mel_cache[sample_id] = mel
            return mel

        mel = compute_mel_spectrogram(
            waveform=waveform,
            sr=self.target_sr,
            n_mels=self.n_mels,
            hop_length=self.hop_length,
            win_length=self.win_length,
            fmin=self.fmin,
            fmax=self.fmax,
        )
        self._mel_cache[sample_id] = mel
        if self.cache_mel:
            ensure_dir(cache_path.parent)
            torch.save(mel, cache_path)
        return mel

    def _make_sample_id(self, path: Path, caption: str) -> str:
        """Create a stable identifier for a record."""

        digest = hashlib.sha1(f"{path}|{caption}".encode("utf-8")).hexdigest()[:12]
        return digest


class AudioCapsDataset(BaseCaptionedAudioDataset):
    """AudioCaps dataset loader with split-aware CSV discovery."""

    SUPPORTED_SPLITS = ("train", "val", "test")

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        target_sr: int = 16000,
        duration_s: float = 5.0,
        pad_mode: str = "repeat",
        return_audio: bool = True,
        return_mel: bool = False,
        n_mels: int = 64,
        hop_length: int = 160,
        win_length: int = 400,
        fmin: float = 20.0,
        fmax: float = 8000.0,
        cache_mel: bool = False,
    ) -> None:
        if split not in self.SUPPORTED_SPLITS:
            raise ValueError(
                f"Unsupported AudioCaps split '{split}'. Supported splits: {list(self.SUPPORTED_SPLITS)}."
            )
        root = Path(root_dir)
        super().__init__(
            root_dir=root,
            csv_path=root / f"{split}.csv",
            dataset_name="audiocaps",
            split=split,
            target_sr=target_sr,
            duration_s=duration_s,
            pad_mode=pad_mode,
            return_audio=return_audio,
            return_mel=return_mel,
            n_mels=n_mels,
            hop_length=hop_length,
            win_length=win_length,
            fmin=fmin,
            fmax=fmax,
            cache_mel=cache_mel,
        )
