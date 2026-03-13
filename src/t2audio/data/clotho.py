"""Clotho dataset loader."""

from __future__ import annotations

from pathlib import Path

from t2audio.data.audiocaps import BaseCaptionedAudioDataset


class ClothoDataset(BaseCaptionedAudioDataset):
    """Clotho dataset loader with split-aware CSV discovery."""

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
                f"Unsupported Clotho split '{split}'. Supported splits: {list(self.SUPPORTED_SPLITS)}."
            )
        root = Path(root_dir)
        super().__init__(
            root_dir=root,
            csv_path=root / f"{split}.csv",
            dataset_name="clotho",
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
