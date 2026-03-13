"""Custom captioned audio dataset loader."""

from __future__ import annotations

from pathlib import Path

from t2audio.data.audiocaps import BaseCaptionedAudioDataset


class CustomCaptionedAudioDataset(BaseCaptionedAudioDataset):
    """Generic captioned-audio dataset for `data/custom` style layouts."""

    def __init__(
        self,
        root_dir: str | Path,
        csv_name: str = "captions.csv",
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
        root = Path(root_dir)
        super().__init__(
            root_dir=root,
            csv_path=root / csv_name,
            dataset_name="custom",
            split=None,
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
