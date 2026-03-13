"""Generate test audio files for data dry-run."""

import numpy as np
import soundfile as sf
from pathlib import Path


def generate_sine_wave(freq: float, duration: float, sr: int = 16000) -> np.ndarray:
    """Generate a sine wave audio signal."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return 0.3 * np.sin(2 * np.pi * freq * t)  # 0.3 amplitude to avoid clipping


def main():
    """Generate test audio files."""
    audio_dir = Path("data/custom/audio")
    audio_dir.mkdir(parents=True, exist_ok=True)
    
    # Different frequencies for different "sounds"
    frequencies = [440, 220, 880, 660, 550]  # Hz
    
    for i, freq in enumerate(frequencies, 1):
        # Generate different durations between 3-7 seconds
        duration = 3.0 + (i * 0.8)
        audio = generate_sine_wave(freq, duration, sr=16000)
        
        # Save as WAV
        filename = audio_dir / f"sample{i}.wav"
        sf.write(filename, audio, 16000)
        print(f"Generated {filename} ({duration:.1f}s, {freq}Hz)")
    
    print(f"\nTest audio files generated in {audio_dir}")
    print("You can now run: python scripts/train_lora.py --dry_run --dataset custom --root_dir data/custom")


if __name__ == "__main__":
    main()