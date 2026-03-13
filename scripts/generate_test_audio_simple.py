"""Generate test audio files for data dry-run using standard library only."""

import wave
import struct
import math
from pathlib import Path


def generate_sine_wave(freq: float, duration: float, sr: int = 16000) -> bytes:
    """Generate a sine wave audio signal as PCM bytes."""
    num_samples = int(sr * duration)
    pcm_data = bytearray()
    
    for i in range(num_samples):
        # Generate sine wave
        sample = 0.3 * math.sin(2 * math.pi * freq * i / sr)
        # Convert to 16-bit PCM
        pcm_sample = int(sample * 32767)
        # Pack as little-endian signed short
        pcm_data.extend(struct.pack('<h', pcm_sample))
    
    return bytes(pcm_data)


def main():
    """Generate test audio files."""
    audio_dir = Path("data/custom/audio")
    audio_dir.mkdir(parents=True, exist_ok=True)
    
    # Different frequencies for different "sounds"
    frequencies = [440, 220, 880, 660, 550]  # Hz
    
    for i, freq in enumerate(frequencies, 1):
        # Generate different durations between 3-7 seconds
        duration = 3.0 + (i * 0.8)
        pcm_data = generate_sine_wave(freq, duration, sr=16000)
        
        # Save as WAV
        filename = audio_dir / f"sample{i}.wav"
        with wave.open(str(filename), 'wb') as wav_file:
            wav_file.setnchannels(1)  # mono
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(16000)
            wav_file.writeframes(pcm_data)
        
        print(f"Generated {filename} ({duration:.1f}s, {freq}Hz)")
    
    print(f"\nTest audio files generated in {audio_dir}")
    print("You can now run: python scripts/train_lora.py --dry_run --dataset custom --root_dir data/custom")


if __name__ == "__main__":
    main()