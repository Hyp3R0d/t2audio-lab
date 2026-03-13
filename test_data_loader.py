"""Test script to verify data loader implementation."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import torch
from t2audio.data import CustomCaptionedAudioDataset
from t2audio.utils.audio_io import read_captions_csv

def test_csv_parsing():
    """Test CSV parsing."""
    print("Testing CSV parsing...")
    csv_path = "data/custom/captions.csv"
    samples = read_captions_csv(csv_path)
    print(f"  Found {len(samples)} samples")
    for i, sample in enumerate(samples[:2]):
        print(f"  Sample {i}: path={sample['path']}, caption={sample['caption'][:50]}...")
    print("  CSV parsing test passed!\n")

def test_dataset():
    """Test dataset loading."""
    print("Testing dataset loading...")
    dataset = CustomCaptionedAudioDataset(
        root_dir="data/custom",
        target_sr=16000,
        duration_s=5.0,
        pad_mode="repeat",
        return_mel=False,
        cache_mel=False,
    )
    
    print(f"  Dataset size: {len(dataset)}")
    
    # Get first sample
    sample = dataset[0]
    print(f"  Sample keys: {list(sample.keys())}")
    print(f"  Audio shape: {sample['audio'].shape}")
    print(f"  Sample rate: {sample['sr']}")
    print(f"  Duration: {sample['duration_s']:.2f}s")
    print(f"  Caption: {sample['caption'][:50]}...")
    print(f"  ID: {sample['id']}")
    
    # Check audio properties
    audio = sample['audio']
    assert audio.shape[0] == 1, "Audio should be mono [1, T]"
    assert audio.shape[1] == 16000 * 5, f"Audio should be 5s at 16kHz, got {audio.shape[1]} samples"
    
    print("  Dataset test passed!\n")

def test_mel_spectrogram():
    """Test mel spectrogram computation."""
    print("Testing mel spectrogram...")
    dataset = CustomCaptionedAudioDataset(
        root_dir="data/custom",
        target_sr=16000,
        duration_s=5.0,
        pad_mode="repeat",
        return_mel=True,
        cache_mel=False,
    )
    
    sample = dataset[0]
    assert 'mel' in sample, "Mel spectrogram should be in sample"
    mel = sample['mel']
    print(f"  Mel shape: {mel.shape}")
    print(f"  Expected: [n_mels=64, frames]")
    assert mel.shape[0] == 64, f"Mel should have 64 bands, got {mel.shape[0]}"
    
    print("  Mel spectrogram test passed!\n")

def test_batch_loading():
    """Test DataLoader batching."""
    print("Testing DataLoader batching...")
    from torch.utils.data import DataLoader
    
    dataset = CustomCaptionedAudioDataset(
        root_dir="data/custom",
        target_sr=16000,
        duration_s=5.0,
        pad_mode="repeat",
        return_mel=False,
        cache_mel=False,
    )
    
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    for batch_idx, batch in enumerate(dataloader):
        print(f"  Batch {batch_idx}:")
        print(f"    Audio shape: {batch['audio'].shape}")
        print(f"    Captions: {[c[:30] + '...' for c in batch['caption']]}")
        print(f"    Durations: {batch['duration_s'].tolist()}")
        
        # Check batch dimensions
        assert batch['audio'].shape[0] == 2, f"Batch size should be 2, got {batch['audio'].shape[0]}"
        assert batch['audio'].shape[1] == 1, "Audio should be mono"
        
        if batch_idx >= 1:  # Just check first 2 batches
            break
    
    print("  DataLoader test passed!\n")

def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing Milestone 3 Data Loader Implementation")
    print("=" * 60)
    
    try:
        test_csv_parsing()
        test_dataset()
        test_mel_spectrogram()
        test_batch_loading()
        
        print("=" * 60)
        print("ALL TESTS PASSED! ✓")
        print("=" * 60)
        print("\nYou can now run the full dry-run:")
        print("  python scripts/train_lora.py --dry_run --dataset custom --root_dir data/custom")
        
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()