# Sample Data Template

This folder is a minimal template for Milestone 3 dry-run checks.

Expected layout:

```text
data/sample/
  audio/
    example_0.wav
    example_1.wav
  captions.csv
```

`captions.csv` may use any of these audio columns:

- `path`
- `audio_path`
- `file`
- `filename`
- `wav`
- `audio`

and any of these caption columns:

- `caption`
- `text`
- `prompt`
- `description`

Example dry-run:

```bash
python scripts/train_lora.py --config configs/train_lora.yaml --dry_run --dataset custom --root_dir data/sample
```

You can copy a few local wav files into `data/sample/audio/` and update `captions.csv` accordingly.
