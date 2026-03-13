# t2audio-lab

`t2audio-lab` is a PyTorch-first text-to-SFX project built in milestones:

1. Milestone 0: runnable scaffold with deterministic dummy audio generation.
2. Milestone 1: real AudioLDM or AudioLDM2 inference with stub fallback.
3. Milestone 2: Gradio web demo with cached pipelines and richer run records.
4. Milestone 3: dataset loaders, preprocessing, mel caching, and data dry-run.
5. Milestone 4: LoRA fine-tuning with `accelerate` and inference-side LoRA loading.
6. Milestone 5: evaluation and regression checks.

## Current Status

Milestone 5 is implemented with a pragmatic two-path design:

- inference uses `diffusers` `AudioLDM2Pipeline` or `AudioLDMPipeline` when available
- inference falls back to the deterministic stub backend when model load or generation fails
- LoRA-aware inference accepts `lora_path` and `lora_scale` in both CLI and Gradio
- training uses `accelerate + peft`
- training currently requests `diffusers` by config, but the MVP training backend falls back to `toy_mel_diffusion` when direct AudioLDM component training is not exposed cleanly enough
- LoRA adapters are saved under `outputs/<run_id>/lora/`
- resumable checkpoints are saved under `outputs/<run_id>/checkpoint/`
- merged config is written to `train_config_merged.yaml`
- dataset loaders support AudioCaps, Clotho, and custom captioned audio layouts
- batch eval writes `metrics.json`, `table.csv`, and representative samples
- regression tests compare int16 signatures and waveform stats against golden references

This keeps the project runnable end to end now, while preserving the interfaces needed to swap the toy training backend for direct latent-diffusion fine-tuning later.

## Install

Recommended Python versions:

- Python 3.10 or 3.11

Install dependencies:

```bash
pip install -r requirements.txt
```

Recommended dependency surface:

- `diffusers 0.36.x`
- `transformers 4.44 - 4.47`
- `torch / torchaudio 2.2+`
- `accelerate 0.30+`
- `peft 0.11+`
- `safetensors 0.4+`

References:

- https://huggingface.co/docs/diffusers/en/api/pipelines/audioldm2
- https://huggingface.co/docs/diffusers/en/api/pipelines/audioldm

## CLI Inference

Default inference:

```bash
python scripts/infer.py --config configs/infer.yaml
```

Prompt override:

```bash
python scripts/infer.py --config configs/infer.yaml --prompt "footsteps on gravel, high quality" --seed 42 --duration_s 5 --steps 25 --guidance 2.5
```

LoRA-aware inference:

```bash
python scripts/infer.py --config configs/infer.yaml --prompt "footsteps on gravel" --seed 42 --lora_path outputs/20260302_120000_m4_lora_train/lora --lora_scale 1.0
```

Expected outputs:

- `outputs/YYYYMMDD_HHMMSS_m4_infer/audio_0.wav`
- `outputs/YYYYMMDD_HHMMSS_m4_infer/metadata.json`
- `outputs/YYYYMMDD_HHMMSS_m4_infer/log.txt`

Metadata records:

- `generation.lora_path`
- `generation.lora_scale`
- `generation.lora_loaded`
- `generation.lora_backend`
- `generation.lora_error`

## Web Demo

Launch the demo:

```bash
python webapp/gradio_app.py
```

Default local URL:

- `http://127.0.0.1:7860`

The UI now supports:

- prompt
- negative prompt
- duration
- seed
- steps
- guidance
- number of waveforms
- backend
- pipeline type
- model id
- device
- dtype
- `lora_path`
- `lora_scale`

The status panel shows:

- backend used
- fallback state
- cache hit
- LoRA loaded state
- LoRA path
- LoRA error if loading failed

## Data

Milestone 3 dataset support remains the training data entrypoint.

### AudioCaps

```text
data/audiocaps/
  audio/
  train.csv
  val.csv
  test.csv
```

### Clotho

```text
data/clotho/
  audio/
  train.csv
  val.csv
  test.csv
```

### Custom Dataset

```text
data/custom/
  audio/
  captions.csv
```

### CSV Field Detection

Audio path columns are auto-detected from:

- `path`
- `audio_path`
- `file`
- `filename`
- `wav`
- `audio`

Caption columns are auto-detected from:

- `caption`
- `text`
- `prompt`
- `description`

### Sample Schema

Each dataset sample returns:

```python
{
    "audio": torch.FloatTensor[1, T],
    "sr": int,
    "caption": str,
    "path": str,
    "duration_s": float,
    "id": str,
    "mel": torch.FloatTensor[n_mels, frames],  # when return_mel=True
}
```

### Data Dry-Run

```bash
python scripts/train_lora.py --config configs/train_lora.yaml --dry_run --dataset custom --root_dir data/custom
```

Mel cache validation:

```bash
python scripts/train_lora.py --config configs/train_lora.yaml --dry_run --dataset custom --root_dir data/custom --return_mel true --cache_mel true
```

Dry-run output:

- console batch statistics
- `outputs/YYYYMMDD_HHMMSS_data_dry_run/data_preview/audio_0.wav`
- `outputs/YYYYMMDD_HHMMSS_data_dry_run/metadata.json`
- optional mel cache under `data/<dataset>/.cache/mel/`

## LoRA Training

Run the minimal training loop:

```bash
python scripts/train_lora.py --config configs/train_lora.yaml
```

Smaller MVP run:

```bash
python scripts/train_lora.py --config configs/train_lora.yaml --max_steps 20 --dataset custom --root_dir data/custom
```

Resume from checkpoint:

```bash
python scripts/train_lora.py --config configs/train_lora.yaml --resume_from outputs/20260302_120000_m4_lora_train/checkpoint/step_000050
```

The training script supports:

- `accelerate.Accelerator`
- mixed precision via `train.mixed_precision`
- gradient accumulation via `train.grad_accum_steps`
- gradient clipping via `train.max_grad_norm`
- optional EMA via `train.ema`
- CLI overrides for train, data, and LoRA hyperparameters

Saved training artifacts:

- `outputs/<run_id>/lora/adapter_config.json`
- `outputs/<run_id>/lora/adapter_model.safetensors`
- `outputs/<run_id>/lora/toy_lora_metadata.json`
- `outputs/<run_id>/train_log.txt`
- `outputs/<run_id>/train_config_merged.yaml`
- `outputs/<run_id>/checkpoint/step_xxxxxx/`

## Eval

Run batch evaluation:

```bash
python scripts/eval.py --config configs/eval.yaml
```

Default prompt file:

```text
configs/prompts_eval.txt
```

Each non-empty, non-comment line is treated as one prompt.

Eval output:

- `outputs/<run_id>/eval/metrics.json`
- `outputs/<run_id>/eval/table.csv`
- `outputs/<run_id>/eval/samples/`

Implemented metrics:

- CLAP text-audio similarity when the CLAP model can be loaded
- fallback-safe audio stats:
  - `mean`
  - `std`
  - `peak`
  - `rms`
  - `silence_ratio`
  - `clipping_ratio`
  - `effective_duration_s`
- stable `signature_int16` for reproducible reporting

If CLAP model loading fails, eval falls back to stats-only mode and records:

- `clap_status.available=false`
- `clap_status.reason`

## Regression

Create or update the golden signatures:

```bash
python scripts/regression_test.py --config configs/regression.yaml --update_golden
```

Run the regression check:

```bash
python scripts/regression_test.py --config configs/regression.yaml
```

Regression compares:

- output file existence
- sample rate
- non-empty waveform
- int16-quantized SHA256 signature
- waveform stats under tolerances:
  - `mean`
  - `std`
  - `peak`
  - `rms`
  - `silence_ratio`

Why int16 hash:

- raw float hashes are too sensitive to tiny device or dependency differences
- quantizing to int16 preserves meaningful waveform differences while tolerating negligible float noise
- signature mismatch is still reported, but stats tolerance can keep the run green when the change is numerically harmless

## Milestone 4 Backend Note

The config surface already exposes:

- `train.backend: diffusers | toy_mel_diffusion`
- `train.model_id`
- `train.pipeline_type`

For the MVP, direct AudioLDM or AudioLDM2 component-level fine-tuning is not assumed to be stable across all `diffusers` versions and pipeline internals. The training script therefore logs the requested backend and falls back to `toy_mel_diffusion` if needed.

That fallback still preserves the important engineering guarantees:

- LoRA injection through `peft`
- trainable attention-like target modules
- save/load adapter workflow
- checkpoint resume path
- inference-side adapter loading

## Configuration

`configs/train_lora.yaml` contains three main sections:

```yaml
train:
  backend: "diffusers"
  model_id: "cvssp/audioldm2"
  pipeline_type: "audioldm2"
  device: "auto"
  dtype: "auto"
  output_dir: "outputs"
  run_name: "m4_lora_train"
  max_steps: 200
  batch_size: 2
  grad_accum_steps: 4
  lr: 1.0e-4
  mixed_precision: "fp16"
  resume_from: null

lora:
  target: "unet"
  r: 8
  alpha: 16
  dropout: 0.0
  target_modules: ["to_q", "to_k", "to_v", "to_out.0"]
  lora_scale_infer: 1.0

data:
  dataset: "custom"
  root_dir: "data/custom"
  target_sr: 16000
  duration_s: 5.0
  return_mel: true
  cache_mel: true
```

Important CLI overrides:

- training:
  - `--max_steps`
  - `--lr`
  - `--batch_size`
  - `--grad_accum_steps`
  - `--mixed_precision`
  - `--resume_from`
- data:
  - `--dataset`
  - `--root_dir`
  - `--split`
  - `--duration_s`
  - `--target_sr`
  - `--return_mel`
  - `--cache_mel`
- LoRA:
  - `--lora_r`
  - `--lora_alpha`
  - `--lora_dropout`
  - `--lora_target`

## Troubleshooting

- `ModuleNotFoundError: t2audio`
  - Run commands from the repository root: `t2audio-lab/`
- `No module named peft` or `No module named accelerate`
  - Install dependencies with `pip install -r requirements.txt`
- LoRA modules matched count is zero
  - Check `lora.target_modules` against the actual module names; the toy backend expects attention-style names such as `to_q`, `to_k`, `to_v`, `to_out.0`
- requested training backend is `diffusers` but logs show `toy_mel_diffusion`
  - This is the current fallback path for Milestone 4 MVP when direct AudioLDM component training is not used
- inference did not change after loading LoRA
  - Check `generation.lora_loaded` and `generation.lora_backend` in metadata
- `generation.lora_error` is populated
  - The adapter path exists but failed to load cleanly; inspect `log.txt`
- GPU OOM during training
  - Reduce `train.batch_size`, `data.duration_s`, or switch to CPU for debugging
- loss becomes `nan`
  - Lower `lr`, use `mixed_precision: no`, or inspect the input audio for clipped or degenerate samples
- CPU training is slow
  - This is expected; Milestone 4 is engineered for GPU-first usage, with CPU mainly as a debug fallback
- first LoRA inference is slow
  - The model or adapter is being loaded; later runs with the same cache key reuse the pipeline
- eval has `clap_available=false`
  - The CLAP model could not be loaded; inspect `clap_status.reason` in `metrics.json`
- regression failed but signatures changed only slightly
  - Inspect `outputs/<run_id>/regression/report.json`; the script distinguishes hard tolerance failures from signature-only drift

## TODO By Milestone

- Milestone 6+: add stronger reference-based metrics such as FAD when a reference dataset is available
