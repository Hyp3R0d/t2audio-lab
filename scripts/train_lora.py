"""LoRA training entrypoint with dataset dry-run and toy diffusion training."""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from t2audio.data import AudioCapsDataset, ClothoDataset, CustomCaptionedAudioDataset
from t2audio.models.diffusion_spec import (
    DEFAULT_TOY_HIDDEN_DIM,
    DEFAULT_TOY_NUM_TIMESTEPS,
    DEFAULT_TOY_TEXT_DIM,
    NoiseScheduler,
    ToyMelDenoiser,
    create_toy_denoiser_config,
    prepare_toy_training_batch,
    save_toy_lora_metadata,
)
from t2audio.utils.audio_io import create_run_dir, ensure_dir, save_json, save_wav, summarize_waveform
from t2audio.utils.config import load_yaml_config
from t2audio.utils.logging import setup_logger
from t2audio.utils.seed import set_global_seed


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dry-run inspection and training."""

    parser = argparse.ArgumentParser(description="LoRA training entrypoint with dataset dry-run support.")
    parser.add_argument("--config", type=str, default="configs/train_lora.yaml", help="Path to training config.")
    parser.add_argument("--dry_run", action="store_true", help="Inspect data pipeline without training.")

    parser.add_argument("--dataset", type=str, default=None, help="Override dataset type.")
    parser.add_argument("--root_dir", type=str, default=None, help="Override dataset root directory.")
    parser.add_argument("--split", type=str, default=None, help="Override dataset split.")
    parser.add_argument("--duration_s", type=float, default=None, help="Override target duration.")
    parser.add_argument("--target_sr", type=int, default=None, help="Override target sample rate.")

    parser.add_argument("--max_steps", type=int, default=None, help="Override max training steps.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--grad_accum_steps", type=int, default=None, help="Override grad accumulation.")
    parser.add_argument("--mixed_precision", type=str, default=None, help="Override mixed precision mode.")
    parser.add_argument("--resume_from", type=str, default=None, help="Resume from checkpoint path.")

    parser.add_argument("--return_mel", type=_parse_bool, default=None, help="Override mel return flag.")
    parser.add_argument("--cache_mel", type=_parse_bool, default=None, help="Override mel caching flag.")

    parser.add_argument("--lora_r", type=int, default=None, help="Override LoRA rank.")
    parser.add_argument("--lora_alpha", type=int, default=None, help="Override LoRA alpha.")
    parser.add_argument("--lora_dropout", type=float, default=None, help="Override LoRA dropout.")
    parser.add_argument("--lora_target", type=str, default=None, help="Override LoRA target.")

    parser.add_argument("--num_batches", type=int, default=2, help="Number of batches to inspect in dry-run.")
    parser.add_argument("--preview_samples", type=int, default=4, help="Number of preview wav files to export.")
    return parser.parse_args()


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply CLI overrides to the training config."""

    merged = dict(config)
    train_cfg = dict(merged.get("train", {}))
    data_cfg = dict(merged.get("data", {}))
    lora_cfg = dict(merged.get("lora", {}))
    merged["train"] = train_cfg
    merged["data"] = data_cfg
    merged["lora"] = lora_cfg

    train_overrides = {
        "max_steps": args.max_steps,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "mixed_precision": args.mixed_precision,
        "resume_from": args.resume_from,
    }
    for key, value in train_overrides.items():
        if value is not None:
            train_cfg[key] = value

    data_overrides = {
        "dataset": args.dataset,
        "root_dir": args.root_dir,
        "split": args.split,
        "duration_s": args.duration_s,
        "target_sr": args.target_sr,
        "return_mel": args.return_mel,
        "cache_mel": args.cache_mel,
    }
    for key, value in data_overrides.items():
        if value is not None:
            data_cfg[key] = value

    lora_overrides = {
        "r": args.lora_r,
        "alpha": args.lora_alpha,
        "dropout": args.lora_dropout,
        "target": args.lora_target,
    }
    for key, value in lora_overrides.items():
        if value is not None:
            lora_cfg[key] = value
    return merged


def create_dataset_from_config(config: dict[str, Any]) -> torch.utils.data.Dataset:
    """Create a dataset instance from the config dictionary."""

    data_cfg = dict(config.get("data", {}))
    dataset_name = str(data_cfg.get("dataset", "custom")).lower()
    root_dir = _resolve_path(data_cfg.get("root_dir", "data/custom"))
    common_kwargs = {
        "target_sr": int(data_cfg.get("target_sr", 16000)),
        "duration_s": float(data_cfg.get("duration_s", 5.0)),
        "pad_mode": str(data_cfg.get("pad_mode", "repeat")),
        "return_audio": True,
        "return_mel": bool(data_cfg.get("return_mel", False)),
        "n_mels": int(data_cfg.get("n_mels", 64)),
        "hop_length": int(data_cfg.get("hop_length", 160)),
        "win_length": int(data_cfg.get("win_length", 400)),
        "fmin": float(data_cfg.get("fmin", 20.0)),
        "fmax": float(data_cfg.get("fmax", 8000.0)),
        "cache_mel": bool(data_cfg.get("cache_mel", False)),
    }

    if dataset_name == "audiocaps":
        return AudioCapsDataset(root_dir=root_dir, split=str(data_cfg.get("split", "train")), **common_kwargs)
    if dataset_name == "clotho":
        return ClothoDataset(root_dir=root_dir, split=str(data_cfg.get("split", "train")), **common_kwargs)
    if dataset_name == "custom":
        return CustomCaptionedAudioDataset(root_dir=root_dir, csv_name="captions.csv", **common_kwargs)
    raise ValueError(f"Unsupported dataset '{dataset_name}'. Use one of ['audiocaps', 'clotho', 'custom'].")


def run_dry_run(config: dict[str, Any], run_dir: Path, num_batches: int, preview_samples: int) -> None:
    """Run a lightweight data inspection loop and export preview artifacts."""

    logger = setup_logger(run_dir / "log.txt", logger_name="t2audio.data")
    logger.info("Starting data dry-run")

    dataset = create_dataset_from_config(config)
    data_cfg = config["data"]
    batch_size = int(config.get("train", {}).get("batch_size", data_cfg.get("batch_size", 1)))
    num_workers = int(data_cfg.get("num_workers", 0))
    shuffle = bool(data_cfg.get("shuffle", True))

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    preview_dir = ensure_dir(run_dir / "data_preview")
    collected_stats: list[dict[str, Any]] = []
    caption_examples: list[str] = []
    preview_count = 0
    total_samples = 0
    start_time = time.perf_counter()

    for batch_index, batch in enumerate(dataloader):
        if batch_index >= num_batches:
            break

        batch_audio = batch["audio"]
        batch_peaks = batch_audio.abs().amax(dim=-1).squeeze(1).tolist()
        batch_durations = batch["duration_s"].tolist()
        batch_captions = list(batch["caption"])
        batch_paths = list(batch["path"])

        caption_examples.extend(batch_captions[:2])
        total_samples += len(batch_captions)

        batch_summary = {
            "batch_index": batch_index,
            "batch_size": len(batch_captions),
            "avg_duration_s": round(statistics.mean(batch_durations), 4),
            "min_duration_s": round(min(batch_durations), 4),
            "max_duration_s": round(max(batch_durations), 4),
            "avg_peak": round(statistics.mean(batch_peaks), 6),
            "sample_caption": batch_captions[0] if batch_captions else "",
            "sample_path": batch_paths[0] if batch_paths else "",
            "mel_shape": list(batch["mel"].shape[1:]) if "mel" in batch else None,
        }
        collected_stats.append(batch_summary)
        logger.info("Batch %s stats: %s", batch_index, batch_summary)
        print(f"Batch {batch_index}: {batch_summary}")

        while preview_count < preview_samples and preview_count < total_samples:
            local_index = preview_count - (total_samples - len(batch_captions))
            if local_index < 0 or local_index >= len(batch_captions):
                break

            waveform = batch_audio[local_index]
            sample_rate = int(batch["sr"][local_index].item())
            preview_audio_path = preview_dir / f"audio_{preview_count}.wav"
            save_wav(preview_audio_path, waveform, sample_rate)
            preview_meta = {
                "id": batch["id"][local_index],
                "caption": batch_captions[local_index],
                "path": batch_paths[local_index],
                "duration_s": float(batch_durations[local_index]),
                "waveform_stats": summarize_waveform(waveform, sample_rate),
            }
            save_json(preview_dir / f"audio_{preview_count}.json", preview_meta)
            preview_count += 1

    elapsed_s = time.perf_counter() - start_time
    all_durations = [item["avg_duration_s"] for item in collected_stats]
    dry_run_summary = {
        "dataset": data_cfg.get("dataset"),
        "root_dir": str(_resolve_path(data_cfg.get("root_dir", "data/custom"))),
        "split": data_cfg.get("split"),
        "num_dataset_samples": len(dataset),
        "num_batches_inspected": len(collected_stats),
        "num_samples_seen": total_samples,
        "num_preview_files": preview_count,
        "return_mel": bool(data_cfg.get("return_mel", False)),
        "cache_mel": bool(data_cfg.get("cache_mel", False)),
        "cache_dir": str(_resolve_path(data_cfg.get("root_dir", "data/custom")) / ".cache" / "mel"),
        "avg_batch_duration_s": round(statistics.mean(all_durations), 4) if all_durations else 0.0,
        "caption_examples": caption_examples[:4],
        "batch_summaries": collected_stats,
        "elapsed_s": round(elapsed_s, 4),
    }
    save_json(run_dir / "metadata.json", dry_run_summary)
    logger.info("Dry-run summary saved to %s", run_dir / "metadata.json")
    print(f"Preview exported to: {preview_dir}")
    print(f"Dry-run summary saved to: {run_dir / 'metadata.json'}")


def run_training(config: dict[str, Any]) -> None:
    """Run the toy LoRA training loop with accelerate."""

    train_cfg = config["train"]
    data_cfg = config["data"]
    lora_cfg = config["lora"]

    output_root = ROOT_DIR / str(train_cfg.get("output_dir", "outputs"))
    run_dir = create_run_dir(output_root, str(train_cfg.get("run_name", "m4_lora_train")))
    lora_dir = ensure_dir(run_dir / "lora")
    checkpoint_root = ensure_dir(run_dir / "checkpoint")
    logger = setup_logger(run_dir / "train_log.txt", logger_name="t2audio.train")

    merged_config_path = run_dir / "train_config_merged.yaml"
    with merged_config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=False)

    set_global_seed(int(train_cfg.get("seed", 42)))

    try:
        from accelerate import Accelerator
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise ImportError(
            "Milestone 4 training requires `accelerate` and `peft`. Install requirements.txt first."
        ) from exc

    requested_backend = str(train_cfg.get("backend", "diffusers")).lower()
    backend_used = "toy_mel_diffusion"
    if requested_backend != "toy_mel_diffusion":
        logger.warning(
            "Requested training backend '%s' is not implemented yet. Falling back to toy_mel_diffusion.",
            requested_backend,
        )

    accelerator = Accelerator(
        gradient_accumulation_steps=int(train_cfg.get("grad_accum_steps", 1)),
        mixed_precision=str(train_cfg.get("mixed_precision", "no")),
    )

    dataset = create_dataset_from_config(config)
    if not bool(data_cfg.get("return_mel", False)):
        raise ValueError("Milestone 4 training requires data.return_mel=true.")

    dataloader = DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 2)),
        shuffle=bool(data_cfg.get("shuffle", True)),
        num_workers=int(train_cfg.get("num_workers", data_cfg.get("num_workers", 0))),
    )

    toy_model_config = create_toy_denoiser_config(
        n_mels=int(data_cfg.get("n_mels", 64)),
        text_embedding_dim=DEFAULT_TOY_TEXT_DIM,
        hidden_dim=DEFAULT_TOY_HIDDEN_DIM,
        max_timesteps=DEFAULT_TOY_NUM_TIMESTEPS,
    )
    base_model = ToyMelDenoiser(**toy_model_config)

    target_modules = list(lora_cfg.get("target_modules", ["to_q", "to_k", "to_v", "to_out.0"]))
    matched_modules = [
        name for name, _ in base_model.named_modules() if any(name.endswith(target) or name == target for target in target_modules)
    ]
    logger.info("LoRA target modules=%s matched modules count=%s", target_modules, len(matched_modules))
    if not matched_modules:
        logger.warning("No exact module matches found for target_modules=%s", target_modules)

    lora_model = get_peft_model(
        base_model,
        LoraConfig(
            r=int(lora_cfg.get("r", 8)),
            lora_alpha=int(lora_cfg.get("alpha", 16)),
            lora_dropout=float(lora_cfg.get("dropout", 0.0)),
            target_modules=target_modules,
            bias=str(lora_cfg.get("bias", "none")),
        ),
    )
    lora_model.print_trainable_parameters()

    optimizer = AdamW(
        lora_model.parameters(),
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    total_steps = int(train_cfg.get("max_steps", 200))
    warmup_steps = int(train_cfg.get("warmup_steps", 20))
    lr_scheduler = LambdaLR(optimizer, lr_lambda=lambda step: _lr_lambda(step, warmup_steps, total_steps))
    noise_scheduler = NoiseScheduler(num_train_timesteps=DEFAULT_TOY_NUM_TIMESTEPS)

    lora_model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        lora_model,
        optimizer,
        dataloader,
        lr_scheduler,
    )

    global_step = 0
    ema_helper = SimpleEMA(lora_model, decay=0.999) if bool(train_cfg.get("ema", False)) else None
    resume_from = train_cfg.get("resume_from")
    if resume_from:
        global_step = _load_checkpoint(resume_from, accelerator, lora_model, optimizer, lr_scheduler, logger)

    logger.info("Training start: backend_used=%s total_steps=%s", backend_used, total_steps)
    logger.info("Git commit: %s", _get_git_commit_hash())

    step_started_at = time.perf_counter()
    train_iterator = iter(dataloader)
    while global_step < total_steps:
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(dataloader)
            batch = next(train_iterator)

        with accelerator.accumulate(lora_model):
            mel, text_embeddings = prepare_toy_training_batch(
                batch=batch,
                device=accelerator.device,
                text_embedding_dim=toy_model_config["text_embedding_dim"],
            )
            noise = torch.randn_like(mel)
            timesteps = torch.randint(
                low=0,
                high=noise_scheduler.num_train_timesteps,
                size=(mel.shape[0],),
                device=accelerator.device,
                dtype=torch.long,
            )
            noisy_mel = noise_scheduler.add_noise(mel, noise, timesteps)
            model_pred = lora_model(noisy_mel, timesteps, text_embeddings)
            loss = torch.nn.functional.mse_loss(model_pred, noise)

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(lora_model.parameters(), float(train_cfg.get("max_grad_norm", 1.0)))
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            if ema_helper is not None and accelerator.sync_gradients:
                ema_helper.update(lora_model)

        if accelerator.sync_gradients:
            global_step += 1
            current_lr = optimizer.param_groups[0]["lr"]
            elapsed_s = time.perf_counter() - step_started_at

            if global_step % int(train_cfg.get("log_every", 10)) == 0 or global_step == 1:
                logger.info(
                    "step=%s loss=%.6f lr=%.8f elapsed_s=%.4f",
                    global_step,
                    float(loss.detach().item()),
                    current_lr,
                    elapsed_s,
                )

            if global_step % int(train_cfg.get("save_every", 50)) == 0 or global_step == total_steps:
                save_training_artifacts(
                    accelerator=accelerator,
                    model=lora_model,
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    lora_dir=lora_dir,
                    checkpoint_root=checkpoint_root,
                    global_step=global_step,
                    config=config,
                    backend_used=backend_used,
                    matched_modules=matched_modules,
                    toy_model_config=toy_model_config,
                    logger=logger,
                )
            step_started_at = time.perf_counter()

    logger.info("Training completed successfully at step=%s", global_step)


def save_training_artifacts(
    accelerator: Any,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    lora_dir: Path,
    checkpoint_root: Path,
    global_step: int,
    config: dict[str, Any],
    backend_used: str,
    matched_modules: list[str],
    toy_model_config: dict[str, Any],
    logger: Any,
) -> None:
    """Save LoRA weights, metadata, and a resumable checkpoint."""

    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(str(lora_dir), safe_serialization=True)

    toy_metadata = {
        "training_backend_requested": config["train"].get("backend", "diffusers"),
        "training_backend_used": backend_used,
        "pipeline_type": config["train"].get("pipeline_type", "audioldm2"),
        "model_id": config["train"].get("model_id", "cvssp/audioldm2"),
        "toy_model": toy_model_config,
        "data": config["data"],
        "lora": config["lora"],
        "global_step": global_step,
        "matched_modules": matched_modules,
        "git_commit": _get_git_commit_hash(),
    }
    save_toy_lora_metadata(lora_dir / "toy_lora_metadata.json", toy_metadata)

    checkpoint_dir = ensure_dir(checkpoint_root / f"step_{global_step:06d}")
    accelerator.save_state(str(checkpoint_dir / "accelerator_state"))
    torch.save(
        {
            "global_step": global_step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "train_config": config["train"],
            "lora_config": config["lora"],
            "backend_used": backend_used,
        },
        checkpoint_dir / "trainer_state.pt",
    )
    logger.info("Saved LoRA adapter and checkpoint at step=%s", global_step)


def _load_checkpoint(
    resume_from: str | Path,
    accelerator: Any,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    logger: Any,
) -> int:
    """Resume optimizer, scheduler, and accelerator state from a checkpoint."""

    checkpoint_dir = Path(resume_from)
    accelerator_state_dir = checkpoint_dir / "accelerator_state"
    trainer_state_path = checkpoint_dir / "trainer_state.pt"
    if not accelerator_state_dir.exists() or not trainer_state_path.exists():
        raise FileNotFoundError(
            f"Checkpoint is incomplete at {checkpoint_dir}. Expected accelerator_state/ and trainer_state.pt."
        )

    accelerator.load_state(str(accelerator_state_dir))
    trainer_state = torch.load(trainer_state_path, map_location="cpu")
    optimizer.load_state_dict(trainer_state["optimizer"])
    scheduler.load_state_dict(trainer_state["scheduler"])
    global_step = int(trainer_state.get("global_step", 0))
    logger.info("Resumed training from %s at step=%s", checkpoint_dir, global_step)
    return global_step


class SimpleEMA:
    """Optional EMA helper for trainable parameters."""

    def __init__(self, model: Any, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    def update(self, model: Any) -> None:
        """Update EMA state from the current model parameters."""

        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.shadow:
                continue
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)


def main() -> None:
    """Main entrypoint."""

    args = parse_args()
    config_path = _resolve_path(args.config)
    config = apply_overrides(load_yaml_config(config_path), args)

    if args.dry_run:
        run_dir = create_run_dir(ROOT_DIR / str(config.get("train", {}).get("output_dir", "outputs")), "data_dry_run")
        run_dry_run(config, run_dir=run_dir, num_batches=args.num_batches, preview_samples=args.preview_samples)
        return

    run_training(config)


def _lr_lambda(current_step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup followed by constant learning rate."""

    if current_step < warmup_steps:
        return float(current_step + 1) / max(1, warmup_steps)
    return 1.0


def _parse_bool(value: str) -> bool:
    """Parse a common CLI boolean representation."""

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def _resolve_path(path_like: str | Path) -> Path:
    """Resolve a repository-relative path."""

    path = Path(path_like)
    if path.is_absolute():
        return path
    return ROOT_DIR / path


def _get_git_commit_hash() -> str:
    """Return the current git commit hash if available."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT_DIR,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()
