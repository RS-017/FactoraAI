"""Reusable PyTorch training loop with AMP, gradient accumulation, early stopping, and checkpointing."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.evaluation.evaluate import evaluate_model
from src.utils.logger import get_logger

logger = get_logger("factora_ai.training.trainer")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and hardware options for model training."""

    model_name: str
    epochs: int = 3
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-5
    head_learning_rate: Optional[float] = None
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    use_amp: bool = True
    early_stopping_patience: int = 2
    seed: int = 42
    model_version: str = "1.0.0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Trainer:
    """Unified trainer for BiLSTM, BERT, and Hybrid BERT-BiLSTM."""

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        device: torch.device,
        output_dir: str | Path,
        preprocessing_config: Optional[dict[str, Any]] = None,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.preprocessing_config = preprocessing_config or {}
        self.criterion = nn.CrossEntropyLoss()

    def _build_optimizer(self) -> torch.optim.Optimizer:
        if (
            hasattr(self.model, "get_optimizer_param_groups")
            and self.config.head_learning_rate is not None
        ):
            groups = self.model.get_optimizer_param_groups(
                bert_lr=self.config.learning_rate,
                head_lr=self.config.head_learning_rate,
                weight_decay=self.config.weight_decay,
            )
            return torch.optim.AdamW(groups)

        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume_from: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Train the model, select best checkpoint by validation macro F1, and persist artifacts."""
        optimizer = self._build_optimizer()
        steps_per_epoch = max(
            1, len(train_loader) // max(1, self.config.gradient_accumulation_steps)
        )
        total_steps = steps_per_epoch * self.config.epochs
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        amp_enabled = self.config.use_amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        start_epoch = 1
        best_val_f1 = -1.0
        patience_counter = 0
        history: list[dict[str, Any]] = []

        if resume_from is not None and Path(resume_from).exists():
            ckpt = torch.load(resume_from, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_val_f1 = float(ckpt.get("best_val_macro_f1", -1.0))
            history = list(ckpt.get("history", []))
            logger.info("Resumed from %s at epoch %d", resume_from, start_epoch)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        t_start = time.perf_counter()
        best_val_eval: dict[str, Any] = {}

        for epoch in range(start_epoch, self.config.epochs + 1):
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            total_samples = 0

            for step, batch in enumerate(train_loader, start=1):
                labels = batch["label"].to(self.device)
                input_ids = batch["input_ids"].to(self.device)
                kwargs: dict[str, Any] = {}
                if "attention_mask" in batch:
                    kwargs["attention_mask"] = batch["attention_mask"].to(self.device)
                if "length" in batch:
                    kwargs["lengths"] = batch["length"].to(self.device)

                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    logits = self.model(input_ids=input_ids, **kwargs)
                    loss = self.criterion(logits, labels)
                    scaled_loss = loss / max(1, self.config.gradient_accumulation_steps)

                scaler.scale(scaled_loss).backward()

                bs = int(labels.size(0))
                running_loss += float(loss.item()) * bs
                total_samples += bs

                is_accum_step = (step % self.config.gradient_accumulation_steps == 0) or (
                    step == len(train_loader)
                )
                if is_accum_step:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            train_loss = running_loss / max(1, total_samples)
            val_eval = evaluate_model(
                self.model, val_loader, self.device, criterion=self.criterion, use_amp=amp_enabled
            )
            val_metrics = val_eval["metrics"]
            val_f1 = float(val_metrics["macro_f1"])

            epoch_record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_f1,
                "val_fake_recall": val_metrics["fake_recall"],
            }
            history.append(epoch_record)
            logger.info(
                "[%s] Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | val_macro_f1=%.4f",
                self.config.model_name,
                epoch,
                self.config.epochs,
                train_loss,
                val_metrics["loss"],
                val_metrics["accuracy"],
                val_f1,
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_eval = val_eval
                patience_counter = 0
                ckpt_payload = {
                    "epoch": epoch,
                    "model_name": self.config.model_name,
                    "model_config": self.model.config.to_dict() if hasattr(self.model, "config") else {},
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_macro_f1": best_val_f1,
                    "history": history,
                }
                torch.save(ckpt_payload, self.output_dir / "best_checkpoint.pt")
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stopping_patience:
                    logger.info(
                        "[%s] Early stopping triggered at epoch %d (patience=%d).",
                        self.config.model_name,
                        epoch,
                        self.config.early_stopping_patience,
                    )
                    break

        duration_s = round(time.perf_counter() - t_start, 2)
        peak_gpu_mb = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 2)
            if self.device.type == "cuda"
            else 0.0
        )

        # Reload best checkpoint to ensure saved metrics/model state match best epoch
        best_ckpt = torch.load(
            self.output_dir / "best_checkpoint.pt", map_location=self.device, weights_only=False
        )
        self.model.load_state_dict(best_ckpt["model_state_dict"])

        metadata = {
            "model_name": self.config.model_name,
            "model_version": self.config.model_version,
            "training_status": "trained",
            "dataset_split": "welfake_70_15_15_seed42",
            "label_mapping": {"0": "FAKE", "1": "REAL"},
            "model_config": best_ckpt.get("model_config", {}),
            "training_config": self.config.to_dict(),
            "preprocessing_config": self.preprocessing_config,
            "best_epoch": best_ckpt["epoch"],
            "training_duration_seconds": duration_s,
            "peak_gpu_memory_mb": peak_gpu_mb,
            "validation_metrics": best_val_eval.get("metrics", {}),
        }
        (self.output_dir / "training_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        (self.output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return {
            "metadata": metadata,
            "history": history,
            "best_val_eval": best_val_eval,
        }
