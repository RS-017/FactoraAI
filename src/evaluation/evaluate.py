"""Model evaluation loop, latency measurement, and evaluation curve plotting."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_classification_metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Evaluate a model on a DataLoader and return metrics, latency, logits, and probs."""
    model.eval()
    loss_fn = criterion or nn.CrossEntropyLoss()

    all_labels: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_logits: list[torch.Tensor] = []
    batch_latencies_ms: list[float] = []
    total_loss = 0.0
    total_samples = 0

    amp_enabled = use_amp and device.type == "cuda"

    for batch in dataloader:
        labels = batch["label"].to(device)
        input_ids = batch["input_ids"].to(device)
        kwargs: dict[str, Any] = {}
        if "attention_mask" in batch:
            kwargs["attention_mask"] = batch["attention_mask"].to(device)
        if "length" in batch:
            kwargs["lengths"] = batch["length"].to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(input_ids=input_ids, **kwargs)
            loss = loss_fn(logits, labels)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        bs = int(labels.size(0))
        total_loss += float(loss.item()) * bs
        total_samples += bs
        batch_latencies_ms.append((t1 - t0) * 1000.0)

        probs = F.softmax(logits.float(), dim=-1)
        preds = torch.argmax(probs, dim=-1)

        all_logits.append(logits.float().cpu())
        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    y_true = np.concatenate(all_labels, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    probs_np = np.concatenate(all_probs, axis=0)
    logits_tensor = torch.cat(all_logits, dim=0)

    metrics = compute_classification_metrics(y_true, y_pred, probs_np)
    metrics["loss"] = round(total_loss / max(1, total_samples), 4)
    metrics["mean_batch_latency_ms"] = round(float(np.mean(batch_latencies_ms)), 3)
    metrics["median_batch_latency_ms"] = round(float(np.median(batch_latencies_ms)), 3)
    metrics["num_samples"] = total_samples

    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs_np,
        "logits": logits_tensor,
    }


def save_evaluation_plots(
    y_true: np.ndarray,
    probs: np.ndarray,
    history: list[dict[str, Any]],
    output_dir: str | Path,
    model_name: str,
) -> list[Path]:
    """Save training curves, confusion matrix, ROC curve, and PR curve (FAKE=0 positive)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if history:
        epochs = [h["epoch"] for h in history]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
        axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss")
        axes[0].set_title(f"{model_name} Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()

        axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="Val Acc", color="#2ca02c")
        axes[1].set_title(f"{model_name} Val Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()

        axes[2].plot(epochs, [h["val_macro_f1"] for h in history], label="Val Macro F1", color="#9467bd")
        axes[2].set_title(f"{model_name} Val Macro F1")
        axes[2].set_xlabel("Epoch")
        axes[2].legend()

        fig.tight_layout()
        p_curves = out_dir / "training_curves.png"
        fig.savefig(p_curves, dpi=150)
        plt.close(fig)
        saved.append(p_curves)

    # Confusion matrix
    y_pred = np.argmax(probs, axis=1)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["FAKE (0)", "REAL (1)"], cmap="Blues", ax=ax
    )
    ax.set_title(f"{model_name} Confusion Matrix")
    fig.tight_layout()
    p_cm = out_dir / "confusion_matrix.png"
    fig.savefig(p_cm, dpi=150)
    plt.close(fig)
    saved.append(p_cm)

    # ROC & PR curves (positive class = FAKE = 0)
    y_true_fake = (y_true == 0).astype(int)
    prob_fake = probs[:, 0]
    if len(np.unique(y_true_fake)) == 2:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        RocCurveDisplay.from_predictions(y_true_fake, prob_fake, name=f"{model_name} (FAKE=pos)", ax=ax)
        ax.set_title(f"{model_name} ROC Curve (Positive = FAKE)")
        fig.tight_layout()
        p_roc = out_dir / "roc_curve.png"
        fig.savefig(p_roc, dpi=150)
        plt.close(fig)
        saved.append(p_roc)

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        PrecisionRecallDisplay.from_predictions(y_true_fake, prob_fake, name=f"{model_name} (FAKE=pos)", ax=ax)
        ax.set_title(f"{model_name} PR Curve (Positive = FAKE)")
        fig.tight_layout()
        p_pr = out_dir / "pr_curve.png"
        fig.savefig(p_pr, dpi=150)
        plt.close(fig)
        saved.append(p_pr)

    return saved
