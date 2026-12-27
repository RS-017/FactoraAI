"""Classification evaluation metrics (positive class = FAKE=0) and calibration."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    probs: np.ndarray,
) -> dict[str, Any]:
    """Compute binary classification metrics with FAKE (class 0) as the positive class.

    ``probs`` must have shape ``[N, 2]`` where column 0 is P(FAKE) and column 1 is P(REAL).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    pr = np.asarray(probs, dtype=np.float64)

    acc = float(accuracy_score(yt, yp))
    macro_p = float(precision_score(yt, yp, average="macro", zero_division=0))
    macro_r = float(recall_score(yt, yp, average="macro", zero_division=0))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, average="weighted", zero_division=0))

    p_cls, r_cls, f1_cls, _ = precision_recall_fscore_support(
        yt, yp, labels=[0, 1], zero_division=0
    )
    cm = confusion_matrix(yt, yp, labels=[0, 1]).tolist()

    # Positive class = FAKE (0)
    y_true_fake = (yt == 0).astype(np.int64)
    prob_fake = pr[:, 0]
    if len(np.unique(y_true_fake)) == 2:
        roc_auc_fake = float(roc_auc_score(y_true_fake, prob_fake))
        pr_auc_fake = float(average_precision_score(y_true_fake, prob_fake))
    else:
        roc_auc_fake = float("nan")
        pr_auc_fake = float("nan")

    return {
        "positive_class": "FAKE (0)",
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "fake_precision": round(float(p_cls[0]), 4),
        "fake_recall": round(float(r_cls[0]), 4),
        "fake_f1": round(float(f1_cls[0]), 4),
        "real_precision": round(float(p_cls[1]), 4),
        "real_recall": round(float(r_cls[1]), 4),
        "real_f1": round(float(f1_cls[1]), 4),
        "roc_auc_fake": round(roc_auc_fake, 4) if not np.isnan(roc_auc_fake) else None,
        "pr_auc_fake": round(pr_auc_fake, 4) if not np.isnan(pr_auc_fake) else None,
        "confusion_matrix": cm,
    }


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling fitted strictly on validation logits."""

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * init_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        t = self.temperature.clamp(min=0.05, max=10.0)
        return logits / t

    def fit(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
        max_iter: int = 50,
    ) -> dict[str, float]:
        """Optimize temperature scalar on validation NLL."""
        device = val_logits.device
        self.to(device)
        nll_before = float(F.cross_entropy(val_logits, val_labels).item())

        optimizer = torch.optim.LBFGS([self.temperature], lr=0.05, max_iter=max_iter)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(val_logits), val_labels)
            loss.backward()
            return loss

        optimizer.step(_closure)
        nll_after = float(F.cross_entropy(self.forward(val_logits), val_labels).item())
        return {
            "temperature": round(float(self.temperature.clamp(min=0.05, max=10.0).item()), 4),
            "val_nll_before": round(nll_before, 4),
            "val_nll_after": round(nll_after, 4),
        }

    @torch.no_grad()
    def predict_probs(self, logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(logits), dim=-1)
