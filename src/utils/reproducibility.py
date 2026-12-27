"""Random seed and deterministic execution helpers for reproducible experiments."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ReproducibilityReport:
    """Summary of applied random seed and determinism settings."""

    seed: int
    deterministic: bool
    cuda_seeded: bool
    cudnn_deterministic: bool
    cudnn_benchmark: bool


def set_seed(seed: int = 42, deterministic: bool = True) -> ReproducibilityReport:
    """Set Python, NumPy, and PyTorch random seeds.

    Performance trade-off:
        When ``deterministic=True``, cuDNN auto-tuning (``cudnn.benchmark``) is
        disabled and deterministic algorithms are enabled with ``warn_only=True``.
        This improves run-to-run repeatability at the cost of slightly lower GPU
        throughput on variable-length sequences.
    """
    if seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cuda_seeded = bool(torch.cuda.is_available())
    if cuda_seeded:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    cudnn_deterministic = False
    cudnn_benchmark = True
    if hasattr(torch.backends, "cudnn"):
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            cudnn_deterministic = True
            cudnn_benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            cudnn_deterministic = False
            cudnn_benchmark = True

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)

    return ReproducibilityReport(
        seed=seed,
        deterministic=deterministic,
        cuda_seeded=cuda_seeded,
        cudnn_deterministic=cudnn_deterministic,
        cudnn_benchmark=cudnn_benchmark,
    )
