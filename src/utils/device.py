"""GPU/CUDA availability detection, VRAM reporting, and device selection helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class DeviceInfo:
    """Diagnostic summary of the selected PyTorch compute device."""

    selected_device: str
    cuda_available: bool
    cuda_version: Optional[str]
    device_count: int
    gpu_name: Optional[str]
    vram_total_mb: Optional[float]
    reason: str


def get_device_info(preferred: str = "auto", device_index: int = 0) -> DeviceInfo:
    """Inspect CUDA availability and select an appropriate PyTorch device."""
    normalized = preferred.strip().lower()
    if normalized not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device preference: {preferred!r}")

    cuda_available = bool(torch.cuda.is_available())
    cuda_version = torch.version.cuda if cuda_available else None
    device_count = torch.cuda.device_count() if cuda_available else 0

    gpu_name: Optional[str] = None
    vram_total_mb: Optional[float] = None
    if cuda_available and device_index < device_count:
        props = torch.cuda.get_device_properties(device_index)
        gpu_name = props.name
        vram_total_mb = round(props.total_memory / (1024 ** 2), 2)

    if normalized == "cpu":
        return DeviceInfo(
            selected_device="cpu",
            cuda_available=cuda_available,
            cuda_version=cuda_version,
            device_count=device_count,
            gpu_name=gpu_name,
            vram_total_mb=vram_total_mb,
            reason="CPU explicitly requested.",
        )

    if cuda_available and device_count > 0:
        return DeviceInfo(
            selected_device=f"cuda:{device_index}",
            cuda_available=True,
            cuda_version=cuda_version,
            device_count=device_count,
            gpu_name=gpu_name,
            vram_total_mb=vram_total_mb,
            reason="CUDA GPU detected and selected.",
        )

    reason = (
        "CUDA requested but unavailable; falling back to CPU."
        if normalized == "cuda"
        else "CUDA unavailable; using CPU."
    )
    return DeviceInfo(
        selected_device="cpu",
        cuda_available=False,
        cuda_version=None,
        device_count=0,
        gpu_name=None,
        vram_total_mb=None,
        reason=reason,
    )


def get_torch_device(preferred: str = "auto", device_index: int = 0) -> torch.device:
    """Return a ``torch.device`` selected via ``get_device_info``."""
    info = get_device_info(preferred=preferred, device_index=device_index)
    return torch.device(info.selected_device)


def format_device_diagnostics(info: DeviceInfo) -> str:
    """Format a human-readable diagnostic summary for logging or CLI output."""
    if info.cuda_available:
        return (
            f"Device={info.selected_device} | GPU={info.gpu_name} | "
            f"VRAM={info.vram_total_mb} MiB | CUDA={info.cuda_version} | {info.reason}"
        )
    return f"Device={info.selected_device} | CUDA=unavailable | {info.reason}"
