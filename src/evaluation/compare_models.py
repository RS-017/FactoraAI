"""Cross-architecture model comparison and report table generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def build_comparison_table(models_root: str | Path, output_dir: str | Path) -> pd.DataFrame:
    """Collect validation/test metrics from trained model metadata into a comparison CSV."""
    root = Path(models_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for name in ("bilstm", "bert", "hybrid"):
        meta_path = root / name / "metadata.json"
        if not meta_path.exists():
            rows.append({"model": name, "training_status": "untrained"})
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        val = meta.get("validation_metrics", {})
        rows.append(
            {
                "model": name,
                "training_status": meta.get("training_status", "unknown"),
                "val_accuracy": val.get("accuracy"),
                "val_macro_f1": val.get("macro_f1"),
                "val_fake_recall": val.get("fake_recall"),
                "val_roc_auc_fake": val.get("roc_auc_fake"),
                "training_duration_s": meta.get("training_duration_seconds"),
                "peak_gpu_memory_mb": meta.get("peak_gpu_memory_mb"),
                "mean_batch_latency_ms": val.get("mean_batch_latency_ms"),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out / "model_comparison.csv", index=False)
    return df
