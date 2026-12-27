"""CLI entry point for auditing raw news datasets and generating Phase 2 reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running directly via `python scripts/audit_datasets.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import (
    analyze_cross_dataset_overlap,
    analyze_within_dataset_duplicates,
    compute_dataset_quality,
    discover_local_datasets,
    load_fake_or_real_news,
    load_isot_fake_true,
    load_welfake,
)
from src.utils import get_logger, get_paths, load_config


def _save_charts(
    loaded: dict[str, pd.DataFrame],
    quality_df: pd.DataFrame,
    overlap_df: pd.DataFrame,
    charts_dir: Path,
) -> list[Path]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(quality_df))
    w = 0.35
    ax.bar(x - w / 2, quality_df["fake_count"], width=w, label="FAKE (0)", color="#d9534f")
    ax.bar(x + w / 2, quality_df["real_count"], width=w, label="REAL (1)", color="#5cb85c")
    ax.set_xticks(x)
    ax.set_xticklabels(quality_df["dataset"])
    ax.set_ylabel("Article Count")
    ax.set_title("Class Distribution Across Audited Datasets")
    ax.legend()
    fig.tight_layout()
    p1 = charts_dir / "class_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Article length distribution (clipped at 1,500 words for readability)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, df in loaded.items():
        lengths = df["text"].fillna("").astype(str).str.split().str.len().clip(upper=1500)
        ax.hist(lengths, bins=40, alpha=0.45, density=True, label=name)
    ax.set_xlabel("Article Word Count (clipped at 1,500)")
    ax.set_ylabel("Density")
    ax.set_title("Normalized Article Length Distribution")
    ax.legend()
    fig.tight_layout()
    p2 = charts_dir / "article_length_distribution.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Missing-value distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, quality_df["missing_title"], width=w, label="Missing Title", color="#f0ad4e")
    ax.bar(x + w / 2, quality_df["missing_text"] + quality_df["empty_text_whitespace"], width=w, label="Missing/Empty Text", color="#5bc0de")
    ax.set_xticks(x)
    ax.set_xticklabels(quality_df["dataset"])
    ax.set_ylabel("Record Count")
    ax.set_title("Missing & Empty Text/Title Distribution")
    ax.legend()
    fig.tight_layout()
    p3 = charts_dir / "missing_values_distribution.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Duplicate distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, quality_df["duplicate_normalized_headlines"], width=w, label="Dup. Norm. Headlines", color="#7f7f7f")
    ax.bar(x + w / 2, quality_df["duplicate_normalized_texts"], width=w, label="Dup. Norm. Texts", color="#337ab7")
    ax.set_xticks(x)
    ax.set_xticklabels(quality_df["dataset"])
    ax.set_ylabel("Duplicate Count")
    ax.set_title("Within-Dataset Duplicate Distribution")
    ax.legend()
    fig.tight_layout()
    p4 = charts_dir / "duplicate_distribution.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Cross-dataset overlap summary
    if not overlap_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        pair_labels = overlap_df["dataset_a"] + " vs\n" + overlap_df["dataset_b"]
        ax.bar(pair_labels, overlap_df["shared_normalized_texts"], color="#9b59b6")
        ax.set_ylabel("Shared Unique Normalized Articles")
        ax.set_title("Cross-Dataset Article Overlap Summary")
        fig.tight_layout()
        p5 = charts_dir / "dataset_overlap_summary.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        saved.append(p5)

    return saved


def run_audit() -> None:
    """Execute the full Phase 2 dataset audit and write CSV/JSON/PNG reports."""
    cfg = load_config()
    paths = get_paths()
    logger = get_logger("factora_ai.audit", level=cfg.log_level)

    reports_dir = paths.data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    discovered = discover_local_datasets([paths.data_raw, paths.root.parent])
    logger.info("Discovered datasets: %s", {k: str(v) if v else None for k, v in discovered.items()})

    loaders = {
        "fake_or_real_news": load_fake_or_real_news,
        "welfake": load_welfake,
        "isot_fake_true": load_isot_fake_true,
    }

    loaded_objs = {}
    quality_rows = []
    label_mappings = {}

    for key, loader_fn in loaders.items():
        path = discovered.get(key)
        if path is None:
            logger.warning("Dataset %s not found locally; skipping.", key)
            continue
        ds = loader_fn(path)
        loaded_objs[key] = ds.df
        q = compute_dataset_quality(key, ds.df, ds.file_size_bytes)
        d = analyze_within_dataset_duplicates(key, ds.df)
        merged = {**q, **d, "source_path": str(ds.source_path)}
        quality_rows.append(merged)
        label_mappings[key] = {
            "verified": ds.label_mapping_verified,
            "encoding": {"0": "FAKE", "1": "REAL"},
            "notes": ds.label_mapping_notes,
        }

    # Document Dataset D (not present locally and not binary fake-vs-real)
    label_mappings["fake_news_english_hf"] = {
        "verified": False,
        "included_in_binary_task": False,
        "notes": "Remote Parquet (fake-vs-satire); not downloaded and excluded from binary fake-vs-real.",
    }

    quality_df = pd.DataFrame(quality_rows)
    summary_cols = [
        "dataset",
        "source_path",
        "file_size_mb",
        "total_records",
        "fake_count",
        "real_count",
        "imbalance_ratio",
        "unique_normalized_texts",
        "duplicate_normalized_texts",
        "mean_word_length",
        "median_word_length",
    ]
    summary_df = quality_df[[c for c in summary_cols if c in quality_df.columns]]
    overlap_rows = analyze_cross_dataset_overlap(loaded_objs)
    overlap_df = pd.DataFrame(overlap_rows)

    summary_df.to_csv(reports_dir / "dataset_summary.csv", index=False)
    quality_df.to_csv(reports_dir / "dataset_quality_report.csv", index=False)
    overlap_df.to_csv(reports_dir / "dataset_overlap_report.csv", index=False)
    (reports_dir / "label_mapping.json").write_text(
        json.dumps(label_mappings, indent=2), encoding="utf-8"
    )

    charts = _save_charts(loaded_objs, quality_df, overlap_df, reports_dir / "charts")
    logger.info("Saved %d report files and %d charts to %s", 4, len(charts), reports_dir)


if __name__ == "__main__":
    run_audit()
