"""Dataset schema, label, missing-value, and length-distribution validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SchemaValidationResult:
    """Result of validating required columns on a dataset."""

    is_valid: bool
    missing_columns: tuple[str, ...]
    present_columns: tuple[str, ...]


def validate_schema(
    df: pd.DataFrame, required_columns: Sequence[str] = ("title", "text")
) -> SchemaValidationResult:
    """Verify that ``df`` contains all ``required_columns``."""
    present = tuple(str(col) for col in df.columns)
    missing = tuple(col for col in required_columns if col not in df.columns)
    return SchemaValidationResult(
        is_valid=(len(missing) == 0),
        missing_columns=missing,
        present_columns=present,
    )


def _count_empty_strings(series: pd.Series) -> int:
    non_null = series.dropna().astype(str).str.strip()
    return int((non_null == "").sum())


def compute_dataset_quality(
    name: str,
    df: pd.DataFrame,
    file_size_bytes: int,
    label_col: str = "normalized_label",
) -> dict[str, Any]:
    """Compute comprehensive quality, missing-value, label, and length metrics."""
    schema = validate_schema(df, required_columns=("title", "text", label_col))
    total_records = int(len(df))

    missing_title = int(df["title"].isna().sum()) if "title" in df.columns else total_records
    missing_text = int(df["text"].isna().sum()) if "text" in df.columns else total_records
    empty_title = _count_empty_strings(df["title"]) if "title" in df.columns else 0
    empty_text = _count_empty_strings(df["text"]) if "text" in df.columns else 0

    if label_col in df.columns:
        valid_mask = df[label_col].isin([0, 1])
        invalid_labels = int((~valid_mask).sum())
        fake_count = int((df[label_col] == 0).sum())
        real_count = int((df[label_col] == 1).sum())
    else:
        invalid_labels = total_records
        fake_count = 0
        real_count = 0

    valid_total = fake_count + real_count
    fake_ratio = round(fake_count / valid_total, 4) if valid_total > 0 else 0.0
    real_ratio = round(real_count / valid_total, 4) if valid_total > 0 else 0.0
    imbalance_ratio = (
        round(max(fake_count, real_count) / min(fake_count, real_count), 4)
        if min(fake_count, real_count) > 0
        else float("inf")
    )

    if "text" in df.columns and total_records > 0:
        word_counts = (
            df["text"].fillna("").astype(str).str.split().str.len().to_numpy(dtype=np.int64)
        )
        char_counts = df["text"].fillna("").astype(str).str.len().to_numpy(dtype=np.int64)
        min_words = int(word_counts.min())
        max_words = int(word_counts.max())
        mean_words = round(float(word_counts.mean()), 2)
        median_words = round(float(np.median(word_counts)), 2)
        p95_words = round(float(np.percentile(word_counts, 95)), 2)
        mean_chars = round(float(char_counts.mean()), 2)
    else:
        min_words = max_words = 0
        mean_words = median_words = p95_words = mean_chars = 0.0

    subject_summary = {}
    if "subject" in df.columns:
        subject_summary = {
            str(k): int(v) for k, v in df["subject"].fillna("MISSING").value_counts().items()
        }

    date_non_null = int(df["date"].notna().sum()) if "date" in df.columns else 0

    return {
        "dataset": name,
        "schema_valid": schema.is_valid,
        "file_size_mb": round(file_size_bytes / (1024 ** 2), 2),
        "total_records": total_records,
        "columns": list(df.columns),
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "missing_title": missing_title,
        "missing_text": missing_text,
        "empty_title_whitespace": empty_title,
        "empty_text_whitespace": empty_text,
        "total_null_cells": int(df.isna().sum().sum()),
        "invalid_labels": invalid_labels,
        "fake_count": fake_count,
        "real_count": real_count,
        "fake_ratio": fake_ratio,
        "real_ratio": real_ratio,
        "imbalance_ratio": imbalance_ratio,
        "min_word_length": min_words,
        "max_word_length": max_words,
        "mean_word_length": mean_words,
        "median_word_length": median_words,
        "p95_word_length": p95_words,
        "mean_char_length": mean_chars,
        "subject_distribution": subject_summary,
        "date_non_null_count": date_non_null,
    }
