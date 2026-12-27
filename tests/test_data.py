"""Unit tests for Phase 2 dataset loading, validation, deduplication, and audit reporting."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from src.data import (
    analyze_cross_dataset_overlap,
    analyze_within_dataset_duplicates,
    compute_dataset_quality,
    load_fake_or_real_news,
    load_isot_fake_true,
    load_welfake,
    validate_schema,
)


def _make_zip(zip_path: Path, files: dict[str, pd.DataFrame]) -> Path:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for fname, df in files.items():
            zf.writestr(fname, df.to_csv(index=False))
    return zip_path


def test_dataset_loading_zip_fixtures(tmp_path: Path) -> None:
    mc_zip = _make_zip(
        tmp_path / "fake_or_real_news.csv.zip",
        {
            "fake_or_real_news.csv": pd.DataFrame(
                {
                    "Unnamed: 0": [0, 1],
                    "title": ["H1", "H2"],
                    "text": ["Fake body", "Real body"],
                    "label": ["FAKE", "REAL"],
                }
            )
        },
    )
    ds_a = load_fake_or_real_news(mc_zip)
    assert ds_a.df["normalized_label"].tolist() == [0, 1]
    assert ds_a.label_mapping_verified is True

    wf_zip = _make_zip(
        tmp_path / "archive.zip",
        {
            "WELFake_Dataset.csv": pd.DataFrame(
                {
                    "Unnamed: 0": [0, 1],
                    "title": ["W1", "W2"],
                    "text": ["Text 0 (Real)", "Text 1 (Fake)"],
                    "label": [0, 1],
                }
            )
        },
    )
    ds_b = load_welfake(wf_zip)
    assert ds_b.df["normalized_label"].tolist() == [1, 0]

    isot_zip = _make_zip(
        tmp_path / "News-_dataset.zip",
        {
            "Fake.csv": pd.DataFrame(
                {"title": ["F1"], "text": ["Fake news"], "subject": ["News"], "date": ["2017"]}
            ),
            "True.csv": pd.DataFrame(
                {"title": ["T1"], "text": ["WASHINGTON (Reuters) - Real"], "subject": ["politicsNews"], "date": ["2017"]}
            ),
        },
    )
    ds_c = load_isot_fake_true(isot_zip)
    assert ds_c.df["normalized_label"].tolist() == [0, 1]


def test_schema_missing_empty_and_label_validation() -> None:
    df = pd.DataFrame(
        {
            "title": ["Valid", None, "   ", "Another"],
            "text": ["One two three", "Four five", "   ", None],
            "normalized_label": [0, 1, 99, None],
        }
    )
    schema = validate_schema(df, required_columns=("title", "text", "normalized_label"))
    assert schema.is_valid is True

    bad_schema = validate_schema(df, required_columns=("title", "missing_col"))
    assert bad_schema.is_valid is False
    assert bad_schema.missing_columns == ("missing_col",)

    q = compute_dataset_quality("fixture", df, file_size_bytes=1024)
    assert q["total_records"] == 4
    assert q["missing_title"] == 1
    assert q["missing_text"] == 1
    assert q["empty_title_whitespace"] == 1
    assert q["empty_text_whitespace"] == 1
    assert q["invalid_labels"] == 2
    assert q["fake_count"] == 1
    assert q["real_count"] == 1


def test_within_and_cross_dataset_duplicates_and_conflicts() -> None:
    df_a = pd.DataFrame(
        {
            "title": ["Breaking News", "breaking   news", "Unique A"],
            "text": ["Same article body", "same  article   body", "Only in A"],
            "normalized_label": [0, 0, 1],
        }
    )
    dup_a = analyze_within_dataset_duplicates("A", df_a)
    assert dup_a["duplicate_normalized_headlines"] == 1
    assert dup_a["duplicate_normalized_texts"] == 1
    assert dup_a["unique_normalized_texts"] == 2

    df_b = pd.DataFrame(
        {
            "title": ["Breaking News", "Unique B"],
            "text": ["Same article body", "Only in B"],
            "normalized_label": [1, 1],  # Conflicting label on shared article!
        }
    )
    overlap = analyze_cross_dataset_overlap({"A": df_a, "B": df_b})
    assert len(overlap) == 1
    row = overlap[0]
    assert row["shared_normalized_texts"] == 1
    assert row["conflicting_label_articles"] == 1


def test_audit_reports_exist_and_are_valid() -> None:
    reports_dir = Path(__file__).resolve().parents[1] / "data" / "reports"
    summary_path = reports_dir / "dataset_summary.csv"
    quality_path = reports_dir / "dataset_quality_report.csv"
    overlap_path = reports_dir / "dataset_overlap_report.csv"
    label_path = reports_dir / "label_mapping.json"

    for p in (summary_path, quality_path, overlap_path, label_path):
        assert p.exists(), f"Missing generated report: {p}"

    summary = pd.read_csv(summary_path)
    assert set(summary["dataset"]) == {"fake_or_real_news", "welfake", "isot_fake_true"}

    labels = json.loads(label_path.read_text(encoding="utf-8"))
    assert labels["welfake"]["verified"] is True
    assert labels["fake_news_english_hf"]["included_in_binary_task"] is False
