"""Dataset loading utilities for CSV and ZIP-based news datasets."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("factora_ai.data.loader")


@dataclass(frozen=True)
class LoadedDataset:
    """Container for a loaded raw dataset and its file metadata."""

    name: str
    source_path: Path
    file_size_bytes: int
    df: pd.DataFrame
    label_mapping_verified: bool
    label_mapping_notes: str


def _read_csv_from_zip(zip_path: Path, inner_filename: str) -> pd.DataFrame:
    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset archive not found: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        if inner_filename not in zf.namelist():
            raise FileNotFoundError(
                f"{inner_filename!r} not found inside archive {zip_path}"
            )
        with zf.open(inner_filename) as handle:
            return pd.read_csv(handle, low_memory=False)


def load_fake_or_real_news(archive_path: str | Path) -> LoadedDataset:
    """Load Dataset A (George McIntire Fake or Real News) from ZIP or CSV."""
    path = Path(archive_path)
    if path.suffix.lower() == ".zip":
        df = _read_csv_from_zip(path, "fake_or_real_news.csv")
    else:
        df = pd.read_csv(path, low_memory=False)

    df = df.copy()
    if "label" in df.columns:
        raw_upper = df["label"].astype("string").str.strip().str.upper()
        df["normalized_label"] = raw_upper.map({"FAKE": 0, "REAL": 1})
    else:
        df["normalized_label"] = pd.Series(dtype="float64")

    logger.info("Loaded Fake or Real News: %d rows from %s", len(df), path)
    return LoadedDataset(
        name="fake_or_real_news",
        source_path=path,
        file_size_bytes=path.stat().st_size,
        df=df,
        label_mapping_verified=True,
        label_mapping_notes="Original string labels FAKE -> 0, REAL -> 1.",
    )


def load_welfake(archive_path: str | Path) -> LoadedDataset:
    """Load Dataset B (WELFake) from ZIP or CSV."""
    path = Path(archive_path)
    if path.suffix.lower() == ".zip":
        df = _read_csv_from_zip(path, "WELFake_Dataset.csv")
    else:
        df = pd.read_csv(path, low_memory=False)

    df = df.copy()
    if "label" in df.columns:
        numeric = pd.to_numeric(df["label"], errors="coerce")
        # Empirically verified on disk: 21,266/21,282 Reuters articles and 100% of
        # McIntire/ISOT REAL articles carry raw label 0, while FAKE articles carry raw label 1.
        # Map raw 0 -> 1 (REAL) and raw 1 -> 0 (FAKE) to match internal encoding (0=FAKE, 1=REAL).
        df["normalized_label"] = numeric.map({0: 1, 1: 0})
    else:
        df["normalized_label"] = pd.Series(dtype="float64")

    logger.info("Loaded WELFake: %d rows from %s", len(df), path)
    return LoadedDataset(
        name="welfake",
        source_path=path,
        file_size_bytes=path.stat().st_size,
        df=df,
        label_mapping_verified=True,
        label_mapping_notes=(
            "Empirically verified against ISOT/McIntire overlap & Reuters articles: "
            "raw 0 = REAL (mapped to 1), raw 1 = FAKE (mapped to 0)."
        ),
    )


def load_isot_fake_true(archive_path: str | Path) -> LoadedDataset:
    """Load Dataset C (ISOT Fake.csv + True.csv) from ZIP or directory."""
    path = Path(archive_path)
    if path.is_dir():
        fake_df = pd.read_csv(path / "Fake.csv", low_memory=False)
        true_df = pd.read_csv(path / "True.csv", low_memory=False)
    else:
        fake_df = _read_csv_from_zip(path, "Fake.csv")
        true_df = _read_csv_from_zip(path, "True.csv")

    fake_df = fake_df.copy()
    true_df = true_df.copy()
    fake_df["source_file"] = "Fake.csv"
    fake_df["normalized_label"] = 0
    true_df["source_file"] = "True.csv"
    true_df["normalized_label"] = 1

    df = pd.concat([fake_df, true_df], ignore_index=True)
    logger.info("Loaded ISOT Fake/True News: %d rows from %s", len(df), path)
    return LoadedDataset(
        name="isot_fake_true",
        source_path=path,
        file_size_bytes=path.stat().st_size if path.is_file() else 0,
        df=df,
        label_mapping_verified=True,
        label_mapping_notes="File-origin labels: Fake.csv -> 0 (FAKE), True.csv -> 1 (REAL).",
    )


def discover_local_datasets(search_dirs: list[Path]) -> dict[str, Optional[Path]]:
    """Locate expected dataset archives across candidate directories without downloading."""
    targets = {
        "fake_or_real_news": "fake_or_real_news.csv.zip",
        "welfake": "archive.zip",
        "isot_fake_true": "News-_dataset.zip",
    }
    found: dict[str, Optional[Path]] = {key: None for key in targets}
    for directory in search_dirs:
        if not directory.exists():
            continue
        for key, filename in targets.items():
            if found[key] is None:
                candidate = directory / filename
                if candidate.exists():
                    found[key] = candidate
    return found
