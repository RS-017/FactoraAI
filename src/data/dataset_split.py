"""Leakage-aware, group-stratified dataset splitting and verification."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def group_stratified_split(
    df: pd.DataFrame,
    group_col: str = "duplicate_group_id",
    label_col: str = "label",
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into train/val/test while keeping duplicate groups intact and stratifying labels."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")
    if group_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"DataFrame must contain {group_col!r} and {label_col!r}.")

    rng = np.random.RandomState(seed)
    train_ratio, val_ratio, _ = ratios

    # Compute one row-size and majority label per unique duplicate_group_id
    # so a group is NEVER split across multiple label strata.
    group_stats = (
        df.groupby(group_col, sort=True)[label_col]
        .agg(size="size", majority_label=lambda s: int(s.mode().iloc[0]))
    )

    train_groups: list[Any] = []
    val_groups: list[Any] = []
    test_groups: list[Any] = []

    for lbl in sorted(group_stats["majority_label"].unique()):
        sub_stats = group_stats[group_stats["majority_label"] == lbl]
        groups = list(sub_stats.index)
        rng.shuffle(groups)

        total_rows = int(sub_stats["size"].sum())
        target_train = total_rows * train_ratio
        target_val = total_rows * val_ratio

        acc_train = 0
        acc_val = 0
        for grp in groups:
            sz = int(sub_stats.loc[grp, "size"])
            if acc_train < target_train:
                train_groups.append(grp)
                acc_train += sz
            elif acc_val < target_val:
                val_groups.append(grp)
                acc_val += sz
            else:
                test_groups.append(grp)

    train_set = set(train_groups)
    val_set = set(val_groups)
    test_set = set(test_groups)

    train_df = df[df[group_col].isin(train_set)].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df = df[df[group_col].isin(val_set)].sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    test_df = df[df[group_col].isin(test_set)].sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)
    return train_df, val_df, test_df


def verify_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id_col: str = "article_id",
    group_col: str = "duplicate_group_id",
    hash_col: str = "text_hash",
) -> dict[str, Any]:
    """Verify zero article_id, group_id, and text_hash overlap across splits."""
    def _overlap(col: str) -> dict[str, int]:
        if col not in train_df.columns:
            return {"train_val": 0, "train_test": 0, "val_test": 0}
        s_tr = set(train_df[col])
        s_va = set(val_df[col])
        s_te = set(test_df[col])
        return {
            "train_val": len(s_tr & s_va),
            "train_test": len(s_tr & s_te),
            "val_test": len(s_va & s_te),
        }

    id_ov = _overlap(id_col)
    grp_ov = _overlap(group_col)
    hash_ov = _overlap(hash_col)
    zero_leakage = (
        sum(id_ov.values()) == 0
        and sum(grp_ov.values()) == 0
        and sum(hash_ov.values()) == 0
    )

    def _dist(frame: pd.DataFrame) -> dict[str, int]:
        return {
            "total": int(len(frame)),
            "fake_0": int((frame["label"] == 0).sum()),
            "real_1": int((frame["label"] == 1).sum()),
        }

    return {
        "zero_leakage_verified": zero_leakage,
        "article_id_overlap": id_ov,
        "duplicate_group_overlap": grp_ov,
        "text_hash_overlap": hash_ov,
        "splits": {
            "train": _dist(train_df),
            "validation": _dist(val_df),
            "test": _dist(test_df),
        },
    }
