"""Scalable SHA-256 deduplication and cross-dataset overlap/leakage analysis."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import pandas as pd

_WHITESPACE_RE = re.compile(r"\s+")
_REUTERS_PREFIX_RE = re.compile(r"^\s*[A-Z][A-Za-z\s.,/-]{1,40}\(Reuters\)\s*[-—–]?", re.MULTILINE)


def normalize_for_hashing(text: Any) -> str:
    """Lowercase and collapse whitespace for deterministic duplicate/overlap hashing."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = str(text).strip().lower()
    return _WHITESPACE_RE.sub(" ", cleaned)


def sha256_series(series: pd.Series, normalize: bool = True) -> pd.Series:
    """Compute SHA-256 hex digests for a pandas Series efficiently."""
    if normalize:
        values = series.map(normalize_for_hashing)
    else:
        values = series.fillna("").astype(str)
    return values.map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest() if s else "")


def analyze_within_dataset_duplicates(
    name: str,
    df: pd.DataFrame,
    text_col: str = "text",
    title_col: str = "title",
) -> dict[str, Any]:
    """Compute exact row duplicates, normalized headline duplicates, and article duplicates."""
    # Exclude synthetic index columns if present when checking exact row duplicates
    data_cols = [c for c in df.columns if c not in {"Unnamed: 0", "normalized_label", "source_file"}]
    exact_duplicate_rows = int(df.duplicated(subset=data_cols).sum()) if data_cols else 0

    title_hashes = sha256_series(df[title_col], normalize=True) if title_col in df.columns else pd.Series([], dtype=str)
    text_hashes = sha256_series(df[text_col], normalize=True) if text_col in df.columns else pd.Series([], dtype=str)

    non_empty_titles = title_hashes[title_hashes != ""]
    non_empty_texts = text_hashes[text_hashes != ""]

    dup_norm_headlines = int(non_empty_titles.duplicated().sum())
    dup_norm_texts = int(non_empty_texts.duplicated().sum())
    unique_norm_texts = int(non_empty_texts.nunique())

    reuters_prefix_count = 0
    if text_col in df.columns:
        reuters_prefix_count = int(
            df[text_col].fillna("").astype(str).str.contains(_REUTERS_PREFIX_RE, regex=True).sum()
        )

    return {
        "dataset": name,
        "exact_duplicate_rows": exact_duplicate_rows,
        "duplicate_normalized_headlines": dup_norm_headlines,
        "duplicate_normalized_texts": dup_norm_texts,
        "unique_normalized_texts": unique_norm_texts,
        "reuters_prefix_articles": reuters_prefix_count,
    }


def analyze_cross_dataset_overlap(
    datasets: dict[str, pd.DataFrame],
    text_col: str = "text",
    title_col: str = "title",
    label_col: str = "normalized_label",
) -> list[dict[str, Any]]:
    """Compute pairwise normalized article/headline overlap and label conflicts."""
    hashed: dict[str, dict[str, Any]] = {}
    for name, df in datasets.items():
        text_h = sha256_series(df[text_col], normalize=True)
        title_h = sha256_series(df[title_col], normalize=True)
        labels = df[label_col] if label_col in df.columns else pd.Series([None] * len(df))

        text_label_map: dict[str, set[int]] = {}
        for h, lbl in zip(text_h, labels):
            if h and pd.notna(lbl):
                text_label_map.setdefault(h, set()).add(int(lbl))

        hashed[name] = {
            "text_set": {h for h in text_h if h},
            "title_set": {h for h in title_h if h},
            "text_label_map": text_label_map,
        }

    names = list(datasets.keys())
    rows: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            shared_texts = hashed[a]["text_set"] & hashed[b]["text_set"]
            shared_titles = hashed[a]["title_set"] & hashed[b]["title_set"]

            conflicting_labels = 0
            for h in shared_texts:
                lbl_a = hashed[a]["text_label_map"].get(h, set())
                lbl_b = hashed[b]["text_label_map"].get(h, set())
                if lbl_a and lbl_b and lbl_a != lbl_b:
                    conflicting_labels += 1

            denom_a = len(hashed[a]["text_set"]) or 1
            denom_b = len(hashed[b]["text_set"]) or 1
            rows.append(
                {
                    "dataset_a": a,
                    "dataset_b": b,
                    "unique_texts_a": len(hashed[a]["text_set"]),
                    "unique_texts_b": len(hashed[b]["text_set"]),
                    "shared_normalized_texts": len(shared_texts),
                    "overlap_pct_of_a": round(100.0 * len(shared_texts) / denom_a, 2),
                    "overlap_pct_of_b": round(100.0 * len(shared_texts) / denom_b, 2),
                    "shared_normalized_headlines": len(shared_titles),
                    "conflicting_label_articles": conflicting_labels,
                }
            )
    return rows


def _simhash64(text: str) -> int:
    """Compute a deterministic 64-bit SimHash over unique weighted word tokens."""
    tokens = text.split()
    if not tokens:
        return 0
    from collections import Counter

    counts = Counter(tokens)
    v = [0] * 64
    for tok, weight in counts.items():
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "big")
        for bit in range(64):
            if (h >> bit) & 1:
                v[bit] += weight
            else:
                v[bit] -= weight
    out = 0
    for bit in range(64):
        if v[bit] > 0:
            out |= 1 << bit
    return out


def deduplicate_and_quarantine(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    label_col: str = "label",
    hamming_threshold: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Deduplicate exact normalized texts, quarantine label conflicts, and group near-duplicates.

    Returns ``(clean_dedup_df, removed_same_label_df, quarantined_conflict_df, stats)``.
    """
    work = df.copy()
    work["text_hash"] = sha256_series(work[text_col], normalize=True)

    # Identify conflicting-label exact-text groups
    label_counts = work.groupby("text_hash")[label_col].nunique()
    conflict_hashes = set(label_counts[label_counts > 1].index)

    quarantined_df = work[work["text_hash"].isin(conflict_hashes)].copy()
    non_conflict = work[~work["text_hash"].isin(conflict_hashes)].copy()

    dup_mask = non_conflict.duplicated(subset=["text_hash"], keep="first")
    removed_dups_df = non_conflict[dup_mask].copy()
    dedup_df = non_conflict[~dup_mask].reset_index(drop=True)

    # Assign scalable SimHash-LSH near-duplicate groups (4 bands x 16 bits)
    n = len(dedup_df)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    norm_texts = dedup_df[text_col].map(normalize_for_hashing).tolist()
    sigs = [_simhash64(t) for t in norm_texts]
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, sig in enumerate(sigs):
        if sig == 0:
            continue
        for band in range(4):
            key = (band, (sig >> (band * 16)) & 0xFFFF)
            buckets.setdefault(key, []).append(idx)

    near_dup_links = 0
    for members in buckets.values():
        if len(members) < 2 or len(members) > 200:
            continue
        for i in range(len(members)):
            a = members[i]
            sig_a = sigs[a]
            for j in range(i + 1, len(members)):
                b = members[j]
                if (sig_a ^ sigs[b]).bit_count() <= hamming_threshold:
                    if _find(a) != _find(b):
                        _union(a, b)
                        near_dup_links += 1

    roots = [_find(i) for i in range(n)]
    dedup_df["duplicate_group_id"] = [f"grp_{r:06d}" for r in roots]

    # Count groups with >1 member
    grp_sizes = pd.Series(roots).value_counts()
    multi_member_groups = int((grp_sizes > 1).sum())

    stats = {
        "input_records": int(len(df)),
        "conflicting_label_groups": int(len(conflict_hashes)),
        "quarantined_conflict_records": int(len(quarantined_df)),
        "removed_same_label_duplicates": int(len(removed_dups_df)),
        "retained_unique_records": int(len(dedup_df)),
        "near_duplicate_links_merged": int(near_dup_links),
        "near_duplicate_groups_gt1": multi_member_groups,
    }
    return dedup_df, removed_dups_df, quarantined_df, stats

