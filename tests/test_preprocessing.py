"""Unit tests for Phase 3 preprocessing, deduplication, splitting, and DataLoaders."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from transformers import AutoTokenizer

from src.data import (
    BertNewsDataset,
    BiLSTMNewsDataset,
    BiLSTMVocabulary,
    HybridNewsDataset,
    TextCleaningConfig,
    build_canonical_text,
    clean_text,
    create_dataloader,
    deduplicate_and_quarantine,
    group_stratified_split,
    load_verified_label_mapping,
    make_bert_collate_fn,
    prepare_welfake_records,
    verify_split_leakage,
)


def test_load_verified_label_mapping(tmp_path: Path) -> None:
    p = tmp_path / "label_mapping.json"
    p.write_text(
        json.dumps({"welfake": {"verified": True}, "other": {"verified": False}}),
        encoding="utf-8",
    )
    assert load_verified_label_mapping(p, "welfake") == {0: 1, 1: 0}
    with pytest.raises(ValueError):
        load_verified_label_mapping(p, "other")


def test_text_cleaning_dateline_and_semantic_preservation() -> None:
    cfg = TextCleaningConfig()
    raw = (
        "WASHINGTON (Reuters) - The committee did <b>not</b> approve the $4.5M bill "
        "on Jan. 12, 2024; Reuters analysts noted the delay."
    )
    cleaned, flags = clean_text(raw, cfg, is_headline=False)
    assert flags["stripped_dateline"] is True
    assert flags["had_html"] is True
    assert not cleaned.startswith("WASHINGTON (Reuters)")
    # Mid-article mention, negation, numbers, dates, and punctuation preserved
    assert "Reuters analysts noted the delay." in cleaned
    assert "did not approve the $4.5M bill on Jan. 12, 2024;" in cleaned


def test_prepare_welfake_missing_values_and_label_inversion() -> None:
    df = pd.DataFrame(
        {
            "title": [None, "Valid Headline", "Empty Body Headline"],
            "text": [
                "NEW YORK (Reuters) - Usable body without headline.",
                "Another valid article body.",
                "   ",
            ],
            "label": [0, 1, 0],
        }
    )
    cleaned_df, stats = prepare_welfake_records(df, label_map={0: 1, 1: 0})
    assert stats.total_input_records == 3
    assert stats.dropped_missing_or_empty_text == 1
    assert stats.missing_headlines_kept == 1
    assert stats.datelines_stripped_count == 1
    assert len(cleaned_df) == 2
    # Raw 0 -> internal 1 (REAL), Raw 1 -> internal 0 (FAKE)
    assert cleaned_df["label"].tolist() == [1, 0]
    assert cleaned_df["original_label"].tolist() == [0, 1]


def test_deduplication_quarantine_and_group_split() -> None:
    rows = []
    # Two identical same-label articles -> 1 kept
    rows.append({"article_id": "a0", "cleaned_text": "Duplicate real story here.", "label": 1})
    rows.append({"article_id": "a1", "cleaned_text": "duplicate   real story here.", "label": 1})
    # Conflicting-label duplicate group -> both quarantined
    rows.append({"article_id": "a2", "cleaned_text": "Conflicting story body.", "label": 0})
    rows.append({"article_id": "a3", "cleaned_text": "conflicting story body.", "label": 1})
    # Distinct articles for splitting
    for i in range(4, 24):
        rows.append(
            {
                "article_id": f"a{i}",
                "cleaned_text": f"Unique article number {i} with distinct content {i * 17}.",
                "label": i % 2,
            }
        )
    df = pd.DataFrame(rows)
    dedup_df, removed_df, quarantined_df, stats = deduplicate_and_quarantine(df)
    assert stats["quarantined_conflict_records"] == 2
    assert stats["removed_same_label_duplicates"] == 1
    assert len(quarantined_df) == 2
    assert len(removed_df) == 1
    assert len(dedup_df) == 21

    tr, va, te = group_stratified_split(dedup_df, ratios=(0.70, 0.15, 0.15), seed=42)
    tr2, va2, te2 = group_stratified_split(dedup_df, ratios=(0.70, 0.15, 0.15), seed=42)
    assert tr["article_id"].tolist() == tr2["article_id"].tolist()

    leakage = verify_split_leakage(tr, va, te)
    assert leakage["zero_leakage_verified"] is True
    assert len(tr) + len(va) + len(te) == len(dedup_df)


def test_bilstm_vocab_training_only_and_dataloader() -> None:
    train_texts = ["hello world news", "hello fake news", "world report"]
    val_texts = ["unseen_val_token hello"]
    vocab = BiLSTMVocabulary(max_vocab_size=100, min_freq=2).fit(train_texts)
    assert "hello" in vocab.token_to_idx
    assert "unseen_val_token" not in vocab.token_to_idx

    ids, length = vocab.encode("hello unseen_val_token", max_seq_length=6)
    assert len(ids) == 6
    assert length == 2
    assert ids[1] == BiLSTMVocabulary.UNK_IDX
    assert ids[2:] == [BiLSTMVocabulary.PAD_IDX] * 4

    ds = BiLSTMNewsDataset(train_texts, [1, 0, 1], vocab=vocab, max_seq_length=6)
    dl = create_dataloader(ds, batch_size=2, shuffle=False)
    batch = next(iter(dl))
    assert batch["input_ids"].shape == (2, 6)
    assert batch["length"].shape == (2,)
    assert batch["label"].shape == (2,)


def test_bert_and_hybrid_dataloaders_consistency() -> None:
    tok_dir = Path(__file__).resolve().parents[1] / "artifacts" / "preprocessing" / "tokenizer"
    if not tok_dir.exists():
        pytest.skip("Saved BERT tokenizer not yet generated.")
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))

    canonical = build_canonical_text("Headline", "Body text with numbers 2024.")
    ds_bert = BertNewsDataset([canonical, "Second short article."], [1, 0])
    dl_bert = create_dataloader(
        ds_bert,
        batch_size=2,
        shuffle=False,
        collate_fn=make_bert_collate_fn(tokenizer, max_seq_length=32),
    )
    batch_b = next(iter(dl_bert))
    assert batch_b["input_ids"].shape[0] == 2
    assert batch_b["attention_mask"].shape == batch_b["input_ids"].shape
    assert batch_b["input_ids"][0, 0].item() == tokenizer.cls_token_id

    ds_hyb = HybridNewsDataset([canonical, "Second short article."], [1, 0])
    dl_hyb = create_dataloader(
        ds_hyb,
        batch_size=2,
        shuffle=False,
        collate_fn=make_bert_collate_fn(tokenizer, max_seq_length=32, include_lengths=True),
    )
    batch_h = next(iter(dl_hyb))
    assert "length" in batch_h
    assert torch.equal(batch_h["input_ids"], batch_b["input_ids"])
