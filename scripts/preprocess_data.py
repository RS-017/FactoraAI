"""CLI entry point for the Phase 3 WELFake preprocessing and splitting pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (
    BertNewsDataset,
    BertPreprocessor,
    BiLSTMNewsDataset,
    BiLSTMVocabulary,
    HybridNewsDataset,
    TextCleaningConfig,
    create_dataloader,
    deduplicate_and_quarantine,
    discover_local_datasets,
    group_stratified_split,
    load_verified_label_mapping,
    load_welfake,
    make_bert_collate_fn,
    prepare_welfake_records,
    verify_split_leakage,
)
from src.utils import get_logger, get_paths, load_config, load_yaml_config, set_seed


def run_preprocessing() -> None:
    """Execute the full leakage-safe Phase 3 preprocessing pipeline on WELFake."""
    cfg = load_config()
    set_seed(cfg.random_seed, deterministic=False)
    paths = get_paths()
    logger = get_logger("factora_ai.preprocess", level=cfg.log_level)
    yaml_cfg = load_yaml_config(paths.config_dir / "config.yaml")
    pp_cfg = yaml_cfg.get("preprocessing", {})

    # 1. Locate WELFake archive without modifying it
    discovered = discover_local_datasets([paths.data_raw, paths.root.parent])
    welfake_path = discovered.get("welfake")
    if welfake_path is None:
        raise FileNotFoundError("WELFake archive.zip not found in data/raw or parent directory.")

    # 2. Load verified label mapping from Phase 2 report
    mapping_path = paths.root / pp_cfg.get("label_mapping_path", "data/reports/label_mapping.json")
    label_map = load_verified_label_mapping(mapping_path, dataset_key="welfake")

    # 3. Ingest and clean WELFake
    loaded = load_welfake(welfake_path)
    cleaning_cfg = TextCleaningConfig(
        strip_publisher_datelines=bool(pp_cfg.get("strip_reuters_dateline", True))
    )
    cleaned_df, cleaning_stats = prepare_welfake_records(
        loaded.df, label_map=label_map, cleaning_config=cleaning_cfg
    )

    # 4. Deduplicate, quarantine conflicting-label groups, and group near-duplicates
    dedup_df, removed_dups_df, quarantined_df, dedup_stats = deduplicate_and_quarantine(cleaned_df)
    logger.info("Deduplication stats: %s", dedup_stats)

    # 5. Group-stratified 70/15/15 split (seed=42)
    ratios_cfg = pp_cfg.get("split_ratios", {})
    ratios = (
        float(ratios_cfg.get("train", 0.70)),
        float(ratios_cfg.get("validation", 0.15)),
        float(ratios_cfg.get("test", 0.15)),
    )
    train_df, val_df, test_df = group_stratified_split(
        dedup_df, ratios=ratios, seed=cfg.random_seed
    )
    leakage_report = verify_split_leakage(train_df, val_df, test_df)
    if not leakage_report["zero_leakage_verified"]:
        raise RuntimeError(f"Split leakage detected: {leakage_report}")
    logger.info("Split leakage check passed: %s", leakage_report["splits"])

    # 6. Save Parquet splits & manifests
    processed_dir = paths.data_processed
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    val_df.to_parquet(processed_dir / "validation.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)

    prep_artifacts_dir = paths.artifact_dir / "preprocessing"
    prep_artifacts_dir.mkdir(parents=True, exist_ok=True)
    (prep_artifacts_dir / "label_mapping.json").write_text(
        json.dumps(
            {
                "dataset": "welfake",
                "raw_to_internal": {"0": 1, "1": 0},
                "internal_encoding": {"0": "FAKE", "1": "REAL"},
                "notes": loaded.label_mapping_notes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 7. BERT tokenizer (tokenizer files only, no model weights) & length/truncation audit
    bert_cfg = pp_cfg.get("bert", {})
    bert_name = bert_cfg.get("pretrained_model_name", "bert-base-uncased")
    bert_max_len = int(bert_cfg.get("max_seq_length", 256))
    bert_prep = BertPreprocessor(bert_name, max_seq_length=bert_max_len)
    tokenizer_dir = prep_artifacts_dir / "tokenizer"
    bert_prep.save_tokenizer(tokenizer_dir)
    bert_length_stats = bert_prep.measure_token_lengths(
        dedup_df["canonical_text"].tolist(), seq_lengths=(128, 256, 512)
    )
    logger.info("BERT token length stats: %s", bert_length_stats)

    # 8. BiLSTM vocabulary (fitted strictly on TRAIN split only)
    bilstm_cfg = pp_cfg.get("bilstm", {})
    bilstm_max_vocab = int(bilstm_cfg.get("max_vocab_size", 30000))
    bilstm_min_freq = int(bilstm_cfg.get("min_freq", 2))
    bilstm_max_len = int(bilstm_cfg.get("max_seq_length", 512))
    bilstm_vocab = BiLSTMVocabulary(
        max_vocab_size=bilstm_max_vocab,
        min_freq=bilstm_min_freq,
        lowercase=bool(bilstm_cfg.get("lowercase", True)),
    ).fit(train_df["canonical_text"].tolist())
    vocab_path = prep_artifacts_dir / "bilstm_vocab.json"
    bilstm_vocab.save(vocab_path)

    bilstm_train_cov = bilstm_vocab.measure_coverage(
        train_df["canonical_text"].tolist(), max_seq_length=bilstm_max_len
    )
    bilstm_val_cov = bilstm_vocab.measure_coverage(
        val_df["canonical_text"].tolist(), max_seq_length=bilstm_max_len
    )
    logger.info("BiLSTM train coverage: %s | val coverage: %s", bilstm_train_cov, bilstm_val_cov)

    # 9. DataLoader smoke tests on small batches
    bert_ds = BertNewsDataset(train_df["canonical_text"].iloc[:8].tolist(), train_df["label"].iloc[:8].tolist())
    bert_dl = create_dataloader(
        bert_ds,
        batch_size=4,
        shuffle=True,
        seed=cfg.random_seed,
        collate_fn=make_bert_collate_fn(bert_prep.tokenizer, max_seq_length=bert_max_len),
    )
    bert_batch = next(iter(bert_dl))

    hybrid_ds = HybridNewsDataset(train_df["canonical_text"].iloc[:8].tolist(), train_df["label"].iloc[:8].tolist())
    hybrid_dl = create_dataloader(
        hybrid_ds,
        batch_size=4,
        shuffle=False,
        collate_fn=make_bert_collate_fn(bert_prep.tokenizer, max_seq_length=bert_max_len, include_lengths=True),
    )
    hybrid_batch = next(iter(hybrid_dl))

    bilstm_ds = BiLSTMNewsDataset(
        train_df["canonical_text"].iloc[:8].tolist(),
        train_df["label"].iloc[:8].tolist(),
        vocab=bilstm_vocab,
        max_seq_length=bilstm_max_len,
    )
    bilstm_dl = create_dataloader(bilstm_ds, batch_size=4, shuffle=True, seed=cfg.random_seed)
    bilstm_batch = next(iter(bilstm_dl))

    smoke_test_results = {
        "bert_batch_shapes": {k: list(v.shape) for k, v in bert_batch.items()},
        "hybrid_batch_shapes": {k: list(v.shape) for k, v in hybrid_batch.items()},
        "bilstm_batch_shapes": {k: list(v.shape) for k, v in bilstm_batch.items()},
    }
    logger.info("DataLoader smoke test passed: %s", smoke_test_results)

    # 10. Save manifests & preprocessing report
    split_manifest = {
        "dataset": "welfake",
        "random_seed": cfg.random_seed,
        "ratios": {"train": ratios[0], "validation": ratios[1], "test": ratios[2]},
        "leakage_verification": leakage_report,
        "article_ids": {
            "train": train_df["article_id"].tolist(),
            "validation": val_df["article_id"].tolist(),
            "test": test_df["article_id"].tolist(),
        },
    }
    (processed_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )

    metadata = {
        "dataset": "welfake",
        "source_archive": str(welfake_path),
        "cleaning_stats": cleaning_stats.to_dict(),
        "dedup_stats": dedup_stats,
        "leakage_verification": leakage_report,
        "bert_preprocessing": {
            "tokenizer_name": bert_name,
            "default_max_seq_length": bert_max_len,
            "length_and_truncation": bert_length_stats,
        },
        "bilstm_preprocessing": {
            "max_vocab_size": bilstm_max_vocab,
            "min_freq": bilstm_min_freq,
            "max_seq_length": bilstm_max_len,
            "train_coverage": bilstm_train_cov,
            "val_coverage": bilstm_val_cov,
        },
        "dataloader_smoke_tests": smoke_test_results,
    }
    (processed_dir / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    reports_dir = paths.data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "preprocessing_report.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    logger.info("Phase 3 preprocessing complete.")


if __name__ == "__main__":
    run_preprocessing()
