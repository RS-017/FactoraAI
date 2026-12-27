"""Dataset loading, validation, deduplication, preprocessing, splitting, and PyTorch datasets."""

from src.data.data_validation import compute_dataset_quality, validate_schema
from src.data.dataset_loader import (
    LoadedDataset,
    discover_local_datasets,
    load_fake_or_real_news,
    load_isot_fake_true,
    load_welfake,
)
from src.data.dataset_split import group_stratified_split, verify_split_leakage
from src.data.deduplication import (
    analyze_cross_dataset_overlap,
    analyze_within_dataset_duplicates,
    deduplicate_and_quarantine,
    normalize_for_hashing,
    sha256_series,
)
from src.data.preprocessing import (
    BertPreprocessor,
    BiLSTMVocabulary,
    CleaningStats,
    TextCleaningConfig,
    build_canonical_text,
    clean_text,
    load_verified_label_mapping,
    prepare_welfake_records,
    tokenize_bilstm,
)
from src.data.torch_datasets import (
    BertNewsDataset,
    BiLSTMNewsDataset,
    HybridNewsDataset,
    create_dataloader,
    make_bert_collate_fn,
)

__all__ = [
    "BertNewsDataset",
    "BertPreprocessor",
    "BiLSTMNewsDataset",
    "BiLSTMVocabulary",
    "CleaningStats",
    "HybridNewsDataset",
    "LoadedDataset",
    "TextCleaningConfig",
    "analyze_cross_dataset_overlap",
    "analyze_within_dataset_duplicates",
    "build_canonical_text",
    "clean_text",
    "compute_dataset_quality",
    "create_dataloader",
    "deduplicate_and_quarantine",
    "discover_local_datasets",
    "group_stratified_split",
    "load_fake_or_real_news",
    "load_isot_fake_true",
    "load_verified_label_mapping",
    "load_welfake",
    "make_bert_collate_fn",
    "normalize_for_hashing",
    "prepare_welfake_records",
    "sha256_series",
    "tokenize_bilstm",
    "validate_schema",
    "verify_split_leakage",
]
