"""Conservative text cleaning, canonical feature construction, and model tokenizers."""

from __future__ import annotations

import html
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.utils.logger import get_logger

logger = get_logger("factora_ai.data.preprocessing")

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# Clearly identifiable news-agency dateline / publisher boilerplate prefixes at start of text.
# Intentionally anchored to the start of the article so legitimate mid-text mentions are preserved.
_DATELINE_PREFIX_RES = (
    re.compile(
        r"^\s*(?:[A-Z][A-Za-z.\s,'/-]{1,45})?\(\s*Reuters(?:\s+Health)?\s*\)\s*[-—–:]?\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:[A-Z][A-Za-z.\s,'/-]{1,45})?\(\s*AP\s*\)\s*[-—–:]?\s*"
    ),
    re.compile(
        r"^\s*(?:21st\s+Century\s+Wire\s+says|Featured\s+image\s+via\s+[^\n.]+[.\n])\s*",
        re.IGNORECASE,
    ),
)

_REUTERS_START_RE = re.compile(
    r"^\s*(?:[A-Z][A-Za-z.\s,'/-]{1,45})?\(\s*Reuters(?:\s+Health)?\s*\)",
    re.IGNORECASE,
)
_REUTERS_ANY_RE = re.compile(r"\(\s*Reuters(?:\s+Health)?\s*\)", re.IGNORECASE)

_WORD_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class TextCleaningConfig:
    """Configurable text-cleaning options."""

    html_unescape: bool = True
    strip_html_tags: bool = True
    unicode_nfc: bool = True
    remove_control_chars: bool = True
    collapse_whitespace: bool = True
    strip_publisher_datelines: bool = True


@dataclass
class CleaningStats:
    """Record counts and publisher-pattern diagnostics from cleaning."""

    total_input_records: int = 0
    dropped_missing_or_empty_text: int = 0
    missing_headlines_kept: int = 0
    retained_records: int = 0
    html_cleaned_count: int = 0
    datelines_stripped_count: int = 0
    reuters_dateline_prefix_before: int = 0
    reuters_dateline_prefix_after: int = 0
    reuters_anywhere_before: int = 0
    reuters_anywhere_after: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def load_verified_label_mapping(
    mapping_path: str | Path, dataset_key: str = "welfake"
) -> dict[int, int]:
    """Load and validate the verified raw->internal label mapping from JSON."""
    path = Path(mapping_path)
    if not path.exists():
        raise FileNotFoundError(f"Label mapping file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if dataset_key not in payload:
        raise KeyError(f"Dataset {dataset_key!r} missing from {path}")
    entry = payload[dataset_key]
    if not entry.get("verified", False):
        raise ValueError(f"Label mapping for {dataset_key!r} is not verified in {path}")
    # Verified Phase 2 mapping for WELFake: raw 0 -> 1 (REAL), raw 1 -> 0 (FAKE)
    if dataset_key == "welfake":
        return {0: 1, 1: 0}
    return {0: 0, 1: 1}


def clean_text(
    text: Any,
    config: Optional[TextCleaningConfig] = None,
    is_headline: bool = False,
) -> tuple[str, dict[str, bool]]:
    """Apply conservative, semantic-preserving text cleaning."""
    cfg = config or TextCleaningConfig()
    flags = {"had_html": False, "stripped_dateline": False}

    if text is None or (isinstance(text, float) and pd.isna(text)):
        return "", flags

    value = str(text)
    if cfg.html_unescape:
        unescaped = html.unescape(value)
        if unescaped != value:
            flags["had_html"] = True
        value = unescaped

    if cfg.strip_html_tags:
        no_tags = _HTML_TAG_RE.sub(" ", value)
        if no_tags != value:
            flags["had_html"] = True
        value = no_tags

    if cfg.unicode_nfc:
        value = unicodedata.normalize("NFC", value)

    if cfg.remove_control_chars:
        value = _CONTROL_CHAR_RE.sub("", value)

    if cfg.strip_publisher_datelines and not is_headline:
        for pattern in _DATELINE_PREFIX_RES:
            updated = pattern.sub("", value, count=1)
            if updated != value:
                flags["stripped_dateline"] = True
                value = updated

    if cfg.collapse_whitespace:
        value = _WHITESPACE_RE.sub(" ", value)
        value = _MULTI_NEWLINE_RE.sub("\n\n", value)
        value = value.strip()

    return value, flags


def build_canonical_text(headline: str, cleaned_text: str) -> str:
    """Combine headline and cleaned article body consistently for training & inference."""
    h = (headline or "").strip()
    b = (cleaned_text or "").strip()
    if h and b:
        return f"{h}\n\n{b}"
    return b or h


def prepare_welfake_records(
    df: pd.DataFrame,
    label_map: dict[int, int],
    cleaning_config: Optional[TextCleaningConfig] = None,
    dataset_source: str = "welfake",
) -> tuple[pd.DataFrame, CleaningStats]:
    """Standardize labels, clean text, mitigate datelines, and build canonical features."""
    cfg = cleaning_config or TextCleaningConfig()
    stats = CleaningStats(total_input_records=len(df))

    required = {"title", "text", "label"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required WELFake columns: {sorted(missing_cols)}")

    numeric_labels = pd.to_numeric(df["label"], errors="coerce")
    valid_label_mask = numeric_labels.isin(list(label_map.keys()))
    if not valid_label_mask.all():
        invalid_count = int((~valid_label_mask).sum())
        raise ValueError(f"Found {invalid_count} invalid label(s) in WELFake dataset.")

    raw_texts_series = df["text"].fillna("").astype(str)
    stats.reuters_dateline_prefix_before = int(
        raw_texts_series.str.contains(_REUTERS_START_RE, regex=True).sum()
    )
    stats.reuters_anywhere_before = int(
        raw_texts_series.str.contains(_REUTERS_ANY_RE, regex=True).sum()
    )

    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(df.itertuples(index=False)):
        raw_title = getattr(row, "title", None)
        raw_text = getattr(row, "text", None)
        raw_label = int(getattr(row, "label"))

        cleaned_body, body_flags = clean_text(raw_text, cfg, is_headline=False)
        if not cleaned_body:
            stats.dropped_missing_or_empty_text += 1
            continue

        cleaned_title, title_flags = clean_text(raw_title, cfg, is_headline=True)
        if not cleaned_title:
            stats.missing_headlines_kept += 1

        if body_flags["had_html"] or title_flags["had_html"]:
            stats.html_cleaned_count += 1
        if body_flags["stripped_dateline"]:
            stats.datelines_stripped_count += 1

        canonical = build_canonical_text(cleaned_title, cleaned_body)
        rows.append(
            {
                "article_id": f"wf_{idx:06d}",
                "headline": cleaned_title,
                "cleaned_text": cleaned_body,
                "canonical_text": canonical,
                "label": int(label_map[raw_label]),
                "original_label": raw_label,
                "dataset_source": dataset_source,
            }
        )

    cleaned_df = pd.DataFrame(rows)
    stats.retained_records = len(cleaned_df)
    if not cleaned_df.empty:
        cleaned_series = cleaned_df["cleaned_text"].astype(str)
        stats.reuters_dateline_prefix_after = int(
            cleaned_series.str.contains(_REUTERS_START_RE, regex=True).sum()
        )
        stats.reuters_anywhere_after = int(
            cleaned_series.str.contains(_REUTERS_ANY_RE, regex=True).sum()
        )

    logger.info(
        "Cleaned %s: %d -> %d retained (%d empty/missing text dropped, %d datelines stripped)",
        dataset_source,
        stats.total_input_records,
        stats.retained_records,
        stats.dropped_missing_or_empty_text,
        stats.datelines_stripped_count,
    )
    return cleaned_df, stats


def tokenize_bilstm(text: str, lowercase: bool = True) -> list[str]:
    """Word-level tokenizer for BiLSTM (no stemming or stopword removal)."""
    if not text:
        return []
    prepared = text.lower() if lowercase else text
    return _WORD_TOKEN_RE.findall(prepared)


class BiLSTMVocabulary:
    """Training-only word vocabulary with PAD/UNK tokens and JSON persistence."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_IDX = 0
    UNK_IDX = 1

    def __init__(
        self,
        max_vocab_size: int = 30000,
        min_freq: int = 2,
        lowercase: bool = True,
    ) -> None:
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq
        self.lowercase = lowercase
        self.token_to_idx: dict[str, int] = {
            self.PAD_TOKEN: self.PAD_IDX,
            self.UNK_TOKEN: self.UNK_IDX,
        }
        self.idx_to_token: dict[int, str] = {
            self.PAD_IDX: self.PAD_TOKEN,
            self.UNK_IDX: self.UNK_TOKEN,
        }
        self.fitted = False

    def fit(self, texts: Iterable[str]) -> "BiLSTMVocabulary":
        """Fit vocabulary strictly on training texts."""
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize_bilstm(text, lowercase=self.lowercase))

        eligible = [
            (tok, freq) for tok, freq in counter.items() if freq >= self.min_freq
        ]
        eligible.sort(key=lambda item: (-item[1], item[0]))
        max_regular = max(0, self.max_vocab_size - 2)
        selected = eligible[:max_regular]

        self.token_to_idx = {
            self.PAD_TOKEN: self.PAD_IDX,
            self.UNK_TOKEN: self.UNK_IDX,
        }
        for idx, (tok, _) in enumerate(selected, start=2):
            self.token_to_idx[tok] = idx
        self.idx_to_token = {idx: tok for tok, idx in self.token_to_idx.items()}
        self.fitted = True
        return self

    def __len__(self) -> int:
        return len(self.token_to_idx)

    def encode(
        self, text: str, max_seq_length: int = 512
    ) -> tuple[list[int], int]:
        """Encode text into padded/truncated integer IDs and actual sequence length."""
        if not self.fitted:
            raise RuntimeError("BiLSTMVocabulary must be fitted before encoding.")
        tokens = tokenize_bilstm(text, lowercase=self.lowercase)
        truncated = tokens[:max_seq_length]
        seq_len = max(1, len(truncated))
        ids = [self.token_to_idx.get(tok, self.UNK_IDX) for tok in truncated]
        if len(ids) < max_seq_length:
            ids.extend([self.PAD_IDX] * (max_seq_length - len(ids)))
        return ids, seq_len

    def measure_coverage(
        self, texts: Iterable[str], max_seq_length: int = 512
    ) -> dict[str, float]:
        """Compute token coverage, OOV rate, and truncation rate on a corpus."""
        total_tokens = 0
        known_tokens = 0
        total_docs = 0
        truncated_docs = 0
        lengths: list[int] = []

        for text in texts:
            toks = tokenize_bilstm(text, lowercase=self.lowercase)
            n_toks = len(toks)
            lengths.append(n_toks)
            total_docs += 1
            if n_toks > max_seq_length:
                truncated_docs += 1
            total_tokens += n_toks
            known_tokens += sum(1 for t in toks if t in self.token_to_idx)

        arr = np.array(lengths, dtype=np.int64) if lengths else np.array([0])
        return {
            "vocab_size": len(self),
            "total_docs": total_docs,
            "total_tokens": total_tokens,
            "token_coverage_pct": round(100.0 * known_tokens / max(1, total_tokens), 2),
            "oov_rate_pct": round(100.0 * (total_tokens - known_tokens) / max(1, total_tokens), 2),
            "truncation_rate_pct": round(100.0 * truncated_docs / max(1, total_docs), 2),
            "mean_word_tokens": round(float(arr.mean()), 2),
            "median_word_tokens": round(float(np.median(arr)), 2),
            "p95_word_tokens": round(float(np.percentile(arr, 95)), 2),
            "max_word_tokens": int(arr.max()),
        }

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_vocab_size": self.max_vocab_size,
            "min_freq": self.min_freq,
            "lowercase": self.lowercase,
            "token_to_idx": self.token_to_idx,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "BiLSTMVocabulary":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = cls(
            max_vocab_size=int(payload["max_vocab_size"]),
            min_freq=int(payload["min_freq"]),
            lowercase=bool(payload["lowercase"]),
        )
        vocab.token_to_idx = {str(k): int(v) for k, v in payload["token_to_idx"].items()}
        vocab.idx_to_token = {v: k for k, v in vocab.token_to_idx.items()}
        vocab.fitted = True
        return vocab


class BertPreprocessor:
    """Wrapper around Hugging Face BERT tokenizer for BERT and Hybrid BERT-BiLSTM."""

    def __init__(
        self,
        pretrained_model_name_or_path: str | Path = "bert-base-uncased",
        max_seq_length: int = 256,
    ) -> None:
        self.pretrained_model_name_or_path = str(pretrained_model_name_or_path)
        self.max_seq_length = max_seq_length
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            self.pretrained_model_name_or_path
        )

    def save_tokenizer(self, output_dir: str | Path) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(str(out))
        return out

    def encode_batch(
        self,
        texts: list[str],
        max_seq_length: Optional[int] = None,
        padding: bool | str = True,
        return_tensors: Optional[str] = "pt",
    ) -> dict[str, Any]:
        """Tokenize a batch consistently for training and inference."""
        seq_len = max_seq_length or self.max_seq_length
        return dict(
            self.tokenizer(
                texts,
                truncation=True,
                max_length=seq_len,
                padding=padding,
                return_attention_mask=True,
                return_tensors=return_tensors,
            )
        )

    def measure_token_lengths(
        self,
        texts: Iterable[str],
        seq_lengths: tuple[int, ...] = (128, 256, 512),
        batch_size: int = 512,
    ) -> dict[str, Any]:
        """Measure subword token lengths and truncation rates across sequence limits."""
        lengths: list[int] = []
        batch: list[str] = []
        for text in texts:
            batch.append(text)
            if len(batch) >= batch_size:
                encoded = self.tokenizer(
                    batch, truncation=False, padding=False, add_special_tokens=True
                )
                lengths.extend(len(ids) for ids in encoded["input_ids"])
                batch.clear()
        if batch:
            encoded = self.tokenizer(
                batch, truncation=False, padding=False, add_special_tokens=True
            )
            lengths.extend(len(ids) for ids in encoded["input_ids"])

        arr = np.array(lengths, dtype=np.int64) if lengths else np.array([0])
        trunc_rates = {
            str(limit): round(100.0 * float((arr > limit).mean()), 2)
            for limit in seq_lengths
        }
        return {
            "total_docs": len(lengths),
            "min_tokens": int(arr.min()),
            "mean_tokens": round(float(arr.mean()), 2),
            "median_tokens": round(float(np.median(arr)), 2),
            "p95_tokens": round(float(np.percentile(arr, 95)), 2),
            "max_tokens": int(arr.max()),
            "truncation_rates_pct": trunc_rates,
        }
