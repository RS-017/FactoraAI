# FactoraAI — Preprocessing & Feature Preparation Pipeline

**Phase:** 3 — Data Preprocessing and Feature Preparation  
**Pipeline Entry Point:** `scripts/preprocess_data.py`  
**Machine-Readable Report:** `data/reports/preprocessing_report.json`

---

## 1. Selected Dataset & Label Mapping

- **Primary Dataset:** `welfake` (`D:\Factora\archive.zip` → `WELFake_Dataset.csv`, `72,134` raw records).
- **Excluded Datasets:** `fake_or_real_news`, `isot_fake_true` (100% subsets of `welfake`), and `fake_news_english` (fake-vs-satire).
- **Verified Label Mapping (loaded from `data/reports/label_mapping.json`):**
  - Raw `0` → Internal `1` (`REAL`)
  - Raw `1` → Internal `0` (`FAKE`)
  - Original labels are preserved in `original_label` for auditability.
  - Empirical basis: `21,266 / 21,282` `(Reuters)` articles carry raw `0`, and `0` label conflicts occur against ISOT/McIntire once inverted.

---

## 2. Cleaning & Publisher Bias Mitigation

Conservative, semantic-preserving cleaning (`src/data/preprocessing.py`):
- HTML entity unescaping + tag stripping (`369` records cleaned), Unicode NFC normalization, control-character removal, and whitespace normalization.
- Preserves negation, numbers, dates, named entities, and meaningful punctuation.
- Drops records with missing/empty article body (`783` dropped), while **retaining** records with missing headlines if the body is usable (`558` kept).
- **Publisher / Dateline Prefix Mitigation:**
  - Clarifying Phase 2 counts: `19,608` matched strict `CITY (Reuters)` dateline patterns at line starts, whereas `21,282` matched any `(Reuters)` occurrence anywhere in raw text.
  - After Phase 3 start-anchored dateline stripping (`21,916` total datelines stripped across Reuters/AP/boilerplate prefixes):
    - `reuters_dateline_prefix_before`: `21,100` → `reuters_dateline_prefix_after`: **`0`**
    - `reuters_anywhere_before`: `21,290` → `reuters_anywhere_after`: **`192`** (legitimate mid-article mentions preserved)
  - **Limitation:** Removing dateline prefixes reduces explicit `"Reuters"` shortcut cues, but does **not** eliminate subtler stylistic or topic-level publisher bias.

---

## 3. Deduplication & Conflicting-Label Quarantine

Performed **before** splitting (`src/data/deduplication.py`):
- **Exact Normalized Text Hashing (SHA-256):**
  - Input retained records: `71,351`
  - Conflicting-label groups quarantined: `0` (`0` records)
  - Same-label duplicates removed (1 representative kept): `8,650`
  - Unique records retained: **`62,701`**
- **Scalable Near-Duplicate Grouping:** 64-bit weighted SimHash with 4-band LSH (Hamming distance $\le 3$) merged `4,175` links into `1,798` multi-member `duplicate_group_id` clusters so near-duplicates never cross splits.
- **Limitation:** SimHash LSH is approximate and skips candidate buckets $> 200$ items; different articles sharing a headline are intentionally preserved.

---

## 4. Canonical Feature Construction & Dataset Splits

Canonical input text (`build_canonical_text`): `"{headline}\n\n{cleaned_text}"` when headline is present, otherwise `"{cleaned_text}"`. No dataset IDs, publisher tags, or original labels are included in predictive text.

### Split Sizes & Class Distribution (70% / 15% / 15%, `seed=42`, Group-Stratified)

| Split | Total | FAKE (`0`) | REAL (`1`) |
|---|---|---|---|
| **Train** | `43,892` (70.00%) | `19,749` (44.99%) | `24,143` (55.01%) |
| **Validation** | `9,406` (15.00%) | `4,172` (44.35%) | `5,234` (55.65%) |
| **Test (Reserved)** | `9,403` (15.00%) | `4,162` (44.26%) | `5,241` (55.74%) |
| **Total** | **`62,701`** | **`28,083`** | **`34,618`** |

- **Leakage Verification:** `zero_leakage_verified = True` (`0` `article_id` overlap, `0` `duplicate_group_id` overlap, `0` `text_hash` overlap across all split pairs).
- **Source-Held-Out Note:** WELFake does not preserve reliable per-article publisher metadata, so a source-independent split is not claimed.

---

## 5. Model-Specific Preprocessing

### BERT & Hybrid BERT-BiLSTM (`bert-base-uncased`)
- Tokenizer saved to `artifacts/preprocessing/tokenizer/` (tokenizer files only; no model weights downloaded).
- Default `max_seq_length`: `256` (configurable `128`, `512`).
- Token length stats (`62,701` docs): min `3`, mean `719.05`, median `527.0`, p95 `1,824.0`, max `118,488`.
- Truncation rates: `90.45%` at `128`, **`80.64%` at `256`**, `51.98%` at `512`. Long articles lose tail context under `256`-token truncation; hierarchical/sliding-window strategies remain a future experiment.
- Hybrid BERT-BiLSTM reuses the exact same BERT tokenization, `attention_mask`, and sequence `length`.

### Standalone BiLSTM
- Word-level regex tokenization (no stemming or stopword removal), fitted **strictly on train split** (`43,892` docs).
- `max_vocab_size = 30,000` (including `<PAD>=0`, `<UNK>=1`), `min_freq = 2`, `max_seq_length = 512`.
- Train coverage: `98.21%` (`1.79%` OOV), truncation `47.13%`.
- Validation coverage: `98.12%` (`1.88%` OOV), truncation `46.57%`.

---

## 6. Generated Artifacts & Execution

- `data/processed/train.parquet`, `validation.parquet`, `test.parquet`
- `data/processed/split_manifest.json`, `preprocessing_metadata.json`
- `data/reports/preprocessing_report.json`
- `artifacts/preprocessing/bilstm_vocab.json`, `label_mapping.json`, `tokenizer/`

**Run Pipeline:**
```powershell
.\.venv\Scripts\python.exe scripts\preprocess_data.py
```

**Run Tests:**
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_utils.py tests\test_data.py tests\test_preprocessing.py -v
```
