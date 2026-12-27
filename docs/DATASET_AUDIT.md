# FactoraAI — Dataset Audit & Selection Report

**Phase:** 2 — Dataset Audit and Selection  
**Audit Date:** 2026-12-27  
**Audit Script:** `scripts/audit_datasets.py`  
**Generated Artifacts:** `data/reports/dataset_summary.csv`, `data/reports/dataset_quality_report.csv`, `data/reports/dataset_overlap_report.csv`, `data/reports/label_mapping.json`, `data/reports/charts/*.png`

---

## 1. Executive Summary

Three local dataset archives in `d:\Factora\` were audited without modifying or duplicating the original files:
1. **Dataset A — Fake or Real News** (`d:\Factora\fake_or_real_news.csv.zip` → `fake_or_real_news.csv`, 6,335 rows)
2. **Dataset B — WELFake** (`d:\Factora\archive.zip` → `WELFake_Dataset.csv`, 72,134 rows)
3. **Dataset C — ISOT Fake and Real News** (`d:\Factora\News-_dataset.zip` → `Fake.csv` + `True.csv`, 44,898 rows)

**Dataset D** (`community-datasets/fake_news_english` on Hugging Face) is not present locally, was not downloaded, and is **excluded** because it is a fake-vs-satire dataset rather than binary fake-vs-real.

### Key Findings
- **WELFake Label Mapping (Empirically Verified):** In the `WELFake_Dataset.csv` file on disk, **`raw 0 = REAL` and `raw 1 = FAKE`** (mapped to internal `0 = FAKE`, `1 = REAL`). This was verified directly against `21,282` `(Reuters)` articles (`21,266` carry `raw 0`) and cross-dataset overlap (`0` label conflicts across all `44,695` shared unique articles once mapped `0 -> 1, 1 -> 0`).
- **100% Subset Overlap:** **100.0%** of `fake_or_real_news` (`6,058 / 6,058` unique texts) and **100.0%** of `isot_fake_true` (`38,637 / 38,637` unique texts) are already contained inside `welfake`. Neither can be merged with `welfake` or used as an independent external evaluation set when training on `welfake`.

---

## 2. Dataset Comparison & Quality Statistics

| Metric | Dataset A: `fake_or_real_news` | Dataset B: `welfake` | Dataset C: `isot_fake_true` |
|---|---|---|---|
| **Archive Path** | `d:\Factora\fake_or_real_news.csv.zip` | `d:\Factora\archive.zip` | `d:\Factora\News-_dataset.zip` |
| **Archive Size** | 11.46 MB | 92.14 MB | 41.11 MB |
| **Total Records** | 6,335 | 72,134 | 44,898 |
| **Columns** | `Unnamed: 0`, `title`, `text`, `label` | `Unnamed: 0`, `title`, `text`, `label` | `title`, `text`, `subject`, `date` |
| **FAKE (0) Count** | 3,164 (49.94%) | 37,106 (51.44%) | 23,481 (52.30%) |
| **REAL (1) Count** | 3,171 (50.06%) | 35,028 (48.56%) | 21,417 (47.70%) |
| **Imbalance Ratio** | 1.0022 | 1.0593 | 1.0964 |
| **Invalid Labels** | 0 | 0 | 0 |
| **Missing Titles / Texts (NaN)** | 0 / 0 | 558 / 39 | 0 / 0 |
| **Empty Texts (whitespace)** | 36 | 744 | 631 |
| **Exact Duplicate Rows** | 29 | 8,456 | 209 |
| **Dup. Norm. Headlines** | 97 | 9,335 | 6,173 |
| **Dup. Norm. Article Texts** | 241 | 8,650 | 5,630 |
| **Unique Norm. Articles** | 6,058 | 62,701 | 38,637 |
| **Word Length (min / mean / median / p95 / max)** | 0 / 776.3 / 597.0 / 2,023.6 / 20,891 | 0 / 540.55 / 398.0 / 1,415.0 / 24,234 | 0 / 405.28 / 362.0 / 904.0 / 8,135 |
| **Articles with `(Reuters)` Prefix** | 2 | 19,608 | 19,603 |

### Subject & Date Metadata (`isot_fake_true`)
- `date` is non-null for all `44,898` rows in `isot_fake_true` (absent in `fake_or_real_news` and `welfake`).
- `subject` in `isot_fake_true` is **disjoint by class**: `True.csv` contains only `politicsNews` (11,272) and `worldnews` (10,145), whereas `Fake.csv` contains `News` (9,050), `politics` (6,841), `left-news` (4,459), `Government News` (1,570), `US_News` (783), and `Middle-east` (778).

---

## 3. Label Mapping Verification

Internal standard encoding: **`0 = FAKE`**, **`1 = REAL`**.

| Dataset | Original Labels | Verified Mapping | Verification Basis |
|---|---|---|---|
| `fake_or_real_news` | `"FAKE"`, `"REAL"` | `"FAKE" -> 0`, `"REAL" -> 1` | Explicit string labels in CSV. |
| `welfake` | `0`, `1` | `0 -> 1 (REAL)`, `1 -> 0 (FAKE)` | Empirically verified: `21,266 / 21,282` `(Reuters)` articles carry `0`, and `0` label conflicts across `44,695` overlapping ISOT/McIntire articles. |
| `isot_fake_true` | `Fake.csv`, `True.csv` | `Fake.csv -> 0`, `True.csv -> 1` | File-origin structure (ISOT Research Lab, UVic). |
| `fake_news_english_hf` | Fake vs Satire | **Excluded** | Not binary fake-vs-real; not present locally. |

---

## 4. Cross-Dataset Overlap & Leakage Analysis

| Pair | Unique Texts A | Unique Texts B | Shared Norm. Texts | Overlap % of A | Overlap % of B | Shared Norm. Headlines | Label Conflicts |
|---|---|---|---|---|---|---|---|
| `fake_or_real_news` vs `welfake` | 6,058 | 62,701 | 6,058 | 100.00% | 9.66% | 6,238 | 0 |
| `fake_or_real_news` vs `isot_fake_true` | 6,058 | 38,637 | 0 | 0.00% | 0.00% | 14 | 0 |
| `welfake` vs `isot_fake_true` | 62,701 | 38,637 | 38,637 | 61.62% | 100.00% | 38,725 | 0 |

### Bias & Shortcut-Learning Risks
- **Publisher Prefix Shortcut:** `19,603` articles in `isot_fake_true` (and `19,608` in `welfake`) contain a `(Reuters)` dateline prefix, predominantly in REAL news. Models trained on raw text without stripping dateline/publisher prefixes may overfit to `"Reuters"`.
- **Duplicate Leakage:** `welfake` contains `8,650` duplicate normalized article texts (`8,456` exact duplicate rows). Deduplication **must** occur before train/validation/test splitting in Phase 3/4.

---

## 5. Provenance, Licensing & Suitability

| Dataset | Source & Provenance | Licence | Training Suitability | External Eval Suitability |
|---|---|---|---|---|
| `welfake` | Verma et al. (2021), *IEEE TCSS* / Zenodo `4561253` (merges Kaggle, McIntire, Reuters/ISOT, BuzzFeed) | CC BY 4.0 (Zenodo/academic; verify before commercial use) | **Primary candidate** after deduplication & dateline stripping | N/A (used for training/internal splits) |
| `fake_or_real_news` | George McIntire (`fake_real_news_dataset`) | Open/educational (no explicit SPDX file in archive) | Redundant with `welfake` (100% subset) | **Unsuitable** if training on `welfake` (100% overlap) |
| `isot_fake_true` | ISOT Research Lab, University of Victoria (Ahmed et al.) | CC BY-NC-SA 4.0 (typical Kaggle/UVic academic terms) | Redundant with `welfake` (100% subset); strong Reuters bias | **Unsuitable** if training on `welfake` (100% overlap) |
| `fake_news_english_hf` | Hugging Face `community-datasets/fake_news_english` | Unverified locally | **Excluded** (fake-vs-satire) | **Excluded** |

---

## 6. Dataset Selection Recommendation

1. **Primary Training Dataset:** **`welfake`** (`archive.zip` → `WELFake_Dataset.csv`). After removing `558` missing-title / `39` missing-text / `744` empty-text records and `8,650` duplicate normalized texts, it provides ~`62,000` unique, balanced articles (`51.4%` FAKE / `48.6%` REAL) to train and fairly compare BiLSTM, BERT, and Hybrid BERT-BiLSTM on identical splits.
2. **Secondary Training Dataset:** **None.** Merging `fake_or_real_news` or `isot_fake_true` into `welfake` would only re-introduce duplicates.
3. **Independent External Evaluation Dataset:** **None currently available locally without overlap.** Because both `fake_or_real_news` and `isot_fake_true` overlap `100%` with `welfake`, an uncontaminated external binary fake-vs-real dataset must be sourced separately if external generalization testing is required (or `welfake` source-stratified holdout must be used).
4. **Excluded Datasets:** `fake_or_real_news` (100% subset of `welfake`), `isot_fake_true` (100% subset of `welfake`), and `fake_news_english` (fake-vs-satire, not binary fake-vs-real).

---

## 7. Generated Visualizations

Saved under `data/reports/charts/`:
- `class_distribution.png`
- `article_length_distribution.png`
- `missing_values_distribution.png`
- `duplicate_distribution.png`
- `dataset_overlap_summary.png`
