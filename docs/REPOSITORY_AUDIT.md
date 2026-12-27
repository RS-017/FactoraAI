# FactoraAI — Repository Audit & Development Readiness Report

**Phase:** 0 — Repository Audit and Development Readiness  
**Audit Date:** 2026-12-27  
**Repository:** `https://github.com/RS-017/FactoraAI.git`  
**Local Path:** `d:\Factora\FactoraAI`  
**Git Branch / HEAD:** `main` @ `0ce7aa261026ff3aec42264c113681d461d6fec9` (`Added project structure`)  

---

## 1. Executive Summary

`FactoraAI` is currently at **scaffolding-only** status. The directory layout, configuration templates, documentation (`README.md`, `docs/PRD.md`, `docs/architecture.md`), and placeholder files are in place, but **no application, ML, data-pipeline, database, or test logic has been implemented**.

Phase 1 (project foundation and environment setup) can begin immediately once a dedicated Python virtual environment is created with CUDA-enabled PyTorch and the missing `requirements.txt` dependencies (`transformers`, `shap`, `captum`, `plotly`, `jupyter`) are installed.

---

## 2. Actual Repository Structure

```text
FactoraAI/
├── .env.example (449 B)
├── .gitignore (986 B)
├── README.md (2,336 B)
├── requirements.txt (304 B)
├── artifacts/
│   ├── checkpoints/.gitkeep
│   ├── models/.gitkeep
│   ├── reports/.gitkeep
│   └── tokenizers/.gitkeep
├── backend/
│   ├── .env (0 B)
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── api/__init__.py
│   │   ├── core/__init__.py
│   │   ├── database/__init__.py
│   │   ├── schemas/__init__.py
│   │   └── services/__init__.py
│   └── tests/__init__.py
├── config/
│   ├── config.yaml (467 B)
│   └── model_config.yaml (663 B)
├── data/
│   ├── external/.gitkeep
│   ├── interim/.gitkeep
│   ├── processed/.gitkeep
│   └── raw/.gitkeep
├── docs/
│   ├── PRD.md (12,582 B)
│   ├── architecture.md (18,996 B)
│   ├── implementation_log.md (2,573 B)
│   ├── task_completion.md (789 B)
│   └── task_remaining.md (574 B)
├── frontend/
│   ├── index.html (407 B)
│   ├── assets/.gitkeep
│   ├── css/.gitkeep
│   ├── js/.gitkeep
│   └── pages/.gitkeep
├── notebooks/
│   ├── dataset_analysis.ipynb (402 B)
│   └── model_analysis.ipynb (415 B)
├── scripts/
│   ├── audit_datasets.py
│   └── train_models.py
├── src/
│   ├── __init__.py
│   ├── data/ (__init__.py, data_validation.py, dataset_loader.py, dataset_split.py, deduplication.py, preprocessing.py)
│   ├── evaluation/ (__init__.py, compare_models.py, error_analysis.py, evaluate.py, metrics.py)
│   ├── explainability/ (__init__.py, integrated_gradients.py, shap_explainer.py)
│   ├── models/ (__init__.py, bert.py, bilstm.py, hybrid_bert_bilstm.py)
│   ├── training/ (__init__.py, train_bert.py, train_bilstm.py, train_hybrid.py, trainer.py)
│   └── utils/ (__init__.py, device.py, logging.py, reproducibility.py)
└── tests/
    ├── __init__.py
    ├── test_data.py
    ├── test_models.py
    └── test_preprocessing.py
```

---

## 3. Existing Implementation Status

- **Git Status (prior to Phase 0 audit docs):** Clean working tree on `main`, synced with `origin/main` at `0ce7aa2`.
- **Source (`src/`), Backend (`backend/`), Scripts (`scripts/`), Tests (`tests/`):** All 40 Python files (including `scripts/audit_datasets.py` and `scripts/train_models.py`) are 1-line docstring placeholders (26–84 bytes). Zero classes, functions, or tests are implemented.
- **Notebooks (`notebooks/`):** Both `dataset_analysis.ipynb` and `model_analysis.ipynb` contain only a single markdown placeholder cell.
- **Frontend (`frontend/`):** `index.html` is a 15-line placeholder; `assets/`, `css/`, `js/`, and `pages/` contain only `.gitkeep`.
- **Configuration:**
  - `config/config.yaml` and `config/model_config.yaml` contain initial project paths, label mapping (`fake: 0`, `real: 1`), and hyperparameters for `bert`, `bilstm`, and `hybrid_bert_bilstm`.
  - `.env.example` is present; root `.env` does not exist yet, and `backend/.env` is empty (`0 B`).

---

## 4. Environment & Dependency Status

| Component | Detected Status | Notes / Action Required |
|---|---|---|
| **Python** | `3.12.5` (global: `C:\Users\HP\AppData\Local\Programs\Python\Python312\python.exe`) | No `.venv` / `venv` exists in `d:\Factora` or `d:\Factora\FactoraAI`. |
| **PyTorch** | `2.15.0+cpu` (`cuda: False`, `device_count: 0`) | **Blocker for GPU training:** CPU-only wheel installed globally. Must install CUDA-enabled PyTorch in a project `.venv`. |
| **Installed `requirements.txt` deps** | `torch` (CPU), `numpy` (1.26.4), `pandas` (2.2.2), `scikit-learn` (1.4.2), `matplotlib` (3.10.8), `fastapi` (0.115.5), `uvicorn` (0.32.1), `pydantic` (2.12.5), `pydantic-settings` (2.13.1), `SQLAlchemy` (2.0.36), `psycopg2-binary` (2.9.10), `python-dotenv` (1.0.1), `PyYAML` (6.0.3), `pytest` (8.2.0), `httpx` (0.28.1) | Installed in global Python, not an isolated venv. |
| **Missing `requirements.txt` deps** | `transformers`, `shap`, `captum`, `plotly`, `jupyter` | Not installed in Python 3.12.5. |
| **Node.js / npm** | Node `v24.21.0`, npm `11.19.0` | Available if needed for frontend tooling. |
| **PostgreSQL** | `psql.exe` `18.3` (`C:\Program Files\PostgreSQL\18\bin\psql.exe`) | CLI present; database `factora_ai` and credentials in `.env` not yet configured. |

---

## 5. GPU Details

- **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU`
- **VRAM:** `6141 MiB` (~6 GB)
- **Driver Version:** `610.91` (CUDA UMD Version `13.3`)
- **Readiness:** Hardware is available and idle (`182 MiB / 6141 MiB` used), but PyTorch is currently CPU-only (`2.15.0+cpu`). With 6 GB VRAM, Phase 4–6 training should use mixed precision (`fp16`/AMP) and conservative batch sizes (e.g., 8–16 for `bert-base-uncased` at `max_seq_length: 256`).

---

## 6. Dataset Locations

`d:\Factora\FactoraAI\data\` (`raw/`, `interim/`, `processed/`, `external/`) currently contains **no dataset files** (only `.gitkeep`).

Three dataset archives exist in the parent directory `d:\Factora\`:

| Archive Path | Archive Size | Inner File(s) & Uncompressed Size |
|---|---|---|
| `d:\Factora\archive.zip` | 96,615,040 B (~92.1 MB) | `WELFake_Dataset.csv` (245,086,152 B / ~233.7 MB) |
| `d:\Factora\News-_dataset.zip` | 43,106,824 B (~41.1 MB) | `Fake.csv` (62,789,876 B / ~59.9 MB), `True.csv` (53,582,940 B / ~51.1 MB) |
| `d:\Factora\fake_or_real_news.csv.zip` | 12,016,425 B (~11.5 MB) | `fake_or_real_news.csv` (30,696,129 B / ~29.3 MB) |

> [!NOTE]
> `docs/architecture.md` references `news.csv`, `archive (6).zip`, and `fake_or_real_news.csv.zip`. On disk, `WELFake_Dataset.csv` is inside `archive.zip`, and `Fake.csv` / `True.csv` are inside `News-_dataset.zip`. None were moved or extracted during Phase 0.

---

## 7. Graphify Knowledge Graph Status

- **Repository:** `RS-017/FactoraAI` (`status: ready`, `queryable: true`)
- **Indexed Commit:** `0ce7aa261026ff3aec42264c113681d461d6fec9` (matches local `HEAD`)
- **Graph Stats:** `99` nodes, `58` edges, `44` communities (`format_version: 5`)
- **Verification:** `query_graph` confirmed Python scaffolding modules (`src/`, `backend/`, `tests/`) are represented as module/docstring nodes. On the Free plan, Graphify indexes `README.md` only for documentation; `docs/PRD.md`, `docs/architecture.md`, YAML configs, and uncommitted Phase 0 audit docs are not indexed in the remote graph.

---

## 8. Missing Requirements & Blockers

1. **No isolated Python virtual environment** (`.venv`) in `d:\Factora\FactoraAI`.
2. **CPU-only PyTorch (`2.15.0+cpu`)** — must be replaced with a CUDA-enabled PyTorch build inside `.venv` to use the RTX 4050 GPU.
3. **Missing Python packages:** `transformers`, `shap`, `captum`, `plotly`, `jupyter`.
4. **Datasets not placed in `data/raw/`:** Archives currently reside in `d:\Factora\`.
5. **Environment secrets not configured:** Root `.env` missing; `backend/.env` is `0 B`; PostgreSQL `factora_ai` database not yet verified/initialized.

---

## 9. Recommended Implementation Sequence

1. **Phase 1 — Foundation & Environment:** Create `.venv`, install CUDA PyTorch + `requirements.txt`, implement `src/utils/` (`device.py`, `logging.py`, `reproducibility.py`), configure `.env`, and verify GPU + DB connectivity.
2. **Phase 2 — Dataset Engineering:** Stage raw archives into `data/raw/`, implement `src/data/` (`dataset_loader.py`, `data_validation.py`, `deduplication.py`, `preprocessing.py`, `dataset_split.py`) and `scripts/audit_datasets.py`, plus `tests/test_data.py` and `tests/test_preprocessing.py`.
3. **Phase 3 — Exploratory Data Analysis:** Populate `notebooks/dataset_analysis.ipynb` and generate dataset quality reports in `artifacts/reports/`.
4. **Phases 4–6 — Model Implementation & Training:** Implement `bilstm.py`, `bert.py`, `hybrid_bert_bilstm.py`, `trainer.py`, and training pipelines (`tests/test_models.py` first).
5. **Phases 7–8 — Evaluation & Explainability:** Implement `src/evaluation/` and `src/explainability/` (`shap_explainer.py`, `integrated_gradients.py`).
6. **Phases 9–12 — Backend, Database, Frontend & Integration:** Implement FastAPI (`backend/app/`), PostgreSQL persistence, `frontend/`, and end-to-end tests.
