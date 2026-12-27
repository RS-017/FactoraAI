# Remaining Tasks

## Blockers & Missing Prerequisites (For Upcoming Phases)

- **Environment Credentials:** `GEMINI_API_KEY` and `SEARCH_API_KEY` in `.env` are empty (optional unless external API features are enabled); `DATABASE_URL` in `.env` uses placeholder credentials (`username:password`).
- **Database Setup (Phase 10+):** Verify PostgreSQL `18.3` service is running, create the `factoraai` database/user, and update `DATABASE_URL` in `.env` (and `backend/.env` if used).
- **Dataset Staging (Phase 2):** Move/copy dataset archives from `d:\Factora\` (`archive.zip`, `News-_dataset.zip`, `fake_or_real_news.csv.zip`) into `data/raw/` and reconcile filenames with `config/config.yaml`.
- **Graphify Remote Sync:** Commit and push Phase 0/Phase 1 changes to `origin/main` so Graphify indexes the new `src/utils/` and `tests/test_utils.py` modules.

## Upcoming Development Phases

1. **Phase 2 — Dataset Engineering:**
   - Stage datasets into `data/raw/` and reconcile filenames with `config/config.yaml`.
   - Implement `src/data/` (`dataset_loader.py`, `data_validation.py`, `deduplication.py`, `preprocessing.py`, `dataset_split.py`) and `scripts/audit_datasets.py`.
   - Implement `tests/test_data.py` and `tests/test_preprocessing.py`.
3. **Phase 3 — Exploratory Data Analysis:**
   - Populate `notebooks/dataset_analysis.ipynb` and save dataset quality reports to `artifacts/reports/`.
4. **Phase 4 — BiLSTM Implementation:**
   - Implement `src/models/bilstm.py`, `src/training/trainer.py`, and `src/training/train_bilstm.py`.
5. **Phase 5 — BERT Implementation:**
   - Implement `src/models/bert.py` and `src/training/train_bert.py`.
6. **Phase 6 — Hybrid BERT-BiLSTM Implementation:**
   - Implement `src/models/hybrid_bert_bilstm.py`, `src/training/train_hybrid.py`, and `scripts/train_models.py`.
   - Implement `tests/test_models.py`.
7. **Phase 7 — Model Evaluation & Comparison:**
   - Implement `src/evaluation/` (`metrics.py`, `evaluate.py`, `compare_models.py`, `error_analysis.py`) and `notebooks/model_analysis.ipynb`.
8. **Phase 8 — Explainable AI:**
   - Implement `src/explainability/shap_explainer.py` and `src/explainability/integrated_gradients.py`.
9. **Phase 9 — FastAPI Backend:**
   - Implement `backend/app/main.py`, `api/`, `core/`, `schemas/`, and `services/`.
10. **Phase 10 — PostgreSQL Integration:**
    - Implement `backend/app/database/` models, migrations/schema, and prediction history persistence.
11. **Phase 11 — Frontend Development:**
    - Build `frontend/index.html`, `pages/`, `css/`, and `js/` for interactive news analysis and explainability visualization.
12. **Phase 12 — Full System Integration & Testing:**
    - Implement `backend/tests/` and run end-to-end integration verification.
