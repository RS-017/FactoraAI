# Remaining Tasks

## Blockers & Missing Prerequisites (For Upcoming Phases)

- **Environment Credentials:** `GEMINI_API_KEY` and `SEARCH_API_KEY` in `.env` are empty (optional unless external API features are enabled); `DATABASE_URL` in `.env` uses placeholder credentials (`username:password`).
- **PostgreSQL Service & Live SQL/Migration Validation:** Local PostgreSQL (`localhost:5432`) was unreachable (`TimeoutError`) during Phase 6; start PostgreSQL `18.3`, configure `DATABASE_URL` in `.env`, execute either `alembic upgrade head` or `psql -U postgres -d factoraai -f database/schema.sql` (+ `alembic stamp 0001_initial_schema`), and run live PostgreSQL integration tests.
- **Authentication & Public Deployment:** Current FastAPI backend is an unauthenticated local MVP (`127.0.0.1`); user authentication and per-user data isolation are required before any multi-user/public deployment.
- **Pending React + Vite Frontend (Phase 7):** Build the frontend UI consuming `/api/v1` endpoints.
- **Missing Live Verification Credentials:** `SEARCH_API_KEY`, `SEARCH_PROVIDER`, `GEMINI_API_KEY`, and `GEMINI_MODEL` in `.env` are currently empty; live Tavily/Brave search and live Gemini API calls remain unverified until keys are provided.
- **Live NLI Model Weight Download:** `NLIVerifier` (`cross-encoder/nli-deberta-v3-small`) is implemented with dynamic `id2label` resolution, but live inference with downloaded weights awaits the first live-search run.
- **Untrained Models & Pending Full Training:** Standalone BERT (est. `~97.61 min` for 3 epochs) and Hybrid BERT-BiLSTM (est. `~207.37 min` for 3 epochs) are implemented and benchmarked but not yet full-trained; marked `untrained` in `ModelRegistry`.
- **Pending Final Test Evaluation:** Reserved test set (`data/processed/test.parquet`, `9,403` rows) has not been evaluated yet; deferred until BERT and Hybrid training and checkpoint selection are finalized.
- **Long-Document & Hardware Constraints:** `bert-base-uncased` truncates `80.64%` of articles at `256` tokens on 6 GB RTX 4050 VRAM; hierarchical/long-context strategies remain future work.
- **Explainability & Calibration Scope:** Captum Integrated Gradients is verified on BiLSTM; BERT/Hybrid XAI validation awaits trained checkpoints. Temperature scaling is fitted for BiLSTM (`1.2528`), pending for BERT/Hybrid.
- **Remaining Publisher & External Eval Risks:** Stylistic publisher bias in WELFake and lack of an uncontaminated local external binary dataset remain open.
- **Evidence Verification, Backend & Frontend:** Pending Phases 5+ (FastAPI backend, PostgreSQL `18.3` setup, React/HTML frontend, evidence verification).
- **Graphify Remote Sync:** Graphify MCP permission was denied earlier; commit and push Phase 2–4 changes and sync Graphify.

## Upcoming Development Phases

1. **Phase 4 — BiLSTM Implementation:**
   - Implement `src/models/bilstm.py`, `src/training/trainer.py`, and `src/training/train_bilstm.py`.
2. **Phase 5 — BERT Implementation:**
   - Implement `src/models/bert.py` and `src/training/train_bert.py`.
3. **Phase 6 — Hybrid BERT-BiLSTM Implementation:**
   - Implement `src/models/hybrid_bert_bilstm.py`, `src/training/train_hybrid.py`, and `scripts/train_models.py`.
   - Implement `tests/test_models.py`.
4. **Phase 7 — Model Evaluation & Comparison:**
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
