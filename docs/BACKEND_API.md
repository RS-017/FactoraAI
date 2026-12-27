# FactoraAI — FastAPI Backend & PostgreSQL Integration

**Phase:** 6 — FastAPI Backend and PostgreSQL Integration  
**API Prefix:** `/api/v1`  
**Interactive Docs:** `/docs` (Swagger UI) & `/openapi.json`  
**Entry Point:** `src/api/main.py` (`backend/app/main.py` re-export shim)

---

## 1. Backend Architecture

FactoraAI uses a modular monolith layered architecture:
- **Routes (`src/api/routes/`):** `health.py`, `models.py`, `prediction.py`, `verification.py`, `analysis.py`, `history.py`, `statistics.py`.
- **Schemas (`src/api/schemas/`):** Pydantic v2 request validation (`MAX_ARTICLE_LENGTH`, non-blank strings, UUID validation, `max_claims` bounds) and structured response models.
- **Services (`src/services/`):**
  - `PredictionService`: Lazy single-model GPU loading with `asyncio.Semaphore(1)` and `asyncio.to_thread` offloading + optional Captum Layer Integrated Gradients.
  - `VerificationService`: Thread-offloaded `EvidenceVerificationPipeline` (`asyncio.Semaphore(2)`).
  - `AnalysisService`: Coordinates ML classification + verification, preserves partial results when optional providers fail, and persists records via `AnalysisRepository`.
- **Database (`src/database/`):** SQLAlchemy 2.x PostgreSQL connection pooling (`DatabaseManager`), relational ORM models, `AnalysisRepository`, and Alembic migrations (`alembic/`).

---

## 2. Relational Database Schema (PostgreSQL)

The standalone PostgreSQL DDL snapshot is located at `database/schema.sql` and is kept consistent with `src/database/models.py` and `alembic/versions/0001_initial_schema.py` (6 tables: `analyses`, `ml_predictions`, `claims`, `evidence`, `verification_summaries`, `model_metadata` with `UUID`, `JSONB`, `TIMESTAMPTZ`, `CHECK`, and `ON DELETE CASCADE`).

```mermaid
erDiagram
    analyses ||--o| ml_predictions : has
    analyses ||--o| verification_summaries : has
    analyses ||--o{ claims : contains
    claims ||--o{ evidence : references

    analyses {
        uuid analysis_id PK
        string headline
        text article_text
        string analysis_mode
        string selected_model
        string execution_status
        timestamptz created_at
        float total_duration_ms
    }
    ml_predictions {
        uuid prediction_id PK
        uuid analysis_id FK
        int predicted_class_id
        string predicted_label
        float fake_probability
        float real_probability
        boolean is_calibrated
        jsonb explainability_data
    }
    claims {
        uuid id PK
        string claim_id
        uuid analysis_id FK
        text original_claim_text
        string claim_verdict
        boolean has_conflicting_evidence
    }
    evidence {
        uuid id PK
        string evidence_id
        uuid claim_record_id FK
        string publisher
        string original_url
        text retrieved_passage
        string nli_relationship
        jsonb nli_scores
    }
    verification_summaries {
        uuid summary_id PK
        uuid analysis_id FK
        int supported_count
        int contradicted_count
        int insufficient_evidence_count
        string search_status
        string gemini_status
    }
    model_metadata {
        string model_id PK
        string architecture
        string model_version
        string training_status
        boolean checkpoint_available
        jsonb validation_metrics
    }
```

---

## 3. PostgreSQL Setup & Database Initialisation

1. Ensure PostgreSQL (`18.3`) is running on `localhost:5432` and create the `factoraai` database.
2. Set `DATABASE_URL=postgresql://username:password@localhost:5432/factoraai` in `.env` (never commit `.env`).
3. Choose **one** of the following initialisation methods on a fresh database (do not blindly run both):

**Option A — Alembic Migrations (Authoritative Versioning):**
```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
```

**Option B — Manual SQL Schema (`database/schema.sql`) + Alembic Stamp:**
```powershell
psql -U postgres -d factoraai -f database/schema.sql
.\.venv\Scripts\python.exe -m alembic stamp 0001_initial_schema
.\.venv\Scripts\python.exe -m alembic current
```

Offline DDL verification (`alembic upgrade head --sql`) has been verified; live PostgreSQL execution of `database/schema.sql` and `alembic upgrade head` is **pending** local PostgreSQL service startup.

---

## 4. Startup Command

Launch the FastAPI backend (single worker for safe GPU memory management):

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open Swagger UI at `http://127.0.0.1:8000/docs`.

---

## 5. API Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /api/v1/health` | Application, DB, model registry, search, and Gemini status |
| `GET /api/v1/ready` | Readiness based on ML model availability (`503` if none) |
| `GET /api/v1/models` | List `bilstm`, `bert`, `hybrid` with training status & metrics |
| `GET /api/v1/models/{model_id}` | Detailed metadata for a model (`404` if unknown) |
| `POST /api/v1/predict` | Run selected ML model (`503` if untrained, e.g. `bert`/`hybrid`) |
| `POST /api/v1/verify` | Run independent evidence verification (`not_configured` if no key) |
| `POST /api/v1/analyze` | Combined ML + verification (preserves partial results) |
| `GET /api/v1/history` | Paginated, filterable (`model`, `label`, `status`, `q`) history |
| `GET /api/v1/history/{analysis_id}` | Full analysis detail (`422` invalid UUID, `404` missing) |
| `DELETE /api/v1/history/{analysis_id}` | Cascade delete analysis record |
| `GET /api/v1/statistics` | Persisted application usage counts & average duration |

---

## 6. Security & Deployment Limitations

- **Local Single-User MVP:** Unauthenticated endpoints bound to `127.0.0.1` by default; **not** safe for public multi-user deployment without authentication and per-user isolation.
- **External Data Notice:** Submitted headlines/articles may be sent to configured external search (`SEARCH_PROVIDER`) or Gemini (`GEMINI_API_KEY`) APIs when enabled.
- **Error Handling:** Global exception handlers return structured JSON (`422`, `404`, `503`, `500`) without stack traces or secrets.

---

## 7. Test Results

Ran `.\.venv\Scripts\python.exe -m pytest tests/test_utils.py tests/test_data.py tests/test_preprocessing.py tests/test_models.py tests/test_verification.py tests/test_api.py -v`: **36 passed** in `12.26s`. (API DB tests use an isolated SQLite test DB; live PostgreSQL integration awaits PostgreSQL service startup.)
