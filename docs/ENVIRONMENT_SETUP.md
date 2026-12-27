# FactoraAI — Environment Setup Guide

This guide documents the local Windows development environment for **FactoraAI**.

---

## 1. Prerequisites

- **Python:** `3.12.5` (64-bit)
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB / ~6 GB VRAM, Driver `610.91`, CUDA UMD `13.3`)
- **PostgreSQL:** PostgreSQL `18.3` (required for Phase 10+ prediction history persistence)
- **Node.js / npm:** Node `v24.21.0`, npm `11.19.0` (available for frontend tooling if needed)

---

## 2. Virtual Environment Setup

Create the project-local virtual environment inside the repository root:

```powershell
python -m venv .venv
```

### Activation Commands (Windows)

**PowerShell:**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Command Prompt (cmd.exe):**
```cmd
.venv\Scripts\activate.bat
```

Verify Python and pip resolve from `.venv`:
```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip --version
```

---

## 3. CUDA-Enabled PyTorch Installation

Install the official CUDA-enabled PyTorch build **before** installing `requirements.txt` so `pip` does not pull a CPU-only wheel:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```

> [!NOTE]
> A standalone NVIDIA CUDA Toolkit installation is not required because PyTorch's official `cu126` wheel bundles the required CUDA runtime libraries and uses the installed NVIDIA display driver (`610.91`).

### CUDA Verification

Run the following verification command inside `.venv`:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print('torch:', torch.__version__); print('cuda_available:', torch.cuda.is_available()); print('cuda_runtime:', torch.version.cuda); print('device:', torch.cuda.get_device_name(0)); print('vram_mb:', round(torch.cuda.get_device_properties(0).total_memory / 1024**2, 2)); x = torch.randn(2, 2, device='cuda'); print('cuda_tensor_sum:', (x @ x).sum().item())"
```

---

## 4. Requirements Installation

Install all project dependencies from `requirements.txt`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify core imports:
```powershell
.\.venv\Scripts\python.exe -c "import torch, transformers, tokenizers, sklearn, numpy, pandas, nltk, captum, shap, fastapi, uvicorn, pydantic, sqlalchemy, psycopg2, dotenv, yaml, pytest, httpx; print('All core imports succeeded')"
```

---

## 5. Environment Variable Configuration

`.env.example` is committed as a safe template. Local `.env` is ignored by Git (`.gitignore`).

```powershell
Copy-Item .env.example .env
```

| Variable | Required? | Default | Used By / Notes |
|---|---|---|---|
| `APP_ENV` | Optional | `development` | Core (`development`, `staging`, `production`, `test`) |
| `DEBUG` | Optional | `true` | Core / FastAPI debug mode |
| `LOG_LEVEL` | Optional | `INFO` | Logging (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `RANDOM_SEED` | Optional | `42` | Reproducibility utilities |
| `DEVICE` | Optional | `auto` | Device selection (`auto`, `cpu`, `cuda`) |
| `DATABASE_URL` | Required for Phase 10+ | — | PostgreSQL SQLAlchemy connection string |
| `GEMINI_API_KEY` | Optional | — | Optional external AI integration (never commit) |
| `SEARCH_API_KEY` | Optional | — | Optional external search integration (never commit) |
| `MODEL_DIR` | Optional | `artifacts/models` | Model artifact directory |
| `DATA_DIR` | Optional | `data` | Dataset root directory |
| `ARTIFACT_DIR` | Optional | `artifacts` | Artifacts root directory |
| `LOG_DIR` | Optional | `logs` | Log output directory |
| `OUTPUT_DIR` | Optional | `artifacts/reports` | Reports and evaluation output directory |

---

## 6. PostgreSQL Prerequisites (Phase 10+)

1. Ensure the PostgreSQL `18.3` Windows service is running.
2. Create the `factoraai` database and a dedicated user/password.
3. Set `DATABASE_URL=postgresql://<username>:<password>@localhost:5432/factoraai` in `.env` (and `backend/.env` if needed by backend tooling).
4. Never commit `.env` or paste credentials into logs or documentation.

---

## 7. Foundational Utility Modules (`src/utils/`)

- `config.py`: Loads `.env` and YAML configs (`config/config.yaml`, `config/model_config.yaml`), validates types/enums, enforces required variables on demand, and provides `to_safe_dict()` with secret redaction.
- `logger.py`: Configures `get_logger()` with consistent formatting, configurable levels, console/file handlers, and `SecretMaskingFilter` to redact credentials and API keys. (`logging.py` re-exports `logger.py` for compatibility.)
- `device.py`: Detects CUDA availability, GPU name, and VRAM via `get_device_info()` and `get_torch_device()`, falling back cleanly to CPU without silently claiming CUDA availability.
- `paths.py`: Resolves repository-relative paths (`data/`, `artifacts/`, `models/`, `logs/`, `reports/`) in a Windows-safe manner via `ProjectPaths`.
- `reproducibility.py`: Sets Python, NumPy, and PyTorch (CPU + CUDA) seeds via `set_seed()`, with optional deterministic cuDNN/algorithm settings (noting that strict determinism can reduce GPU throughput).

---

## 8. Running Tests

Run the Phase 1 utility test suite inside `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_utils.py -v
```

---

## 9. Troubleshooting

- **PowerShell script execution policy blocks `Activate.ps1`:** Run `.\.venv\Scripts\python.exe` directly, or enable user scripts with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- **`torch.cuda.is_available()` returns `False`:** Verify `nvidia-smi` succeeds and check `torch.__version__` does not end in `+cpu`. Reinstall using `--index-url https://download.pytorch.org/whl/cu126`.
- **Out-of-memory (OOM) on 6 GB RTX 4050:** Reduce batch size (e.g., `8` or `16`) and enable mixed precision (`torch.amp`) during Phase 4–6 training.
