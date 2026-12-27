# FactoraAI — Machine Learning Architectures & Training Reference

**Phase:** 4 — Machine Learning Architectures, Training and Evaluation  
**Primary Dataset:** WELFake (`62,701` unique cleaned articles: `43,892` train / `9,406` validation / `9,403` reserved test; `seed=42`; `0 = FAKE`, `1 = REAL`)

---

## 1. Model Architectures

### 1.1 Standalone BiLSTM (`src/models/bilstm.py`)
- **Parameters:** `4,499,970` (all trainable)
- **Flow:** `Input IDs [B, L]` → `Embedding(30000, 128, pad_idx=0)` → `pack_padded_sequence` → `2-layer BiLSTM(128, hidden=128/dir)` → `pad_packed_sequence` → `Mask-aware Mean Pooling [B, 256]` → `Dropout(0.3)` → `Linear(256, 2)`
- **Max Sequence Length:** `512` word tokens (`47.13%` train truncation).

### 1.2 Standalone BERT (`src/models/bert.py`)
- **Parameters:** `109,483,778` (all trainable; `bert-base-uncased` fine-tuned)
- **Flow:** `Input IDs [B, L] + Attention Mask [B, L]` → `BertModel` → `[CLS] Representation [B, 768]` → `Dropout(0.3)` → `Linear(768, 2)`
- **Max Sequence Length:** `256` subword tokens (`80.64%` truncation rate across WELFake; tail context beyond 256 tokens is not seen by BERT).

### 1.3 Jointly Trained Hybrid BERT-BiLSTM (`src/models/hybrid_bert_bilstm.py`)
- **Parameters:** `110,402,306` (all trainable; differential LRs: `2e-5` for BERT, `1e-4` for BiLSTM + classifier)
- **Flow:** `Input IDs [B, L] + Attention Mask [B, L]` → `BertModel` (`last_hidden_state [B, L, 768]`) → `pack_padded_sequence` (lengths from `attention_mask.sum(dim=1)`) → `1-layer BiLSTM(768, hidden=128/dir)` → `pad_packed_sequence [B, L, 256]` → `Mask-aware Mean Pooling [B, 256]` → `Dropout(0.3)` → `Linear(256, 2)`
- **Max Sequence Length:** `256` subword tokens (`80.64%` truncation rate).

---

## 2. Hardware Optimisation (RTX 4050 6 GB VRAM)

| Model | Physical Batch Size | Grad Accum | Effective BS | LR | AMP (`fp16`) | Peak GPU VRAM (Benchmark) |
|---|---:|---:|---:|---|---|---:|
| **BiLSTM** | 32 | 1 | 32 | `1e-3` | Yes | `243.02 MB` |
| **BERT** | 4 | 4 | 16 | `2e-5` | Yes | `2,125.40 MB` |
| **Hybrid** | 2 | 8 | 16 | `2e-5` (BERT) / `1e-4` (head) | Yes | `2,124.16 MB` |

---

## 3. Training, Evaluation, Calibration & Explainability

- **Training (`src/training/trainer.py`):** Cross-entropy loss, AdamW, linear warmup schedule, gradient clipping (`1.0`), AMP, early stopping (`patience=2`), best checkpoint selected by **validation macro F1**.
- **Evaluation (`src/evaluation/`):** Positive class explicitly set to **`FAKE (0)`** for sensitivity, ROC-AUC, and PR-AUC.
- **Calibration (`TemperatureScaler`):** Fitted strictly on validation logits; inference distinguishes `calibrated_temperature_scaling` from `uncalibrated_softmax`.
- **Registry & Inference (`src/models/registry.py`, `src/inference/predictor.py`):** Lazy single-model loading; untrained models raise `ModelUnavailableError`.
- **Explainability (`src/explainability/integrated_gradients.py`):** Captum `LayerIntegratedGradients` over embedding layers, filtering `<PAD>`, `[PAD]`, `[CLS]`, and `[SEP]`. Attributions represent token importance, not factual claim verification.

## 4. CLI Commands

```powershell
# Benchmark throughput & memory
.\.venv\Scripts\python.exe scripts\train_models.py --model bert --mode benchmark

# Train a model
.\.venv\Scripts\python.exe scripts\train_models.py --model bert --mode train
.\.venv\Scripts\python.exe scripts\train_models.py --model hybrid --mode train

# Evaluate & Compare
.\.venv\Scripts\python.exe scripts\evaluate_model.py --model bilstm --split validation
.\.venv\Scripts\python.exe scripts\compare_models.py

# Single-article inference
.\.venv\Scripts\python.exe scripts\predict_news.py --model bilstm --headline "..." --text "..."
```
