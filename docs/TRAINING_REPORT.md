# FactoraAI — Training & Benchmark Report

**Phase:** 4 — Machine Learning Architectures, Training and Evaluation  
**Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), Python `3.12.5`, PyTorch `2.14.1+cu126`  
**Long-Document Limitation:** At `max_seq_length=256`, `bert-base-uncased` truncates **80.64%** of WELFake articles; at `max_seq_length=512`, BiLSTM truncates **47.13%** of training articles. Models do not process full long-form articles beyond these sequence limits.

---

## 1. Architecture Benchmarks (RTX 4050 GPU)

| Model | Total Params | Batch Size | Finite Loss | Peak GPU VRAM | Sec / Step | Est. Epoch (min) | Est. Full Run (min) | Status |
|---|---:|---:|---|---:|---:|---:|---:|---|
| **BiLSTM** | 4,499,970 | 32 | Yes (`0.6803`) | 243.02 MB | 0.2033 s | 4.64 min | ~46.45 min (10 ep) | **Trained (3 epochs)** |
| **BERT** | 109,483,778 | 4 | Yes (`0.6619`) | 2,125.40 MB | 0.1779 s | 32.54 min | ~97.61 min (3 ep) | **Pending full training** |
| **Hybrid BERT-BiLSTM** | 110,402,306 | 2 | Yes (`0.8530`) | 2,124.16 MB | 0.1890 s | 69.12 min | ~207.37 min (3 ep) | **Pending full training** |

- **Hybrid Gradient Propagation Check (Step 0):** `bert_grad_sum = 486,690,650.81`, `bilstm_grad_sum = 15,348,366.92`, `classifier_grad_sum = 886,780.44` — confirms joint end-to-end backpropagation through BERT, BiLSTM, and classifier.

---

## 2. Completed Training: Standalone BiLSTM (3 Epochs)

| Epoch | Train Loss | Val Loss | Val Accuracy | Val Macro F1 | Val FAKE Recall |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.3139 | 0.1967 | 0.9367 | 0.9353 | 0.8857 |
| 2 | 0.1183 | 0.0942 | 0.9682 | 0.9676 | 0.9415 |
| **3 (Best)** | **0.0650** | **0.0630** | **0.9785** | **0.9783** | **0.9770** |

### Validation Metrics Summary (Best Checkpoint, Positive Class = `FAKE (0)`, `N = 9,406`)
- **Accuracy:** `0.9785` | **Macro F1:** `0.9783` | **Weighted F1:** `0.9785`
- **FAKE (0):** Precision `0.9747`, Recall `0.9770`, F1 `0.9758`
- **REAL (1):** Precision `0.9816`, Recall `0.9797`, F1 `0.9807`
- **ROC-AUC (FAKE):** `0.9974` | **PR-AUC (FAKE):** `0.9966`
- **Confusion Matrix (`[[TN/TP...]]` rows=true `[0,1]`, cols=pred `[0,1]`):** `[[4076, 96], [106, 5128]]`
- **Mean / Median Batch Latency:** `41.164 ms` / `40.361 ms` (batch size 32)
- **Peak Eval GPU Memory:** `183.09 MB`
- **Temperature Scaling Calibration (Validation Logits):** `temperature = 1.2528`, `val_nll_before = 0.0630` → `val_nll_after = 0.0605`
- **Saved Artifacts:** `artifacts/models/bilstm/{best_checkpoint.pt, metadata.json, training_history.json}` and `artifacts/results/bilstm/{training_curves.png, confusion_matrix.png, roc_curve.png, pr_curve.png}`.

---

## 3. Pending Training & Test Evaluation

- **BERT (`bert-base-uncased`) & Hybrid BERT-BiLSTM:** Estimated ~97.6 min and ~207.4 min respectively on RTX 4050; deferred pending user approval. Marked `untrained` in `ModelRegistry` and `artifacts/results/comparison/model_comparison.csv`.
- **Reserved Test Set (`data/processed/test.parquet`, `9,403` rows):** Kept untouched and **pending** until all three models complete training and checkpoint selection is finalized.
