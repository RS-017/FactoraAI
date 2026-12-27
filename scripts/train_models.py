"""CLI entry point for smoke-testing, benchmarking, and training FactoraAI models."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from src.data import (
    BertNewsDataset,
    BiLSTMNewsDataset,
    BiLSTMVocabulary,
    HybridNewsDataset,
    create_dataloader,
    make_bert_collate_fn,
)
from src.evaluation import TemperatureScaler, save_evaluation_plots
from src.models import (
    BERTClassifier,
    BERTConfig,
    BiLSTMClassifier,
    BiLSTMConfig,
    HybridBERTBiLSTMClassifier,
    HybridBERTBiLSTMConfig,
)
from src.training import Trainer, TrainingConfig
from src.utils import get_logger, get_paths, get_torch_device, load_config, set_seed


def _build_loaders(model_name: str, batch_size: int, max_rows: int | None = None):
    paths = get_paths()
    train_df = pd.read_parquet(paths.data_processed / "train.parquet")
    val_df = pd.read_parquet(paths.data_processed / "validation.parquet")
    if max_rows is not None:
        train_df = train_df.iloc[:max_rows]
        val_df = val_df.iloc[:max_rows]

    pp_dir = paths.artifact_dir / "preprocessing"
    if model_name == "bilstm":
        vocab = BiLSTMVocabulary.load(pp_dir / "bilstm_vocab.json")
        use_pre_encode = max_rows is None
        train_ds = BiLSTMNewsDataset(train_df["canonical_text"].tolist(), train_df["label"].tolist(), vocab, 512, pre_encode=use_pre_encode)
        val_ds = BiLSTMNewsDataset(val_df["canonical_text"].tolist(), val_df["label"].tolist(), vocab, 512, pre_encode=use_pre_encode)
        train_dl = create_dataloader(train_ds, batch_size=batch_size, shuffle=True, seed=42)
        val_dl = create_dataloader(val_ds, batch_size=batch_size, shuffle=False)
        return train_dl, val_dl, {"vocab_size": len(vocab), "max_seq_length": 512}

    tokenizer = AutoTokenizer.from_pretrained(str(pp_dir / "tokenizer"))
    if model_name == "bert":
        train_ds = BertNewsDataset(train_df["canonical_text"].tolist(), train_df["label"].tolist())
        val_ds = BertNewsDataset(val_df["canonical_text"].tolist(), val_df["label"].tolist())
        collate = make_bert_collate_fn(tokenizer, max_seq_length=256, include_lengths=False)
    else:
        train_ds = HybridNewsDataset(train_df["canonical_text"].tolist(), train_df["label"].tolist())
        val_ds = HybridNewsDataset(val_df["canonical_text"].tolist(), val_df["label"].tolist())
        collate = make_bert_collate_fn(tokenizer, max_seq_length=256, include_lengths=True)

    train_dl = create_dataloader(train_ds, batch_size=batch_size, shuffle=True, seed=42, collate_fn=collate)
    val_dl = create_dataloader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    return train_dl, val_dl, {"tokenizer": "bert-base-uncased", "max_seq_length": 256}


def _build_model_and_cfg(model_name: str, pp_info: dict, gradient_checkpointing: bool = False):
    if model_name == "bilstm":
        model = BiLSTMClassifier(BiLSTMConfig(vocab_size=pp_info["vocab_size"], max_seq_length=512))
        tcfg = TrainingConfig(model_name="bilstm", epochs=10, batch_size=32, learning_rate=1e-3, early_stopping_patience=2)
    elif model_name == "bert":
        model = BERTClassifier(BERTConfig(max_seq_length=256, gradient_checkpointing=gradient_checkpointing))
        tcfg = TrainingConfig(model_name="bert", epochs=3, batch_size=4, gradient_accumulation_steps=4, learning_rate=2e-5)
    elif model_name == "hybrid":
        model = HybridBERTBiLSTMClassifier(HybridBERTBiLSTMConfig(max_seq_length=256, gradient_checkpointing=gradient_checkpointing))
        tcfg = TrainingConfig(model_name="hybrid", epochs=3, batch_size=2, gradient_accumulation_steps=8, learning_rate=2e-5, head_learning_rate=1e-4)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model, tcfg


def benchmark_model(model_name: str, num_steps: int = 8) -> dict:
    device = get_torch_device("auto")
    bs_map = {"bilstm": 32, "bert": 4, "hybrid": 2}
    epochs_map = {"bilstm": 10, "bert": 3, "hybrid": 3}
    bs = bs_map[model_name]

    train_dl, _, pp_info = _build_loaders(model_name, batch_size=bs, max_rows=bs * (num_steps + 2))
    model, tcfg = _build_model_and_cfg(model_name, pp_info)
    model.to(device)
    model.train()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg.learning_rate)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    grad_norms = {}
    last_loss = 0.0
    for step, batch in enumerate(train_dl):
        if step >= num_steps:
            break
        optimizer.zero_grad(set_to_none=True)
        labels = batch["label"].to(device)
        input_ids = batch["input_ids"].to(device)
        kwargs = {}
        if "attention_mask" in batch:
            kwargs["attention_mask"] = batch["attention_mask"].to(device)
        if "length" in batch:
            kwargs["lengths"] = batch["length"].to(device)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(input_ids=input_ids, **kwargs)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        last_loss = float(loss.item())

        if step == 0 and model_name == "hybrid":
            bert_grad = sum(p.grad.abs().sum().item() for p in model.encoder.parameters() if p.grad is not None)
            lstm_grad = sum(p.grad.abs().sum().item() for p in model.bilstm.parameters() if p.grad is not None)
            cls_grad = sum(p.grad.abs().sum().item() for p in model.classifier.parameters() if p.grad is not None)
            grad_norms = {"bert_grad_sum": round(bert_grad, 4), "bilstm_grad_sum": round(lstm_grad, 4), "classifier_grad_sum": round(cls_grad, 4)}

        scaler.step(optimizer)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0

    steps_per_epoch = 43892 // bs
    est_epoch_s = (elapsed / num_steps) * steps_per_epoch
    est_total_min = round((est_epoch_s * epochs_map[model_name]) / 60.0, 2)

    del model, optimizer, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "device": str(device),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "batch_size": bs,
        "finite_loss": torch.isfinite(torch.tensor(last_loss)).item(),
        "sample_loss": round(last_loss, 4),
        "peak_gpu_memory_mb": peak_mb,
        "sec_per_step": round(elapsed / num_steps, 4),
        "est_epoch_minutes": round(est_epoch_s / 60.0, 2),
        "est_full_training_minutes": est_total_min,
        "hybrid_grad_check": grad_norms,
    }


def train_full_model(model_name: str, epochs: int | None = None, gradient_checkpointing: bool = False) -> dict:
    cfg = load_config()
    set_seed(cfg.random_seed, deterministic=False)
    paths = get_paths()
    logger = get_logger(f"factora_ai.train.{model_name}", level=cfg.log_level)
    device = get_torch_device("auto")

    bs_map = {"bilstm": 32, "bert": 4, "hybrid": 2}
    train_dl, val_dl, pp_info = _build_loaders(model_name, batch_size=bs_map[model_name])
    model, tcfg = _build_model_and_cfg(model_name, pp_info, gradient_checkpointing=gradient_checkpointing)
    if epochs is not None:
        tcfg = TrainingConfig(**{**tcfg.to_dict(), "epochs": epochs})

    out_dir = paths.model_dir / model_name
    trainer = Trainer(model, tcfg, device=device, output_dir=out_dir, preprocessing_config=pp_info)
    result = trainer.fit(train_dl, val_dl)

    # Fit optional temperature scaling strictly on validation logits
    val_eval = result["best_val_eval"]
    scaler = TemperatureScaler()
    cal_info = scaler.fit(val_eval["logits"], torch.tensor(val_eval["y_true"], dtype=torch.long))
    meta_path = out_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["calibration"] = cal_info
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Save plots
    results_dir = paths.artifact_dir / "results" / model_name
    save_evaluation_plots(val_eval["y_true"], val_eval["probs"], result["history"], results_dir, model_name.upper())
    logger.info("Finished training %s | val_metrics=%s | calibration=%s", model_name, meta["validation_metrics"], cal_info)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark or train FactoraAI models.")
    parser.add_argument("--model", choices=["bilstm", "bert", "hybrid"], required=True)
    parser.add_argument("--mode", choices=["benchmark", "train"], default="benchmark")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()

    if args.mode == "benchmark":
        print(json.dumps(benchmark_model(args.model), indent=2))
    else:
        print(json.dumps(train_full_model(args.model, epochs=args.epochs, gradient_checkpointing=args.gradient_checkpointing), indent=2))
