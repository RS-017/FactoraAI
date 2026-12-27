"""CLI entry point to evaluate a trained FactoraAI model on validation or test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import torch
from transformers import AutoTokenizer

from src.data import (
    BertNewsDataset,
    BiLSTMNewsDataset,
    BiLSTMVocabulary,
    HybridNewsDataset,
    create_dataloader,
    make_bert_collate_fn,
)
from src.evaluation import evaluate_model
from src.models import (
    BERTClassifier,
    BERTConfig,
    BiLSTMClassifier,
    BiLSTMConfig,
    HybridBERTBiLSTMClassifier,
    HybridBERTBiLSTMConfig,
    ModelRegistry,
)
from src.utils import get_paths, get_torch_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained FactoraAI checkpoint.")
    parser.add_argument("--model", choices=["bilstm", "bert", "hybrid"], required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    paths = get_paths()
    registry = ModelRegistry()
    entry = registry.get_entry(args.model)
    if not entry.checkpoint_available or entry.checkpoint_path is None:
        raise SystemExit(f"Model {args.model!r} has no trained checkpoint available.")

    device = get_torch_device("auto")
    ckpt = torch.load(entry.checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("model_config", {})

    df = pd.read_parquet(paths.data_processed / f"{args.split}.parquet")
    pp_dir = paths.artifact_dir / "preprocessing"

    if args.model == "bilstm":
        vocab = BiLSTMVocabulary.load(pp_dir / "bilstm_vocab.json")
        ds = BiLSTMNewsDataset(df["canonical_text"].tolist(), df["label"].tolist(), vocab, 512)
        dl = create_dataloader(ds, batch_size=32, shuffle=False)
        model: torch.nn.Module = BiLSTMClassifier(BiLSTMConfig(**cfg))
    else:
        tok = AutoTokenizer.from_pretrained(str(pp_dir / "tokenizer"))
        if args.model == "bert":
            ds = BertNewsDataset(df["canonical_text"].tolist(), df["label"].tolist())
            collate = make_bert_collate_fn(tok, max_seq_length=256, include_lengths=False)
            model = BERTClassifier(BERTConfig(**cfg))
        else:
            ds = HybridNewsDataset(df["canonical_text"].tolist(), df["label"].tolist())
            collate = make_bert_collate_fn(tok, max_seq_length=256, include_lengths=True)
            model = HybridBERTBiLSTMClassifier(HybridBERTBiLSTMConfig(**cfg))
        dl = create_dataloader(ds, batch_size=16, shuffle=False, collate_fn=collate)

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    res = evaluate_model(model, dl, device=device, use_amp=(device.type == "cuda"))
    print(json.dumps({"model": args.model, "split": args.split, "metrics": res["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
