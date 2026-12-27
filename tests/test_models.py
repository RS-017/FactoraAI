"""Unit tests for BiLSTM, BERT, Hybrid, training, evaluation, registry, inference, and Captum XAI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig as HFBertConfig
from transformers import BertModel

from src.data import BiLSTMNewsDataset, BiLSTMVocabulary, create_dataloader
from src.evaluation import TemperatureScaler, compute_classification_metrics
from src.explainability import explain_with_integrated_gradients
from src.inference import ModelUnavailableError, NewsPredictor
from src.models import (
    BERTClassifier,
    BERTConfig,
    BiLSTMClassifier,
    BiLSTMConfig,
    HybridBERTBiLSTMClassifier,
    HybridBERTBiLSTMConfig,
    ModelRegistry,
)
from src.training import Trainer, TrainingConfig


def _tiny_bert_encoder() -> BertModel:
    cfg = HFBertConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    return BertModel(cfg)


def test_bilstm_forward_backward_and_padding_invariance() -> None:
    model = BiLSTMClassifier(
        BiLSTMConfig(vocab_size=50, embedding_dim=16, hidden_size=16, num_layers=2, max_seq_length=8)
    )
    model.eval()
    ids_short = torch.tensor([[2, 3, 4, 0, 0]], dtype=torch.long)
    ids_long_pad = torch.tensor([[2, 3, 4, 0, 0, 0, 0, 0]], dtype=torch.long)
    with torch.no_grad():
        out1 = model(ids_short, lengths=torch.tensor([3]))
        out2 = model(ids_long_pad, lengths=torch.tensor([3]))
    assert out1.shape == (1, 2)
    assert torch.allclose(out1, out2, atol=1e-5)

    model.train()
    logits = model(ids_short, lengths=torch.tensor([3]))
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0]))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_bert_forward_backward() -> None:
    model = BERTClassifier(
        BERTConfig(dropout=0.1, max_seq_length=16), encoder=_tiny_bert_encoder()
    )
    input_ids = torch.randint(1, 90, (2, 10))
    attention_mask = torch.ones((2, 10), dtype=torch.long)
    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    assert logits.shape == (2, 2)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())


def test_hybrid_joint_gradient_propagation() -> None:
    model = HybridBERTBiLSTMClassifier(
        HybridBERTBiLSTMConfig(bilstm_hidden_size=16, bilstm_layers=1, dropout=0.1, max_seq_length=16),
        encoder=_tiny_bert_encoder(),
    )
    input_ids = torch.randint(1, 90, (2, 10))
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])
    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    assert logits.shape == (2, 2)

    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
    loss.backward()

    bert_grad = sum(p.grad.abs().sum().item() for p in model.encoder.parameters() if p.grad is not None)
    lstm_grad = sum(p.grad.abs().sum().item() for p in model.bilstm.parameters() if p.grad is not None)
    cls_grad = sum(p.grad.abs().sum().item() for p in model.classifier.parameters() if p.grad is not None)
    assert bert_grad > 0.0
    assert lstm_grad > 0.0
    assert cls_grad > 0.0

    groups = model.get_optimizer_param_groups(bert_lr=2e-5, head_lr=1e-4)
    assert len(groups) == 2
    assert groups[0]["lr"] == 2e-5
    assert groups[1]["lr"] == 1e-4


def test_trainer_grad_accumulation_checkpoint_and_inference(tmp_path: Path) -> None:
    texts = ["fake hoax story", "fake rumor", "real news report", "real verified report"] * 2
    labels = [0, 0, 1, 1] * 2
    vocab = BiLSTMVocabulary(max_vocab_size=100, min_freq=1).fit(texts)
    vocab_path = tmp_path / "preprocessing" / "bilstm_vocab.json"
    vocab.save(vocab_path)

    ds = BiLSTMNewsDataset(texts, labels, vocab=vocab, max_seq_length=8)
    dl = create_dataloader(ds, batch_size=2, shuffle=False)

    model = BiLSTMClassifier(
        BiLSTMConfig(vocab_size=len(vocab), embedding_dim=16, hidden_size=16, num_layers=1, max_seq_length=8)
    )
    tcfg = TrainingConfig(
        model_name="bilstm",
        epochs=2,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=1e-3,
        use_amp=False,
    )
    out_dir = tmp_path / "models" / "bilstm"
    trainer = Trainer(model, tcfg, device=torch.device("cpu"), output_dir=out_dir)
    res = trainer.fit(dl, dl)

    assert (out_dir / "best_checkpoint.pt").exists()
    assert (out_dir / "metadata.json").exists()
    assert len(res["history"]) == 2

    # Registry & missing-checkpoint error
    reg = ModelRegistry(models_root=tmp_path / "models")
    assert reg.get_entry("bilstm").checkpoint_available is True
    assert reg.get_entry("bert").checkpoint_available is False

    predictor = NewsPredictor(
        models_root=tmp_path / "models",
        preprocessing_root=tmp_path / "preprocessing",
        device_preference="cpu",
    )
    pred = predictor.predict("Headline", "WASHINGTON (Reuters) - Real news report.", model_name="bilstm")
    assert pred.predicted_label in {"FAKE", "REAL"}
    assert pred.is_calibrated is False
    assert pred.probability_type == "uncalibrated_softmax"

    with pytest.raises(ModelUnavailableError):
        predictor.predict("Headline", "Some text", model_name="bert")


def test_metrics_positive_class_calibration_and_captum_xai() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    probs = np.array([[0.9, 0.1], [0.4, 0.6], [0.1, 0.9], [0.2, 0.8]])
    m = compute_classification_metrics(y_true, y_pred, probs)
    assert m["positive_class"] == "FAKE (0)"
    assert m["fake_recall"] == 0.5
    assert m["roc_auc_fake"] == 1.0

    scaler = TemperatureScaler()
    cal = scaler.fit(torch.tensor([[2.0, -1.0], [-1.0, 2.0]]), torch.tensor([0, 1]))
    assert "temperature" in cal

    # Captum Integrated Gradients on BiLSTM
    model = BiLSTMClassifier(BiLSTMConfig(vocab_size=20, embedding_dim=8, hidden_size=8, num_layers=1, max_seq_length=5))
    ids = torch.tensor([[2, 3, 4, 0, 0]], dtype=torch.long)
    tokens = ["fake", "news", "alert", "<PAD>", "<PAD>"]
    attrs = explain_with_integrated_gradients(
        model, ids, tokens, target_class=0, lengths=torch.tensor([3]), n_steps=5
    )
    assert len(attrs) == 3
    assert all(a["token"] != "<PAD>" for a in attrs)
