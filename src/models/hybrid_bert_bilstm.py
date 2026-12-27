"""Jointly trained Hybrid BERT-BiLSTM architecture for fake news classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModel


@dataclass(frozen=True)
class HybridBERTBiLSTMConfig:
    """Configuration for the jointly trained Hybrid BERT-BiLSTM classifier."""

    pretrained_model_name: str = "bert-base-uncased"
    bilstm_hidden_size: int = 128
    bilstm_layers: int = 1
    dropout: float = 0.3
    num_classes: int = 2
    max_seq_length: int = 256
    gradient_checkpointing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HybridBERTBiLSTMClassifier(nn.Module):
    """Jointly trained BERT encoder feeding token embeddings into a BiLSTM head."""

    def __init__(
        self,
        config: Optional[HybridBERTBiLSTMConfig] = None,
        encoder: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.config = config or HybridBERTBiLSTMConfig()
        c = self.config

        self.encoder = (
            encoder
            if encoder is not None
            else AutoModel.from_pretrained(c.pretrained_model_name)
        )
        if c.gradient_checkpointing and hasattr(
            self.encoder, "gradient_checkpointing_enable"
        ):
            self.encoder.gradient_checkpointing_enable()

        bert_hidden_size = int(self.encoder.config.hidden_size)
        self.bilstm = nn.LSTM(
            input_size=bert_hidden_size,
            hidden_size=c.bilstm_hidden_size,
            num_layers=c.bilstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=c.dropout if c.bilstm_layers > 1 else 0.0,
        )
        rep_dim = c.bilstm_hidden_size * 2
        self.dropout = nn.Dropout(c.dropout)
        self.classifier = nn.Linear(rep_dim, c.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute binary classification logits ``[batch_size, num_classes]``."""
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()

        seq_len = input_ids.shape[1]
        if lengths is None:
            lengths = attention_mask.sum(dim=1)
        lengths_clamped = lengths.clamp(min=1, max=seq_len)

        encoder_outputs = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        )
        token_embeddings = encoder_outputs.last_hidden_state

        packed = pack_padded_sequence(
            token_embeddings,
            lengths_clamped.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.bilstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=seq_len
        )

        # Mask-aware mean pooling over non-padding tokens
        mask = attention_mask.float().unsqueeze(-1)
        summed = (lstm_out * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom

        logits = self.classifier(self.dropout(pooled))
        return logits

    def get_optimizer_param_groups(
        self,
        bert_lr: float = 2e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Return parameter groups with differential learning rates for BERT vs BiLSTM+head."""
        return [
            {
                "params": list(self.encoder.parameters()),
                "lr": bert_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": list(self.bilstm.parameters()) + list(self.classifier.parameters()),
                "lr": head_lr,
                "weight_decay": weight_decay,
            },
        ]
