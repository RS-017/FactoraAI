"""Standalone Bidirectional LSTM (BiLSTM) classification model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


@dataclass(frozen=True)
class BiLSTMConfig:
    """Configuration for the standalone BiLSTM classifier."""

    vocab_size: int = 30000
    embedding_dim: int = 128
    hidden_size: int = 128
    num_layers: int = 2
    bidirectional: bool = True
    dropout: float = 0.3
    num_classes: int = 2
    pad_idx: int = 0
    max_seq_length: int = 512

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BiLSTMClassifier(nn.Module):
    """Standalone BiLSTM with padding-aware packing and masked mean pooling."""

    def __init__(self, config: Optional[BiLSTMConfig] = None) -> None:
        super().__init__()
        self.config = config or BiLSTMConfig()
        c = self.config

        self.embedding = nn.Embedding(
            num_embeddings=c.vocab_size,
            embedding_dim=c.embedding_dim,
            padding_idx=c.pad_idx,
        )
        self.lstm = nn.LSTM(
            input_size=c.embedding_dim,
            hidden_size=c.hidden_size,
            num_layers=c.num_layers,
            batch_first=True,
            bidirectional=c.bidirectional,
            dropout=c.dropout if c.num_layers > 1 else 0.0,
        )
        rep_dim = c.hidden_size * (2 if c.bidirectional else 1)
        self.dropout = nn.Dropout(c.dropout)
        self.classifier = nn.Linear(rep_dim, c.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute binary classification logits ``[batch_size, num_classes]``."""
        batch_size, seq_len = input_ids.shape
        mask = (input_ids != self.config.pad_idx).float()

        if lengths is None:
            lengths = mask.sum(dim=1).long()
        lengths_clamped = lengths.clamp(min=1, max=seq_len)

        embedded = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(
            embedded,
            lengths_clamped.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=seq_len
        )

        # Mask-aware mean pooling so PAD tokens never affect the representation
        mask_expanded = mask.unsqueeze(-1)
        summed = (lstm_out * mask_expanded).sum(dim=1)
        denom = mask_expanded.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom

        logits = self.classifier(self.dropout(pooled))
        return logits
