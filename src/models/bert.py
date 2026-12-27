"""Standalone fine-tuned BERT classification model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import AutoModel


@dataclass(frozen=True)
class BERTConfig:
    """Configuration for the standalone BERT classifier."""

    pretrained_model_name: str = "bert-base-uncased"
    dropout: float = 0.3
    num_classes: int = 2
    max_seq_length: int = 256
    gradient_checkpointing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BERTClassifier(nn.Module):
    """Standalone BERT encoder with CLS pooling and linear classification head."""

    def __init__(
        self,
        config: Optional[BERTConfig] = None,
        encoder: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.config = config or BERTConfig()
        self.encoder = (
            encoder
            if encoder is not None
            else AutoModel.from_pretrained(self.config.pretrained_model_name)
        )
        if self.config.gradient_checkpointing and hasattr(
            self.encoder, "gradient_checkpointing_enable"
        ):
            self.encoder.gradient_checkpointing_enable()

        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(self.config.dropout)
        self.classifier = nn.Linear(hidden_size, self.config.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute binary classification logits ``[batch_size, num_classes]``."""
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(cls_repr))
        return logits
