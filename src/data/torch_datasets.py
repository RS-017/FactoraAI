"""PyTorch Dataset and Windows-safe DataLoader factories for BERT, BiLSTM, and Hybrid."""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

from src.data.preprocessing import BiLSTMVocabulary


class BertNewsDataset(Dataset):
    """Dataset yielding raw canonical text and label for dynamic BERT tokenization."""

    def __init__(self, texts: Sequence[str], labels: Sequence[int]) -> None:
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have equal length.")
        self.texts = list(texts)
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {"text": self.texts[idx], "label": self.labels[idx]}


class HybridNewsDataset(BertNewsDataset):
    """Dataset for Hybrid BERT-BiLSTM (reuses BERT tokenization, masks, and lengths)."""


class BiLSTMNewsDataset(Dataset):
    """Dataset yielding padded integer token IDs, sequence lengths, and labels for BiLSTM."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        vocab: BiLSTMVocabulary,
        max_seq_length: int = 512,
        pre_encode: bool = False,
    ) -> None:
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have equal length.")
        self.texts = list(texts)
        self.labels = [int(y) for y in labels]
        self.vocab = vocab
        self.max_seq_length = max_seq_length
        self._encoded_ids: Optional[torch.Tensor] = None
        self._encoded_lengths: Optional[torch.Tensor] = None
        if pre_encode:
            all_ids = []
            all_lens = []
            for t in self.texts:
                ids, seq_len = self.vocab.encode(t, max_seq_length=self.max_seq_length)
                all_ids.append(ids)
                all_lens.append(seq_len)
            self._encoded_ids = torch.tensor(all_ids, dtype=torch.long)
            self._encoded_lengths = torch.tensor(all_lens, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self._encoded_ids is not None and self._encoded_lengths is not None:
            return {
                "input_ids": self._encoded_ids[idx],
                "length": self._encoded_lengths[idx],
                "label": torch.tensor(self.labels[idx], dtype=torch.long),
            }
        ids, seq_len = self.vocab.encode(self.texts[idx], max_seq_length=self.max_seq_length)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "length": torch.tensor(seq_len, dtype=torch.long),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def make_bert_collate_fn(
    tokenizer: PreTrainedTokenizerBase,
    max_seq_length: int = 256,
    include_lengths: bool = False,
) -> Callable[[list[dict[str, Any]]], dict[str, torch.Tensor]]:
    """Create a dynamic-padding collate function for BERT and Hybrid DataLoaders."""

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [item["text"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        encoded = tokenizer(
            texts,
            truncation=True,
            max_length=max_seq_length,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        out: dict[str, torch.Tensor] = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "label": labels,
        }
        if include_lengths:
            out["length"] = encoded["attention_mask"].sum(dim=1)
        return out

    return _collate


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    collate_fn: Optional[Callable[..., Any]] = None,
) -> DataLoader:
    """Create a reproducible, Windows-compatible PyTorch DataLoader."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        generator=generator if shuffle else None,
        pin_memory=torch.cuda.is_available(),
    )
