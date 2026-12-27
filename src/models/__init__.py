"""Deep learning model architectures and registry for fake news classification."""

from src.models.bert import BERTClassifier, BERTConfig
from src.models.bilstm import BiLSTMClassifier, BiLSTMConfig
from src.models.hybrid_bert_bilstm import (
    HybridBERTBiLSTMClassifier,
    HybridBERTBiLSTMConfig,
)
from src.models.registry import SUPPORTED_MODELS, ModelRegistry, ModelRegistryEntry

__all__ = [
    "BERTClassifier",
    "BERTConfig",
    "BiLSTMClassifier",
    "BiLSTMConfig",
    "HybridBERTBiLSTMClassifier",
    "HybridBERTBiLSTMConfig",
    "ModelRegistry",
    "ModelRegistryEntry",
    "SUPPORTED_MODELS",
]
