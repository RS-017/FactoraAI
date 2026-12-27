"""Model evaluation, metrics, calibration, and comparison utilities."""

from src.evaluation.compare_models import build_comparison_table
from src.evaluation.evaluate import evaluate_model, save_evaluation_plots
from src.evaluation.metrics import TemperatureScaler, compute_classification_metrics

__all__ = [
    "TemperatureScaler",
    "build_comparison_table",
    "compute_classification_metrics",
    "evaluate_model",
    "save_evaluation_plots",
]
