"""Part A: Masked Autoencoder (MAE) on EuroSAT RGB satellite tiles."""

from part_a_mae.classifier import extract_features, predict, train_classifier
from part_a_mae.eval import check_mae_correctness, compute_confusion_matrix, eval_mae
from part_a_mae.model import MAE, mae_loss
from part_a_mae.train import train_mae

__all__ = [
    "MAE",
    "mae_loss",
    "train_mae",
    "extract_features",
    "train_classifier",
    "predict",
    "compute_confusion_matrix",
    "check_mae_correctness",
    "eval_mae",
]
