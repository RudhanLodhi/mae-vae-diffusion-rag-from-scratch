"""Few-label linear classifier trained on top of a frozen MAE encoder (Part A.3)."""

import json
from pathlib import Path

import torch
import torch.nn as nn

from part_a_mae.model import MAE
from utils.config import CHKPNT_MAE, CHKPNT_MAE_CLF, RESULTS_MAE_DIR
from utils.eurosat import CLASS_NAMES, few_label_indices, load_eurosat_split


@torch.no_grad()
def extract_features(mae, images, device, batch_size=256):
    """Extract 192-dimensional pooled encoder features for a tensor of images.

    Args:
        mae (MAE): Pretrained MAE model.
        images (torch.Tensor): RGB images of shape (N, 3, 64, 64).
        device (torch.device): Device to run inference on.
        batch_size (int): Batch size for feature extraction.

    Returns:
        torch.Tensor: Features of shape (N, 192) on CPU.
    """
    mae.eval()
    feats = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size].to(device)
        feats.append(mae.encode_all(batch).cpu())
    return torch.cat(feats, dim=0)


def train_classifier(
    mae_ckpt=CHKPNT_MAE,
    clf_ckpt=CHKPNT_MAE_CLF,
    results_dir=RESULTS_MAE_DIR,
    epochs=200,
    lr=1e-3,
    seed=42,
):
    """Freeze the pretrained MAE encoder and train a linear head on 160 labelled images.

    Args:
        mae_ckpt (Path or str): Path to the pretrained MAE checkpoint.
        clf_ckpt (Path or str): Destination path for the trained linear classifier checkpoint.
        results_dir (Path or str): Directory to save classifier training history.
        epochs (int): Number of full-batch training epochs (200).
        lr (float): AdamW learning rate (1e-3).
        seed (int): Random seed for classifier initialization.

    Returns:
        tuple: (clf, history) where clf is nn.Linear(192, 10).
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mae = MAE().to(device)
    ckpt = torch.load(mae_ckpt, map_location=device)
    mae.load_state_dict(ckpt["model_state"])
    mae.eval()
    for p in mae.parameters():
        p.requires_grad = False

    x_tr, y_tr = load_eurosat_split("train")
    idx = few_label_indices(y_tr, per_class=16, seed=42)
    x_few = x_tr[idx]
    y_few = y_tr[idx].to(device)

    feats_few = extract_features(mae, x_few, device).to(device)

    clf = nn.Linear(mae.enc_dim, len(CLASS_NAMES)).to(device)
    optimizer = torch.optim.AdamW(clf.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": []}

    # Full-batch training on all 160 images per epoch
    for epoch in range(1, epochs + 1):
        clf.train()
        optimizer.zero_grad()
        logits = clf(feats_few)
        loss = criterion(logits, y_few)
        loss.backward()
        optimizer.step()

        acc = (logits.argmax(dim=1) == y_few).float().mean().item()
        history["train_loss"].append(loss.item())
        history["train_acc"].append(acc)

        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            print(f"Clf Epoch {epoch:03d}/{epochs} | Loss: {loss.item():.4f} | Train Acc: {acc * 100:.2f}%")

    Path(clf_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"clf_state": clf.state_dict(), "history": history}, clf_ckpt)

    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)
    (res / "mae_clf_history.json").write_text(json.dumps(history, indent=2))

    return clf, history


@torch.no_grad()
def predict(mae, clf, images, device, batch_size=256):
    """Predict class indices for RGB images using a frozen MAE encoder and linear head.

    Args:
        mae (MAE): Pretrained MAE model.
        clf (nn.Linear): Trained linear classifier.
        images (torch.Tensor): RGB images of shape (N, 3, 64, 64).
        device (torch.device): Device to run inference on.
        batch_size (int): Batch size for feature extraction.

    Returns:
        torch.Tensor: Predicted class indices of shape (N,) on CPU.
    """
    clf.eval()
    feats = extract_features(mae, images, device, batch_size=batch_size).to(device)
    return clf(feats).argmax(dim=1).cpu()
