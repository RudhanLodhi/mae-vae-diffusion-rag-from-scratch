"""Evaluation, reconstructions, confusion matrix, and correctness checks for Part A (MAE)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from part_a_mae.classifier import predict
from part_a_mae.model import MAE, mae_loss
from utils.config import CHKPNT_MAE, CHKPNT_MAE_CLF, RESULTS_MAE_DIR
from utils.eurosat import CLASS_NAMES, load_eurosat_split
from utils.viz import save_grid


def compute_confusion_matrix(y_true, y_pred, num_classes=10):
    """Compute a (num_classes, num_classes) confusion matrix without external libraries.

    Args:
        y_true (torch.Tensor): Ground-truth class indices of shape (N,).
        y_pred (torch.Tensor): Predicted class indices of shape (N,).
        num_classes (int): Number of classes.

    Returns:
        np.ndarray: Integer confusion matrix of shape (num_classes, num_classes)
            with true labels on rows and predicted labels on columns.
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm, class_names, save_path):
    """Save a formatted 10x10 confusion matrix heatmap to disk.

    Args:
        cm (np.ndarray): Confusion matrix of shape (C, C).
        class_names (list of str): Names for each class axis tick.
        save_path (Path or str): Destination image path.
    """
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("MAE Few-Label Classifier Confusion Matrix (EuroSAT Test)")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def check_mae_correctness(model=None, device=None):
    """Verify Section 3.6 MAE invariants: 48/64 patches masked and masked-only loss.

    Args:
        model (MAE, optional): Model instance to check; creates a fresh MAE if None.
        device (torch.device, optional): Device to run checks on.

    Returns:
        dict: Summary of correctness check values.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (model or MAE()).to(device)
    model.eval()

    dummy = torch.rand(16, 3, 64, 64, device=device)
    pred, target, mask = model(dummy)

    masked_per_img = mask.sum(dim=1)
    assert torch.all(masked_per_img == 48), f"Expected 48 masked patches, got {masked_per_img.tolist()}"

    base_loss = mae_loss(pred, target, mask).item()

    # Perturbing visible patches must not change the loss
    pred_vis_mod = pred.clone()
    pred_vis_mod[mask == 0] += 100.0
    vis_delta = abs(mae_loss(pred_vis_mod, target, mask).item() - base_loss)
    assert vis_delta == 0.0, f"Loss changed when modifying visible patches: delta={vis_delta}"

    # Perturbing masked patches must change the loss
    pred_mask_mod = pred.clone()
    pred_mask_mod[mask == 1] += 1.0
    mask_delta = abs(mae_loss(pred_mask_mod, target, mask).item() - base_loss)
    assert mask_delta > 0.0, "Loss did not change when modifying masked patches"

    result = {
        "masked_patches_per_image": int(masked_per_img[0].item()),
        "total_patches": int(mask.shape[1]),
        "visible_perturbation_loss_delta": vis_delta,
        "masked_perturbation_loss_delta": round(mask_delta, 6),
        "passed": True,
    }
    print(
        f"MAE correctness check PASSED | masked={result['masked_patches_per_image']}/{result['total_patches']} "
        f"| visible_delta={vis_delta:.1e} | masked_delta={mask_delta:.4f}"
    )
    return result


def eval_mae(mae_ckpt=CHKPNT_MAE, clf_ckpt=CHKPNT_MAE_CLF, results_dir=RESULTS_MAE_DIR, seed=42):
    """Evaluate pretrained MAE reconstructions and few-label classifier on EuroSAT test set.

    Args:
        mae_ckpt (Path or str): Path to the pretrained MAE checkpoint.
        clf_ckpt (Path or str): Path to the trained few-label classifier checkpoint.
        results_dir (Path or str): Directory to save figures and metrics JSON.
        seed (int): Random seed for reproducible test image selection and masking.

    Returns:
        dict: Evaluation metrics dictionary.
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)

    mae = MAE().to(device)
    mae_state = torch.load(mae_ckpt, map_location=device)
    mae.load_state_dict(mae_state["model_state"])
    mae.eval()

    check_res = check_mae_correctness(mae, device)

    x_te, y_te = load_eurosat_split("test")

    # Part A.2: 8 test images -> Row 1 masked input, Row 2 reconstruction, Row 3 original
    idx = torch.randperm(len(x_te))[:8]
    sample_imgs = x_te[idx].to(device)
    sample_labels = [CLASS_NAMES[i] for i in y_te[idx].tolist()]
    masked_imgs, recon_imgs, _ = mae.reconstruct(sample_imgs)

    grid_imgs = torch.cat([masked_imgs, recon_imgs, sample_imgs], dim=0)
    titles = (
        [f"Masked: {lbl}" for lbl in sample_labels]
        + [f"Recon: {lbl}" for lbl in sample_labels]
        + [f"Orig: {lbl}" for lbl in sample_labels]
    )
    save_grid(grid_imgs, res / "mae_reconstructions.png", nrow=8, titles=titles)

    # Part A.4: Evaluate few-label classifier on all 5.4k test images
    clf = nn.Linear(mae.enc_dim, len(CLASS_NAMES)).to(device)
    clf_state = torch.load(clf_ckpt, map_location=device)
    clf.load_state_dict(clf_state["clf_state"])
    clf.eval()

    preds = predict(mae, clf, x_te, device)
    test_acc = (preds == y_te).float().mean().item()
    cm = compute_confusion_matrix(y_te, preds, num_classes=len(CLASS_NAMES))
    per_class_acc = {
        CLASS_NAMES[i]: round(float(cm[i, i] / max(cm[i].sum(), 1)), 4)
        for i in range(len(CLASS_NAMES))
    }

    plot_confusion_matrix(cm, CLASS_NAMES, res / "mae_confusion_matrix.png")

    metrics = {
        "test_accuracy": round(test_acc, 4),
        "test_accuracy_pct": round(test_acc * 100.0, 2),
        "num_test_images": int(len(y_te)),
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": cm.tolist(),
        "correctness_check": check_res,
    }
    (res / "mae_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"MAE Few-Label Classifier Test Accuracy: {test_acc * 100:.2f}% ({int((preds == y_te).sum())}/{len(y_te)})")
    print("Saved MAE figures and metrics to", res)
    return metrics
