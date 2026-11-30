"""Pretraining script for Part A: Masked Autoencoder on EuroSAT RGB satellite tiles."""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

from part_a_mae.model import MAE, mae_loss
from utils.config import CHKPNT_MAE, RESULTS_MAE_DIR
from utils.eurosat import load_eurosat_split


def train_mae(
    ckpt_path=CHKPNT_MAE,
    results_dir=RESULTS_MAE_DIR,
    epochs=100,
    batch_size=256,
    lr=5e-4,
    weight_decay=0.05,
    seed=42,
):
    """Pretrain the MAE on unlabelled EuroSAT training tiles and save checkpoints and loss plot.

    Args:
        ckpt_path (Path or str): Destination path for the pretrained MAE checkpoint.
        results_dir (Path or str): Directory for saving training history and loss curve.
        epochs (int): Number of pretraining epochs.
        batch_size (int): Mini-batch size.
        lr (float): AdamW learning rate.
        weight_decay (float): AdamW weight decay.
        seed (int): Random seed for reproducibility.

    Returns:
        tuple: (model, history) after pretraining.
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, _ = load_eurosat_split("train")
    train_loader = DataLoader(TensorDataset(x_tr), batch_size=batch_size, shuffle=True)

    model = MAE().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_params = sum(p.numel() for p in model.parameters())
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"MAE | device={device} ({gpu_name}) | params={n_params:,}")

    history = {"train_loss": []}
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n = 0

        for (x,) in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            pred, target, mask = model(x)
            loss = mae_loss(pred, target, mask)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            total_loss += loss.item() * bs
            n += bs

        avg_loss = total_loss / n
        history["train_loss"].append(avg_loss)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:03d}/{epochs} | Masked MSE Loss: {avg_loss:.6f}")

    elapsed = time.time() - t0
    print(f"MAE pretraining finished in {elapsed:.1f}s | Final loss: {history['train_loss'][-1]:.6f}")

    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "history": history,
            "n_params": n_params,
            "elapsed_sec": elapsed,
            "gpu": gpu_name,
        },
        ckpt_path,
    )

    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)
    summary = {
        "train_loss": history["train_loss"],
        "n_params": n_params,
        "final_loss": history["train_loss"][-1],
        "elapsed_sec": round(elapsed, 2),
        "gpu": gpu_name,
    }
    (res / "mae_history.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(range(1, epochs + 1), history["train_loss"], label="Train Masked MSE")
    ax.set_title("MAE Pretraining Loss (EuroSAT)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE on Masked Patches")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(res / "mae_loss.png", dpi=150)
    plt.close(fig)

    return model, history
