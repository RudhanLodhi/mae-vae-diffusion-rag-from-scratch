import json
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from part_b_vae.model import VAE, vae_loss
from utils.uhat import load_uhat_characters
from utils.config import UHAT_ROOT, RESULTS_DIR, CHKPNT_VAE


@torch.no_grad()
def evaluate_epoch(model, loader, device):
    """evaluate the VAE model on a given dataset

    Args:
        model (torch.nn.Module): trained VAE model
        loader (torch.utils.data.DataLoader): data loader for the dataset to evaluate
        device (torch.device): device to run the model on

    Returns:
        tuple: a tuple of (avg_loss, avg_recon, avg_kl) where avg_loss is the average total loss, avg_recon is the average reconstruction loss, and avg_kl is the average KL divergence
    """
    model.eval()
    tot_loss = tot_recon = tot_kl = 0.0
    n = 0
    for (x,) in loader:
        x = x.to(device)
        logits, mu, logvar = model(x)
        loss, recon, kl = vae_loss(x, logits, mu, logvar)
        bs = x.size(0)
        tot_loss += loss.item() * bs
        tot_recon += recon.item() * bs
        tot_kl += kl.item() * bs
        n += bs
    return tot_loss / n, tot_recon / n, tot_kl / n


def train_vae(uhat_root=UHAT_ROOT, ckpt_path=CHKPNT_VAE, results_dir=RESULTS_DIR, epochs=30, batch_size=128, lr=1e-3, seed=42):
    """train a VAE model on the UHAT dataset

    Args:
        uhat_root (Path): the directory containing the UHAT dataset
        ckpt_path (Path): the path to save the model checkpoints
        results_dir (Path): the directory to save the training results
        epochs (int): the number of epochs to train the model
        batch_size (int): the batch size for training
        lr (float): the learning rate for training
        seed (int): the random seed for reproducibility
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, _, names = load_uhat_characters(root=uhat_root, split="train")
    x_te, _, _ = load_uhat_characters(root=uhat_root, split="test", class_names=names)

    train_loader = DataLoader(TensorDataset(x_tr), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_te), batch_size=batch_size, shuffle=False)

    model = VAE(latent_dim=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"VAE | device={device} | params={n_params:,}")

    history = {"train_total": [], "train_recon": [], "train_kl": [],
        "test_total": [], "test_recon": [], "test_kl": []}

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = tr_recon = tr_kl = 0.0
        n = 0

        for (x,) in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            logits, mu, logvar = model(x)
            loss, recon, kl = vae_loss(x, logits, mu, logvar)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            tr_loss += loss.item() * bs
            tr_recon += recon.item() * bs
            tr_kl += kl.item() * bs
            n += bs

        tr_loss, tr_recon, tr_kl = tr_loss / n, tr_recon / n, tr_kl / n
        te_loss, te_recon, te_kl = evaluate_epoch(model, test_loader, device)

        history["train_total"].append(tr_loss)
        history["train_recon"].append(tr_recon)
        history["train_kl"].append(tr_kl)
        history["test_total"].append(te_loss)
        history["test_recon"].append(te_recon)
        history["test_kl"].append(te_kl)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train: {tr_loss:.2f} (recon {tr_recon:.2f}, kl {tr_kl:.2f}) | "
            f"Test: {te_loss:.2f} (recon {te_recon:.2f}, kl {te_kl:.2f})"
        )

    elapsed = time.time() - t0
    print(f"Finished in {elapsed:.1f}s")

    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "history": history}, ckpt_path)

    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)
    (res / "vae_history.json").write_text(json.dumps(history, indent=2))

    ep = range(1, epochs + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, title in zip(
        axes, ["total", "recon", "kl"], ["Negative ELBO", "Reconstruction (BCE)", "KL Divergence"]
    ):
        ax.plot(ep, history[f"train_{key}"], label="Train")
        ax.plot(ep, history[f"test_{key}"], label="Test")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Nats / image")
        ax.legend()
    fig.tight_layout()
    fig.savefig(res / "vae_loss.png", dpi=150)
    plt.close(fig)