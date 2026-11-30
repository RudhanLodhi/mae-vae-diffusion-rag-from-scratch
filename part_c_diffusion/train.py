import json
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from part_c_diffusion.model import Diffusion, diffusion_loss
from part_c_diffusion.schedule import DiffusionSchedule
from utils.uhat import load_uhat_characters
from utils.config import UHAT_ROOT, RESULTS_DIR, CHKPNT_DIFFUSION


@torch.no_grad()
def evaluate_epoch(model, schedule, loader, device):
    """evaluate the diffusion model on a given dataset

    Args:
        model (torch.nn.Module): diffusion U-Net model
        schedule (DiffusionSchedule): noise schedule for forward noising
        loader (torch.utils.data.DataLoader): data loader for the dataset to evaluate
        device (torch.device): device to run the model on

    Returns:
        float: average MSE noise prediction loss over the dataset
    """
    model.eval()
    tot_loss = 0.0
    n = 0
    for x, y in loader:
        x = (x.to(device) * 2.0) - 1.0
        y = y.to(device, dtype=torch.long)
        t = torch.randint(0, schedule.T, (x.size(0),), device=device, dtype=torch.long)

        x_t, noise = schedule.q_sample(x, t)
        eps_pred = model(x_t, t, y)
        loss = diffusion_loss(eps_pred, noise)

        bs = x.size(0)
        tot_loss += loss.item() * bs
        n += bs
    return tot_loss / n


def train_diffusion(uhat_root=UHAT_ROOT, ckpt_path=CHKPNT_DIFFUSION, results_dir=RESULTS_DIR, epochs=40, batch_size=128, lr=2e-4, seed=42):
    """train a class-conditioned DDPM model on the UHAT dataset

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

    x_tr, y_tr, names = load_uhat_characters(root=uhat_root, split="train")
    x_te, y_te, _ = load_uhat_characters(root=uhat_root, split="test", class_names=names)

    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=batch_size, shuffle=False)

    model = Diffusion(num_classes=len(names)).to(device)
    schedule = DiffusionSchedule(T=1000, beta_start=1e-4, beta_end=0.02).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Diffusion | device={device} | classes={len(names)} | params={n_params:,}")

    history = {"train_mse": [], "test_mse": []}

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n = 0

        for x, y in train_loader:
            x = (x.to(device) * 2.0) - 1.0
            y = y.to(device, dtype=torch.long)
            t = torch.randint(0, schedule.T, (x.size(0),), device=device, dtype=torch.long)

            optimizer.zero_grad()
            x_t, noise = schedule.q_sample(x, t)
            eps_pred = model(x_t, t, y)
            loss = diffusion_loss(eps_pred, noise)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = x.size(0)
            tr_loss += loss.item() * bs
            n += bs

        tr_loss = tr_loss / n
        te_loss = evaluate_epoch(model, schedule, test_loader, device)

        history["train_mse"].append(tr_loss)
        history["test_mse"].append(te_loss)

        print(f"Epoch {epoch:02d}/{epochs} | Train MSE: {tr_loss:.5f} | Test MSE: {te_loss:.5f}")

    elapsed = time.time() - t0
    print(f"Finished in {elapsed:.1f}s")

    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "history": history,
            "class_names": names,
            "T": schedule.T,
        },
        ckpt_path,
    )

    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)
    (res / "diffusion_history.json").write_text(json.dumps(history, indent=2))

    ep = range(1, epochs + 1)
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(ep, history["train_mse"], label="Train")
    ax.plot(ep, history["test_mse"], label="Test")
    ax.set_title("DDPM Noise Prediction Loss (L_simple)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(res / "diffusion_loss.png", dpi=150)
    plt.close(fig)