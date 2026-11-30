from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
from part_c_diffusion.model import Diffusion
from part_c_diffusion.schedule import DiffusionSchedule
from part_c_diffusion.sampler import sample_ddpm
from part_c_diffusion.train import evaluate_epoch
from utils.uhat import load_uhat_characters
from utils.viz import save_grid
from utils.config import UHAT_ROOT, RESULTS_DIR, CHKPNT_DIFFUSION


def eval_diffusion(uhat_root=UHAT_ROOT, ckpt_path=CHKPNT_DIFFUSION, results_dir=RESULTS_DIR, seed=42):
    """evaluate the trained diffusion model and generate visual deliverables

    Args:
        uhat_root (Path): the directory containing the UHAT dataset
        ckpt_path (Path): the path to the saved diffusion checkpoint
        results_dir (Path): the directory to save evaluation figures
        seed (int): the random seed for reproducibility
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)

    _, _, names = load_uhat_characters(root=uhat_root, split="train")
    x_te, y_te, _ = load_uhat_characters(root=uhat_root, split="test", class_names=names)
    test_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=128, shuffle=False)

    ckpt = torch.load(ckpt_path, map_location=device)
    model = Diffusion(num_classes=len(names)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    schedule = DiffusionSchedule(T=ckpt.get("T", 1000), beta_start=1e-4, beta_end=0.02).to(device)

    # test MSE metric
    te_loss = evaluate_epoch(model, schedule, test_loader, device)
    print(f"Diffusion Test MSE: {te_loss:.5f}")

    # one generated sample per Urdu character class (40 classes -> 5x8 grid)
    all_labels = torch.arange(len(names), device=device, dtype=torch.long)
    samples_all, _ = sample_ddpm(model, schedule, all_labels, device=device)
    save_grid(samples_all, res / "diffusion_samples_all_classes.png", nrow=8, titles=names)

    # 8 samples each for 8 selected characters (64 samples -> 8x8 grid)
    selected = torch.arange(8, device=device, dtype=torch.long)
    repeated_labels = selected.repeat_interleave(8)
    samples_grid, _ = sample_ddpm(model, schedule, repeated_labels, device=device)
    save_grid(samples_grid, res / "diffusion_samples.png", nrow=8)

    # reverse denoising progression for 4 characters across 6 timesteps
    prog_labels = torch.arange(4, device=device, dtype=torch.long)
    save_steps = (999, 750, 500, 250, 100, 0)
    _, snapshots = sample_ddpm(model, schedule, prog_labels, device=device, save_steps=save_steps)
    # stack to (4, 6, 1, 28, 28) then flatten to (24, 1, 28, 28) so each row is one character
    prog_grid = torch.stack(snapshots, dim=1).flatten(0, 1)
    titles = [f"t={t}" for t in save_steps] + [""] * (len(prog_labels) - 1) * len(save_steps)
    save_grid(prog_grid, res / "diffusion_progression.png", nrow=len(save_steps), titles=titles)

    print("Saved diffusion figures to", res)