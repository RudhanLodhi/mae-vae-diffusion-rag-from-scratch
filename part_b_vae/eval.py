from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset
from part_b_vae.model import VAE
from part_b_vae.sampling import interpolate, reconstruct, sample_prior
from part_b_vae.train import evaluate_epoch
from utils.uhat import load_uhat_characters
from utils.viz import save_grid
from utils.config import UHAT_ROOT, RESULTS_DIR, CHKPNT_VAE


def eval_vae(uhat_root=UHAT_ROOT, ckpt_path=CHKPNT_VAE, results_dir=RESULTS_DIR, seed=42):
    """evaluate a trained VAE model on the UHAT dataset and save the results
    
    Args:
        uhat_root (Path): the directory containing the UHAT dataset
        ckpt_path (Path): the path to the trained VAE model checkpoint
        results_dir (Path): the directory to save the evaluation results
        seed (int): the random seed for reproducibility
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)

    _, _, names = load_uhat_characters(root=uhat_root, split="train")
    x_te, y_te, _ = load_uhat_characters(root=uhat_root, split="test", class_names=names)
    test_loader = DataLoader(TensorDataset(x_te), batch_size=128, shuffle=False)

    model = VAE(latent_dim=16).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    te_loss, te_recon, te_kl = evaluate_epoch(model, test_loader, device)
    print(f"VAE Test Negative ELBO: {te_loss:.2f} = {te_recon:.2f} (recon) + {te_kl:.2f} (KL) nats")

    # 16 test images and their reconstructions (2 rows of 16 -> top: orig, bottom: recon)
    idx = torch.randperm(len(x_te))[:16]
    orig = x_te[idx].to(device)
    rec = reconstruct(model, orig)
    grid_rec = torch.cat([orig[:8], rec[:8], orig[8:], rec[8:]], dim=0)
    save_grid(grid_rec, res / "vae_reconstructions.png", nrow=8)

    # 64 new characters sampled from N(0, I)
    samples = sample_prior(model, n=64, device=device)
    save_grid(samples, res / "vae_samples.png", nrow=8)

    # 10-step interpolation between two different characters
    i1 = 0
    i2 = (y_te != y_te[i1]).nonzero(as_tuple=True)[0][0].item()
    interp = interpolate(model, x_te[i1].to(device), x_te[i2].to(device), steps=10)
    titles = [names[y_te[i1]]] + [""] * 8 + [names[y_te[i2]]]
    save_grid(interp, res / "vae_interpolation.png", nrow=10, titles=titles)

    print("Saved VAE figures to", res)