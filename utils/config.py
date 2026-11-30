import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

EUROSAT_ROOT = ROOT / "data" / "eurosat"
UHAT_ROOT = ROOT / "data" / "uhat"
BIOASQ_ROOT = ROOT / "data" / "bioasq"

RESULTS_DIR = ROOT / "results"
RESULTS_MAE_DIR = RESULTS_DIR / "mae"

CHKPT_DIR = ROOT / "checkpoints"
CHKPNT_MAE = ROOT / "checkpoints" / "mae.pt"
CHKPNT_MAE_CLF = ROOT / "checkpoints" / "mae_clf.pt"
CHKPNT_VAE = ROOT / "checkpoints" / "vae.pt"
CHKPNT_DIFFUSION = ROOT / "checkpoints" / "diffusion.pt"
HF_TOKEN = os.getenv("HF_TOKEN")
