import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

EUROSAT_ROOT = ROOT / "data" / "eurosat"
UHAT_ROOT = ROOT / "data" / "uhat"
BIOASQ_ROOT = ROOT / "data" / "bioasq"

RESULTS_DIR = ROOT / "results"

CHKPT_DIR = ROOT / "checkpoints"
CHKPNT_VAE = ROOT / "checkpoints" / "vae.pt"
HF_TOKEN = os.getenv("HF_TOKEN")
