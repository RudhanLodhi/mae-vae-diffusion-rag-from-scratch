"""Deploy the Four Generatives studio on Modal.

The checkpoints live on the Modal volume `mae-vae-diffusion-rag-from-scratch`
(the same volume that holds `data/` and `results/`), mounted at `/vol`.

Usage:
    modal serve modal_app.py      # dev, live-reloads on local file changes
    modal deploy modal_app.py     # persistent web endpoint
"""

from __future__ import annotations

import os
from pathlib import Path

import modal
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
PROJECT = "mae-vae-diffusion-rag-from-scratch"
REMOTE_ROOT = f"/root/{PROJECT}"
VOLUME_NAME = PROJECT
VOLUME_MOUNT = "/vol"

load_dotenv(ROOT / ".env")

app = modal.App(PROJECT)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Defined unconditionally so local and remote module evaluation agree on the
# dependency list (a conditional Secret breaks Modal's dependency check).
secrets = [modal.Secret.from_dict({"HF_TOKEN": os.getenv("HF_TOKEN", "")})]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env(
        {
            "PYTHONPATH": f"{REMOTE_ROOT}:/root",
            "HF_HOME": f"{VOLUME_MOUNT}/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .workdir(REMOTE_ROOT)
    .add_local_dir(str(ROOT / "utils"), f"{REMOTE_ROOT}/utils")
    .add_local_dir(str(ROOT / "app"), f"{REMOTE_ROOT}/app")
    .add_local_dir(str(ROOT / "part_a_mae"), f"{REMOTE_ROOT}/part_a_mae")
    .add_local_dir(str(ROOT / "part_b_vae"), f"{REMOTE_ROOT}/part_b_vae")
    .add_local_dir(str(ROOT / "part_c_diffusion"), f"{REMOTE_ROOT}/part_c_diffusion")
    .add_local_dir(str(ROOT / "part_d_rag"), f"{REMOTE_ROOT}/part_d_rag")
)


def _link_volume_paths() -> None:
    """Point the project's data/checkpoints/results folders at the Modal volume."""
    project = Path(REMOTE_ROOT)
    vol = Path(VOLUME_MOUNT)
    for name in ("checkpoints", "data", "results"):
        (vol / name).mkdir(parents=True, exist_ok=True)
        link = project / name
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            # A directory baked into the image would shadow the volume.
            import shutil

            shutil.rmtree(link)
        link.symlink_to(vol / name)


@app.function(
    image=image,
    volumes={VOLUME_MOUNT: volume},
    secrets=secrets,
    gpu="L4",
    timeout=30 * 60,
    scaledown_window=10 * 60,
    min_containers=0,
)
@modal.asgi_app()
def web():
    """Serve the FastAPI app with the volume-backed checkpoints."""
    _link_volume_paths()

    from app.services import services as studio

    studio.set_committer(volume.commit)

    from app.app import app as fastapi_app

    if os.getenv("PRELOAD", "1") != "0":
        studio.warmup()

    return fastapi_app
