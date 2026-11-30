import argparse
import subprocess
import sys
import traceback
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent.parent
CHKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

PROJECT_NAME = "mae-vae-diffusion-rag-from-scratch"
REMOTE_ROOT = f"/root/{PROJECT_NAME}"
VOL_DIR = "/root/vol"
VOLUME_NAME = PROJECT_NAME
PARTS = ["mae", "vae", "diffusion", "rag", "all"]
GPU = "A100-40GB"
TIMEOUT = 24 * 60 * 60

app = modal.App(PROJECT_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
secrets = [modal.Secret.from_dotenv(ROOT)] if (ROOT / ".env").exists() else []

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .env({"PYTHONPATH": f"{REMOTE_ROOT}:/root", "PYTHONUNBUFFERED": "1"})
    .workdir(REMOTE_ROOT)
    .add_local_dir(str(ROOT / "utils"), f"{REMOTE_ROOT}/utils")
    .add_local_dir(str(ROOT / "scripts"), f"{REMOTE_ROOT}/scripts")
    .add_local_dir(str(ROOT / "part_a_mae"), f"{REMOTE_ROOT}/part_a_mae")
    .add_local_dir(str(ROOT / "part_b_vae"), f"{REMOTE_ROOT}/part_b_vae")
    .add_local_dir(str(ROOT / "part_c_diffusion"), f"{REMOTE_ROOT}/part_c_diffusion")
    .add_local_dir(str(ROOT / "part_d_rag"), f"{REMOTE_ROOT}/part_d_rag")
)


@app.function(image=image, volumes={VOL_DIR: volume}, secrets=secrets, gpu=GPU, timeout=TIMEOUT)
def run_remote(part: str, evaluate: bool = False):
    """run training or evaluation for one part (or all) inside the Modal container,
    with the volume mounted as data/, checkpoints/, and results/."""
    import torch

    project, vol = Path(REMOTE_ROOT), Path(VOL_DIR)
    for name in ("data", "checkpoints", "results"):
        (vol / name).mkdir(parents=True, exist_ok=True)
        link = project / name
        if link.is_symlink():
            link.unlink()
        link.symlink_to(vol / name)

    module = "scripts.eval" if evaluate else "scripts.train"
    cmd = [sys.executable, "-m", module, "--part", part]

    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print("running:", " ".join(cmd))

    error_text = None
    try:
        subprocess.run(cmd, cwd=project, check=True)
    except Exception:
        error_text = traceback.format_exc()
        print(error_text)
    finally:
        volume.commit()  # persist outputs & downloaded datasets even on failure

    # pull results and checkpoints back to local (skip data/ to avoid downloading datasets)
    wanted = ["results"] if evaluate else ["results", "checkpoints"]
    files = sorted(
        path.relative_to(vol).as_posix()
        for folder in wanted
        for path in (vol / folder).rglob("*")
        if path.is_file()
    )
    return {"success": error_text is None, "error": error_text, "files": files}


def download(files):
    """copy outputs written by run_remote from the Modal volume into the local project"""
    for name in files:
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            for chunk in volume.read_file(name):
                f.write(chunk)
        print(f"downloaded {name} -> {target}")



def run(part, evaluate):
    if part not in PARTS:
        raise ValueError(f"pass --part {{{','.join(PARTS)}}}")

    mode = "evaluation" if evaluate else "training"
    print(f"launching modal {GPU} for {part} ({mode})...")
    outcome = run_remote.remote(part, evaluate)
    download(outcome["files"])
    if not outcome["success"]:
        raise RuntimeError(
            f"remote run failed (part={part}, evaluate={evaluate}). partial outputs were pulled into "
            f"{RESULTS_DIR.resolve()} and {CHKPT_DIR.resolve()}.\n\n{outcome['error']}"
        )
    print(f"done, {len(outcome['files'])} files pulled into {ROOT.resolve()}")


@app.local_entrypoint()
def main(part, evaluate=False):
    run(part, evaluate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=PARTS, help="part to train or evaluate on modal")
    parser.add_argument("--evaluate", action="store_true", help="run scripts.eval instead of scripts.train")
    args = parser.parse_args()

    with modal.enable_output():
        with app.run():
            run(args.part, args.evaluate)