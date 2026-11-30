"""Lazy model registry + inference helpers for the Four Generatives studio.

Everything is loaded on first use and cached for the life of the process. Heavy
imports live inside the methods so the web server can boot quickly.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from app.render import data_url, grid_data_url
from utils.config import (
    CHKPT_DIR,
    CHKPNT_DIFFUSION,
    CHKPNT_MAE,
    CHKPNT_MAE_CLF,
    CHKPNT_VAE,
    UHAT_ROOT,
)
from utils.eurosat import CLASS_NAMES

# Mirrors part_d_rag.generator.MEDICAL_NOTICE without importing transformers at boot.
MEDICAL_NOTICE = "For educational use only. Not medical advice."

RAG_INDEX_DIR = CHKPT_DIR / "rag_index"

# Single-file tensor cache for the UHaT test split (volume I/O is slow for 5k PNGs).
UHAT_TEST_CACHE = "uhat_test_28x28.pt"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Services:
    """Lazily loaded models shared by all request handlers."""

    def __init__(self) -> None:
        self.device = _device()
        self.generator_enabled = os.getenv("APP_DISABLE_GENERATOR", "").strip() not in {"1", "true", "yes"}

        self._locks: dict[str, threading.Lock] = {}
        self._commit: Callable[[], None] | None = None

        self._mae = None
        self._clf = None
        self._eurosat: tuple[torch.Tensor, torch.Tensor] | None = None

        self._vae = None
        self._uhat_test: tuple[torch.Tensor, torch.Tensor, list[str]] | None = None

        self._diffusion = None
        self._schedule = None

        self._retriever = None
        self._generator = None
        self._generator_error: str | None = None

        self._classes: list[str] | None = None
        self._generator_loaded = False
        self._loaded: dict[str, bool] = {
            "mae": False,
            "vae": False,
            "diffusion": False,
            "retriever": False,
            "generator": False,
        }

    # ------------------------------------------------------------------ infra

    def set_committer(self, commit: Callable[[], None]) -> None:
        """Register a callback (Modal volume.commit) used after datasets are written."""
        self._commit = commit

    def _maybe_commit(self) -> None:
        if self._commit is None:
            return
        try:
            self._commit()
        except Exception:  # pragma: no cover - committing is best effort
            pass

    def _lock(self, name: str) -> threading.Lock:
        return self._locks.setdefault(name, threading.Lock())

    @staticmethod
    def _require(path: Path, label: str) -> Path:
        if not Path(path).exists():
            raise RuntimeError(f"{label} checkpoint not found at {path}")
        return Path(path)

    def _load_state(self, path: Path) -> dict:
        return torch.load(path, map_location=self.device)

    # --------------------------------------------------------------- datasets

    def _ensure_eurosat(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._eurosat is None:
            with self._lock("eurosat"):
                if self._eurosat is None:
                    from utils.eurosat import load_eurosat_split

                    x, y = load_eurosat_split("test")
                    self._eurosat = (x, y)
                    self._maybe_commit()
        return self._eurosat

    def _ensure_uhat_test(self) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Load the UHaT test split from a single tensor cache when available.

        Reading ~5k individual PNGs from a Modal volume takes long enough to hit
        the web request timeout, so the cache is built once and committed.
        """
        if self._uhat_test is None:
            with self._lock("uhat"):
                if self._uhat_test is None:
                    cache = Path(UHAT_ROOT) / UHAT_TEST_CACHE
                    if cache.exists():
                        payload = torch.load(cache, map_location="cpu")
                        self._uhat_test = (
                            payload["x"],
                            payload["y"],
                            [str(name) for name in payload["names"]],
                        )
                    else:
                        from utils.uhat import load_uhat_characters

                        self._uhat_test = load_uhat_characters(root=UHAT_ROOT, split="test")
                        try:
                            x, y, names = self._uhat_test
                            cache.parent.mkdir(parents=True, exist_ok=True)
                            torch.save({"x": x, "y": y, "names": names}, cache)
                            self._maybe_commit()
                        except Exception:
                            pass
        return self._uhat_test

    def classes(self) -> list[str]:
        """Urdu character names, read from the diffusion checkpoint when possible."""
        if self._classes is None:
            names: list[str] = []
            if CHKPNT_DIFFUSION.exists():
                try:
                    ckpt = torch.load(CHKPNT_DIFFUSION, map_location="cpu")
                    names = list(ckpt.get("class_names") or [])
                except Exception:
                    names = []
            if not names:
                try:
                    _, _, names = self._ensure_uhat_test()
                except Exception:
                    names = []
            self._classes = names
        return self._classes

    # ------------------------------------------------------------------- MAE

    def _ensure_mae(self) -> tuple[Any, torch.nn.Module]:
        if self._mae is None:
            from part_a_mae.model import MAE

            mae_state = self._load_state(self._require(CHKPNT_MAE, "MAE"))
            mae = MAE().to(self.device)
            mae.load_state_dict(mae_state["model_state"])
            mae.eval()

            clf_state = self._load_state(self._require(CHKPNT_MAE_CLF, "MAE classifier"))
            clf = torch.nn.Linear(mae.enc_dim, len(CLASS_NAMES)).to(self.device)
            clf.load_state_dict(clf_state["clf_state"])
            clf.eval()

            self._mae, self._clf = mae, clf
            self._loaded["mae"] = True
        return self._mae, self._clf

    def mae_tiles(self, seed: int, n: int = 8) -> dict:
        x_te, y_te = self._ensure_eurosat()
        rng = np.random.default_rng(seed)
        count = min(n, len(x_te))
        indices = rng.choice(len(x_te), size=count, replace=False)

        tiles = []
        for idx in indices:
            i = int(idx)
            tiles.append(
                {
                    "index": i,
                    "label": CLASS_NAMES[int(y_te[i])],
                    "thumb": data_url(x_te[i], size=96),
                }
            )
        return {"seed": seed, "tiles": tiles, "total": int(len(x_te))}

    def mae_analyze(self, index: int, seed: int | None = None) -> dict:
        x_te, y_te = self._ensure_eurosat()
        if not 0 <= index < len(x_te):
            raise ValueError(f"tile index out of range: {index}")

        mae, clf = self._ensure_mae()
        seed = int(seed) if seed is not None else int(np.random.default_rng().integers(1, 10**9))

        with self._lock("mae"), torch.no_grad():
            torch.manual_seed(seed)
            image = x_te[index : index + 1].to(self.device)
            masked, recon, _ = mae.reconstruct(image)
            feats = mae.encode_all(image)
            probs = torch.softmax(clf(feats), dim=1)[0].cpu()

        top_p, top_i = probs.topk(min(5, len(CLASS_NAMES)))
        confidence = float(top_p[0])
        return {
            "index": index,
            "seed": seed,
            "true_label": CLASS_NAMES[int(y_te[index])],
            "predicted": CLASS_NAMES[int(top_i[0])],
            "confidence": confidence,
            "probs": [
                {"label": CLASS_NAMES[int(i)], "p": float(p)} for p, i in zip(top_p, top_i)
            ],
            "images": {
                "masked": data_url(masked, size=256),
                "recon": data_url(recon, size=256),
                "original": data_url(x_te[index], size=256),
            },
        }

    # ------------------------------------------------------------------- VAE

    def _ensure_vae(self):
        if self._vae is None:
            from part_b_vae.model import VAE

            state = self._load_state(self._require(CHKPNT_VAE, "VAE"))
            vae = VAE(latent_dim=16).to(self.device)
            vae.load_state_dict(state["model_state"])
            vae.eval()
            self._vae = vae
            self._loaded["vae"] = True
        return self._vae

    def vae_samples(self, n: int = 64, seed: int | None = None) -> dict:
        from part_b_vae.sampling import sample_prior

        model = self._ensure_vae()
        seed = int(seed) if seed is not None else int(np.random.default_rng().integers(1, 10**9))
        with self._lock("vae"), torch.no_grad():
            torch.manual_seed(seed)
            samples = sample_prior(model, n=n, device=self.device)
        return {
            "seed": seed,
            "n": n,
            "grid": grid_data_url(samples, nrow=8, cell=104, gap=6),
        }

    def vae_interpolate(
        self, class_a: str, class_b: str, steps: int = 10, seed: int | None = None
    ) -> dict:
        from part_b_vae.sampling import interpolate

        x_te, y_te, names = self._ensure_uhat_test()
        if class_a not in names:
            raise ValueError(f"unknown character: {class_a}")
        if class_b not in names:
            raise ValueError(f"unknown character: {class_b}")
        if not 2 <= steps <= 20:
            raise ValueError("steps must be between 2 and 20")

        model = self._ensure_vae()
        rng = np.random.default_rng(
            int(seed) if seed is not None else int(np.random.default_rng().integers(1, 10**9))
        )
        a_idx = int(rng.choice(np.flatnonzero(y_te.numpy() == names.index(class_a))))
        b_idx = int(rng.choice(np.flatnonzero(y_te.numpy() == names.index(class_b))))

        with self._lock("vae"), torch.no_grad():
            xa = x_te[a_idx : a_idx + 1].to(self.device)
            xb = x_te[b_idx : b_idx + 1].to(self.device)
            frames = interpolate(model, xa, xb, steps=steps)

        return {
            "steps": steps,
            "frames": [data_url(frame, size=224) for frame in frames],
            "a": {"label": names[names.index(class_a)], "image": data_url(x_te[a_idx], size=224)},
            "b": {"label": names[names.index(class_b)], "image": data_url(x_te[b_idx], size=224)},
        }

    # -------------------------------------------------------------- Diffusion

    def _ensure_diffusion(self):
        if self._diffusion is None:
            from part_c_diffusion.model import Diffusion
            from part_c_diffusion.schedule import DiffusionSchedule

            state = self._load_state(self._require(CHKPNT_DIFFUSION, "Diffusion"))
            names = list(state.get("class_names") or self.classes())
            if not names:
                raise RuntimeError("diffusion checkpoint has no class names")

            model = Diffusion(num_classes=len(names)).to(self.device)
            model.load_state_dict(state["model_state"])
            model.eval()

            schedule = DiffusionSchedule(T=int(state.get("T", 1000))).to(self.device)
            self._diffusion, self._schedule = model, schedule
            self._classes = names
            self._loaded["diffusion"] = True
        return self._diffusion, self._schedule

    def diffusion_samples(self, label: int, n: int = 8, seed: int | None = None) -> dict:
        from part_c_diffusion.sampler import sample_ddpm

        model, schedule = self._ensure_diffusion()
        names = self.classes()
        if not 0 <= label < len(names):
            raise ValueError(f"character index out of range: {label}")

        seed = int(seed) if seed is not None else int(np.random.default_rng().integers(1, 10**9))
        labels = torch.full((n,), label, dtype=torch.long)

        started = time.time()
        with self._lock("diffusion"), torch.no_grad():
            torch.manual_seed(seed)
            images, _ = sample_ddpm(model, schedule, labels, device=self.device)
        elapsed = time.time() - started

        return {
            "label": label,
            "name": names[label],
            "seed": seed,
            "n": n,
            "seconds": round(elapsed, 2),
            "grid": grid_data_url(images, nrow=4, cell=128, gap=8),
        }

    # ------------------------------------------------------------------- RAG

    def _ensure_retriever(self):
        if self._retriever is None:
            from part_d_rag.retriever import Retriever

            self._ensure_index()
            self._retriever = Retriever.from_disk(RAG_INDEX_DIR, device=self.device)
            self._loaded["retriever"] = True
        return self._retriever

    @staticmethod
    def _ensure_index() -> None:
        missing = [f for f in ("embeddings.npy", "chunks.json") if not (RAG_INDEX_DIR / f).exists()]
        if missing:
            raise RuntimeError(
                f"RAG index is missing {', '.join(missing)} in {RAG_INDEX_DIR}. "
                "Build it with `python -m scripts.train --part rag`."
            )

    def _ensure_generator(self):
        if not self.generator_enabled:
            raise RuntimeError(
                "Answer generation is disabled (APP_DISABLE_GENERATOR=1); retrieval still works."
            )
        if self._generator is None:
            from part_d_rag.generator import RAGGenerator

            self._generator = RAGGenerator(device=self.device)
            self._loaded["generator"] = True
            self._generator_loaded = True
        return self._generator

    def rag_answer(self, question: str, top_k: int = 5, generate: bool = True) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        retriever = self._ensure_retriever()
        with self._lock("retriever"):
            chunks = retriever.retrieve_chunks(question, top_k=top_k)

        answer: str | None = None
        cited: list[int] = []
        idk = False
        error: str | None = None
        elapsed = None

        if generate and self.generator_enabled:
            started = time.time()
            try:
                from part_d_rag.metrics import extract_citations, is_idk

                generator = self._ensure_generator()
                with self._lock("generator"), torch.no_grad():
                    answer = generator.generate(question, chunks)
                cited = extract_citations(answer, max_passage=len(chunks))
                idk = is_idk(answer)
                elapsed = round(time.time() - started, 2)
            except Exception as exc:  # keep retrieval usable if the LLM cannot load
                error = f"{type(exc).__name__}: {exc}"
                answer = None
                self._generator_error = error

        return {
            "question": question,
            "answer": answer,
            "cited": sorted(set(cited)),
            "idk": idk,
            "error": error,
            "seconds": elapsed,
            "notice": MEDICAL_NOTICE,
            "chunks": [
                {
                    "n": c["rank"],
                    "chunk_id": c["chunk_id"],
                    "abstract_id": c["abstract_id"],
                    "score": round(float(c["score"]), 4),
                    "text": c["text"],
                }
                for c in chunks
            ],
        }

    # ------------------------------------------------------------------ state

    def state(self) -> dict:
        ckpts = {
            "mae": CHKPNT_MAE,
            "mae_clf": CHKPNT_MAE_CLF,
            "vae": CHKPNT_VAE,
            "diffusion": CHKPNT_DIFFUSION,
            "rag_index": RAG_INDEX_DIR / "embeddings.npy",
        }
        gpu = None
        if self.device.type == "cuda":
            try:
                gpu = torch.cuda.get_device_name(0)
            except Exception:
                gpu = "CUDA"
        return {
            "device": str(self.device),
            "gpu": gpu,
            "torch": torch.__version__,
            "checkpoints": {k: Path(v).exists() for k, v in ckpts.items()},
            "generator_enabled": self.generator_enabled,
            "generator_error": self._generator_error,
            "loaded": dict(self._loaded),
            "classes": self.classes(),
            "notice": MEDICAL_NOTICE,
        }

    def warmup(self) -> None:
        """Best-effort preload so the first click is not the cold start."""
        for name, fn in (
            ("mae", lambda: self._ensure_mae()),
            ("vae", lambda: self._ensure_vae()),
            ("diffusion", lambda: self._ensure_diffusion()),
            ("uhat", lambda: self._ensure_uhat_test()),
            ("retriever", lambda: self._ensure_retriever()),
        ):
            try:
                fn()
            except Exception as exc:  # pragma: no cover - warmup must never crash the server
                print(f"[warmup] {name} skipped: {type(exc).__name__}: {exc}")
        if self.generator_enabled:
            try:
                self._ensure_generator()
            except Exception as exc:  # pragma: no cover
                self._generator_error = f"{type(exc).__name__}: {exc}"
                print(f"[warmup] generator skipped: {self._generator_error}")


services = Services()
