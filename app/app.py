"""FastAPI entry point for the Four Generatives studio (local + Modal)."""

from __future__ import annotations

import random
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.services import MEDICAL_NOTICE, services

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Four Generatives · Studio 04",
    docs_url="/api/docs",
    redoc_url=None,
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class MaeRequest(BaseModel):
    index: int = Field(ge=0)
    seed: int | None = None


class VaeSamplesRequest(BaseModel):
    n: int = Field(default=64, ge=1, le=64)
    seed: int | None = None


class VaeInterpolateRequest(BaseModel):
    class_a: str
    class_b: str
    steps: int = Field(default=10, ge=2, le=20)
    seed: int | None = None


class DiffusionRequest(BaseModel):
    label: int = Field(ge=0)
    n: int = Field(default=8, ge=1, le=16)
    seed: int | None = None


class RagRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    generate: bool = True


@app.exception_handler(Exception)
async def unhandled_exception(_request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8"))


@app.get("/api/state")
def state() -> dict:
    return services.state()


@app.get("/api/mae/tiles")
def mae_tiles(
    seed: int | None = Query(default=None),
    n: int = Query(default=8, ge=1, le=24),
) -> dict:
    seed = seed if seed is not None else random.randrange(1, 10**9)
    try:
        return services.mae_tiles(seed=seed, n=n)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/mae/infer")
async def mae_infer(req: MaeRequest) -> dict:
    try:
        return await run_in_threadpool(services.mae_analyze, req.index, req.seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vae/samples")
async def vae_samples(req: VaeSamplesRequest) -> dict:
    try:
        return await run_in_threadpool(services.vae_samples, req.n, req.seed)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vae/interpolate")
async def vae_interpolate(req: VaeInterpolateRequest) -> dict:
    try:
        return await run_in_threadpool(
            services.vae_interpolate, req.class_a, req.class_b, req.steps, req.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/diffusion/samples")
async def diffusion_samples(req: DiffusionRequest) -> dict:
    try:
        return await run_in_threadpool(services.diffusion_samples, req.label, req.n, req.seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/rag/answer")
async def rag_answer(req: RagRequest) -> dict:
    try:
        return await run_in_threadpool(services.rag_answer, req.question, req.top_k, req.generate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "device": services.device.type, "notice": MEDICAL_NOTICE}
