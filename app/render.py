"""Small PIL helpers that turn model tensors into base64 PNG data URLs."""

from __future__ import annotations

import base64
import io
import math

import numpy as np
import torch
from PIL import Image

# Near-black canvas used behind every generated character / tile.
PANEL_BG = (12, 14, 13)


def _tile(image: torch.Tensor, size: int) -> Image.Image:
    """Convert a (C, H, W) or (1, C, H, W) float tensor in [0, 1] to an RGB PIL tile."""
    t = image.detach().float().cpu().clamp(0.0, 1.0)
    if t.ndim == 4:
        t = t[0]
    arr = (t.numpy() * 255.0).round().astype(np.uint8)

    if arr.shape[0] == 1:
        img = Image.fromarray(arr[0])          # 2-D uint8 -> mode "L"
    else:
        img = Image.fromarray(arr.transpose(1, 2, 0))  # HWC uint8 -> mode "RGB"

    upscaling = size > max(img.size)
    resample = Image.Resampling.BICUBIC if upscaling else Image.Resampling.LANCZOS
    return img.resize((size, size), resample).convert("RGB")


def data_url(image: torch.Tensor, size: int = 256) -> str:
    """Encode one tensor as a PNG data URL."""
    buf = io.BytesIO()
    _tile(image, size).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def grid_data_url(
    images: torch.Tensor,
    nrow: int = 8,
    cell: int = 96,
    gap: int = 8,
    bg: tuple[int, int, int] = PANEL_BG,
) -> str:
    """Compose a batch of tensors into one contact-sheet PNG data URL."""
    tiles = [_tile(image, cell) for image in images]
    if not tiles:
        raise ValueError("no images to render")

    rows = math.ceil(len(tiles) / nrow)
    width = nrow * cell + (nrow - 1) * gap
    height = rows * cell + (rows - 1) * gap
    canvas = Image.new("RGB", (width, height), bg)

    for i, tile in enumerate(tiles):
        row, col = divmod(i, nrow)
        canvas.paste(tile, (col * (cell + gap), row * (cell + gap)))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
