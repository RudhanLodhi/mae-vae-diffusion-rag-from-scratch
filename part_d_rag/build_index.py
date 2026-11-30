"""Build and load the disk-backed chunk embedding index for BioASQ (Part D.1 & D.2)."""

import json
import time
from pathlib import Path

import numpy as np

from part_d_rag.chunking import chunk_corpus
from part_d_rag.embedder import MiniLMEmbedder
from utils.bioasq import load_corpus
from utils.config import CHKPT_DIR

DEFAULT_INDEX_DIR = CHKPT_DIR / "rag_index"


def build_index(
    index_dir=DEFAULT_INDEX_DIR,
    max_words=150,
    overlap=30,
    batch_size=256,
    device=None,
):
    """Chunk the BioASQ corpus, embed all chunks with MiniLM, and save the index to disk.

    Args:
        index_dir (Path or str): Directory where `embeddings.npy` and `chunks.json` are saved.
        max_words (int): Maximum words per chunk (default 150).
        overlap (int): Overlapping words between consecutive chunks (default 30).
        batch_size (int): Encoding batch size.
        device (torch.device or str, optional): Device for MiniLM encoding.

    Returns:
        tuple: (embeddings, chunks) where embeddings is (M, 384) float32 ndarray and
            chunks is a list of chunk metadata dicts.
    """
    t0 = time.time()
    corpus = load_corpus()
    chunks = chunk_corpus(corpus, max_words=max_words, overlap=overlap)
    print(f"BioASQ corpus: {len(corpus):,} abstracts -> {len(chunks):,} chunks")

    embedder = MiniLMEmbedder(device=device)
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, batch_size=batch_size, max_length=256)

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", embeddings)
    (out_dir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")

    elapsed = time.time() - t0
    print(f"Saved RAG index {embeddings.shape} to {out_dir} in {elapsed:.1f}s")
    return embeddings, chunks


def load_index(index_dir=DEFAULT_INDEX_DIR):
    """Load a previously built chunk embedding index from disk.

    Args:
        index_dir (Path or str): Directory containing `embeddings.npy` and `chunks.json`.

    Returns:
        tuple: (embeddings, chunks) where embeddings is (M, 384) float32 ndarray and
            chunks is a list of chunk metadata dicts.
    """
    in_dir = Path(index_dir)
    embeddings = np.load(in_dir / "embeddings.npy")
    chunks = json.loads((in_dir / "chunks.json").read_text(encoding="utf-8"))
    return embeddings, chunks
