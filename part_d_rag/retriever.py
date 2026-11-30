"""Dot-product cosine similarity retrieval over normalised chunk embeddings (Part D.3)."""

import numpy as np

from part_d_rag.build_index import DEFAULT_INDEX_DIR, load_index
from part_d_rag.embedder import MiniLMEmbedder


class Retriever:
    """In-memory dense retriever using matrix multiplication on L2-normalised embeddings."""

    def __init__(self, embeddings, chunks, embedder=None):
        """Initialize the retriever with precomputed embeddings and chunk metadata.

        Args:
            embeddings (np.ndarray): L2-normalised chunk matrix of shape (M, D).
            chunks (list of dict): Chunk records with `chunk_id`, `abstract_id`, and `text`.
            embedder (MiniLMEmbedder, optional): Query encoder for raw text queries.
        """
        self.embeddings = embeddings.astype(np.float32, copy=False)
        self.chunks = chunks
        self.chunk_abstract_ids = np.array([c["abstract_id"] for c in chunks], dtype=np.int64)
        self.embedder = embedder

    @classmethod
    def from_disk(cls, index_dir=DEFAULT_INDEX_DIR, device=None):
        """Load the saved chunk index from disk and attach a MiniLMEmbedder.

        Args:
            index_dir (Path or str): Directory containing `embeddings.npy` and `chunks.json`.
            device (torch.device or str, optional): Device for query encoding.

        Returns:
            Retriever: Ready-to-query Retriever instance.
        """
        embeddings, chunks = load_index(index_dir)
        embedder = MiniLMEmbedder(device=device)
        return cls(embeddings, chunks, embedder=embedder)

    def _top_abstracts_from_scores(self, scores, top_k):
        """Rank unique abstracts by their highest-scoring chunk.

        Args:
            scores (np.ndarray): 1D similarity scores for all chunks.
            top_k (int): Number of top unique abstracts to return.

        Returns:
            list of int: Top-k abstract IDs ordered by descending max chunk score.
        """
        order = np.argsort(-scores)
        seen = set()
        top_ids = []
        for idx in order:
            aid = int(self.chunk_abstract_ids[idx])
            if aid not in seen:
                seen.add(aid)
                top_ids.append(aid)
                if len(top_ids) == top_k:
                    break
        return top_ids

    def search_chunks(self, query_emb, top_k=5):
        """Retrieve the top-k chunks for a single normalised query vector.

        Args:
            query_emb (np.ndarray): Normalised query vector of shape (D,) or (1, D).
            top_k (int): Number of chunks to return.

        Returns:
            list of dict: Top-k chunk dicts augmented with `rank` (1-based) and `score`.
        """
        q = query_emb.reshape(-1).astype(np.float32)
        scores = self.embeddings @ q
        top_idx = np.argsort(-scores)[:top_k]
        results = []
        for rank, idx in enumerate(top_idx, start=1):
            c = self.chunks[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "chunk_id": c["chunk_id"],
                    "abstract_id": c["abstract_id"],
                    "score": float(scores[idx]),
                    "text": c["text"],
                }
            )
        return results

    def search_abstracts(self, query_emb, top_k=10):
        """Retrieve the top-k unique abstract IDs for a single normalised query vector.

        Args:
            query_emb (np.ndarray): Normalised query vector of shape (D,) or (1, D).
            top_k (int): Number of unique abstracts to return.

        Returns:
            list of int: Top-k abstract IDs.
        """
        q = query_emb.reshape(-1).astype(np.float32)
        scores = self.embeddings @ q
        return self._top_abstracts_from_scores(scores, top_k=top_k)

    def search_abstracts_batch(self, query_embs, top_k=20, batch_size=64):
        """Retrieve the top-k unique abstract IDs for a batch of normalised query vectors.

        Args:
            query_embs (np.ndarray): Normalised query matrix of shape (Q, D).
            top_k (int): Number of unique abstracts per query.
            batch_size (int): Number of queries multiplied against the index at once.

        Returns:
            list of list of int: Top-k abstract IDs for each query.
        """
        rankings = []
        for start in range(0, len(query_embs), batch_size):
            q_batch = query_embs[start : start + batch_size].astype(np.float32)
            sim_matrix = q_batch @ self.embeddings.T
            for row_scores in sim_matrix:
                rankings.append(self._top_abstracts_from_scores(row_scores, top_k=top_k))
        return rankings

    def retrieve_chunks(self, question, top_k=5):
        """Encode a text question and return its top-k chunks.

        Args:
            question (str): Biomedical question string.
            top_k (int): Number of chunks to retrieve.

        Returns:
            list of dict: Top-k chunk records with `rank` and `score`.
        """
        if self.embedder is None:
            raise RuntimeError("Retriever has no embedder attached; pass one or use Retriever.from_disk().")
        q_emb = self.embedder.encode([question])[0]
        return self.search_chunks(q_emb, top_k=top_k)

    def retrieve_abstracts(self, question, top_k=10):
        """Encode a text question and return its top-k unique abstract IDs.

        Args:
            question (str): Biomedical question string.
            top_k (int): Number of unique abstracts to retrieve.

        Returns:
            list of int: Top-k abstract IDs.
        """
        if self.embedder is None:
            raise RuntimeError("Retriever has no embedder attached; pass one or use Retriever.from_disk().")
        q_emb = self.embedder.encode([question])[0]
        return self.search_abstracts(q_emb, top_k=top_k)
