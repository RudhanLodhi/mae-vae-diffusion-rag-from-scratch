"""Part D: Retrieval-Augmented Generation (RAG) for BioASQ biomedical QA."""

from part_d_rag.build_index import DEFAULT_INDEX_DIR, build_index, load_index
from part_d_rag.chunking import chunk_corpus, chunk_text
from part_d_rag.embedder import RETRIEVER_MODEL, MiniLMEmbedder, mean_pool
from part_d_rag.eval import RESULTS_RAG_DIR, eval_rag, plot_recall_curve
from part_d_rag.generator import GENERATOR_MODEL, MEDICAL_NOTICE, RAGGenerator, build_messages
from part_d_rag.metrics import (
    check_rag_correctness,
    compute_rouge_l,
    evaluate_generation,
    evaluate_retrieval,
    extract_citations,
    hit_at_k,
    is_idk,
    mrr_at_k,
    recall_at_k,
)
from part_d_rag.retriever import Retriever

__all__ = [
    "DEFAULT_INDEX_DIR",
    "RESULTS_RAG_DIR",
    "RETRIEVER_MODEL",
    "GENERATOR_MODEL",
    "MEDICAL_NOTICE",
    "chunk_text",
    "chunk_corpus",
    "mean_pool",
    "MiniLMEmbedder",
    "build_index",
    "load_index",
    "Retriever",
    "build_messages",
    "RAGGenerator",
    "hit_at_k",
    "recall_at_k",
    "mrr_at_k",
    "evaluate_retrieval",
    "extract_citations",
    "is_idk",
    "compute_rouge_l",
    "evaluate_generation",
    "check_rag_correctness",
    "plot_recall_curve",
    "eval_rag",
]
