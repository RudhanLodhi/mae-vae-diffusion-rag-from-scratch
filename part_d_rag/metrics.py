"""Retrieval metrics, generation metrics, and Section 3.6 correctness checks for Part D (RAG)."""

import re

import numpy as np
from rouge_score import rouge_scorer

IDK_PATTERNS = (
    "i do not know",
    "i don't know",
    "do not contain the answer",
    "does not contain the answer",
    "not contain enough information",
    "not mentioned in the provided passages",
    "cannot be answered from the provided passages",
    "passages do not provide",
)


def hit_at_k(retrieved_ids, relevant_ids, k):
    """Return 1.0 if at least one relevant abstract appears in the top-k results, else 0.0.

    Args:
        retrieved_ids (list of int): Ranked abstract IDs returned by the retriever.
        relevant_ids (iterable of int): Ground-truth relevant abstract IDs.
        k (int): Cutoff rank.

    Returns:
        float: 1.0 or 0.0.
    """
    rel = set(relevant_ids)
    return 1.0 if any(aid in rel for aid in retrieved_ids[:k]) else 0.0


def recall_at_k(retrieved_ids, relevant_ids, k):
    """Compute Recall@k = |top_k ∩ R_q| / min(k, |R_q|).

    Args:
        retrieved_ids (list of int): Ranked abstract IDs returned by the retriever.
        relevant_ids (iterable of int): Ground-truth relevant abstract IDs.
        k (int): Cutoff rank.

    Returns:
        float: Recall score in [0.0, 1.0].
    """
    rel = set(relevant_ids)
    if not rel or k <= 0:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & rel)
    return hits / float(min(k, len(rel)))


def mrr_at_k(retrieved_ids, relevant_ids, k=10):
    """Compute Reciprocal Rank of the first relevant abstract within top-k (0.0 if absent).

    Args:
        retrieved_ids (list of int): Ranked abstract IDs returned by the retriever.
        relevant_ids (iterable of int): Ground-truth relevant abstract IDs.
        k (int): Cutoff rank (default 10).

    Returns:
        float: Reciprocal rank in [0.0, 1.0].
    """
    rel = set(relevant_ids)
    for rank, aid in enumerate(retrieved_ids[:k], start=1):
        if aid in rel:
            return 1.0 / float(rank)
    return 0.0


def evaluate_retrieval(rankings, relevant_sets, ks=(1, 5, 10), max_k=20):
    """Average Hit@k, Recall@k, MRR@10, and Recall@1..max_k across all test questions.

    Args:
        rankings (list of list of int): Retrieved abstract IDs per question.
        relevant_sets (list of list of int): Ground-truth relevant abstract IDs per question.
        ks (tuple of int): Cutoffs for summary Hit@k and Recall@k metrics.
        max_k (int): Maximum k for the Recall@k curve (default 20).

    Returns:
        dict: Dictionary containing summary metrics and `recall_curve` for k=1..max_k.
    """
    n = len(rankings)
    metrics = {}
    for k in ks:
        metrics[f"hit@{k}"] = round(sum(hit_at_k(r, g, k) for r, g in zip(rankings, relevant_sets)) / n, 4)
    for k in ks:
        metrics[f"recall@{k}"] = round(sum(recall_at_k(r, g, k) for r, g in zip(rankings, relevant_sets)) / n, 4)
    metrics["mrr@10"] = round(sum(mrr_at_k(r, g, 10) for r, g in zip(rankings, relevant_sets)) / n, 4)
    metrics["recall_curve"] = {
        str(k): round(sum(recall_at_k(r, g, k) for r, g in zip(rankings, relevant_sets)) / n, 4)
        for k in range(1, max_k + 1)
    }
    return metrics


def extract_citations(answer, max_passage=5):
    """Extract cited 1-based passage numbers from square-bracket citations like [1] or [1, 3].

    Args:
        answer (str): Generated answer string.
        max_passage (int): Highest valid passage index (default 5).

    Returns:
        list of int: Cited passage numbers within [1, max_passage].
    """
    cited = []
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        for token in group.split(","):
            token = token.strip()
            if token.isdigit():
                num = int(token)
                if 1 <= num <= max_passage:
                    cited.append(num)
    return cited


def is_idk(answer):
    """Return True if the generated answer states that the passages do not contain the answer.

    Args:
        answer (str): Generated answer string.

    Returns:
        bool: Whether the answer is an 'I don't know' response.
    """
    low = answer.lower()
    return any(pat in low for pat in IDK_PATTERNS)


def compute_rouge_l(predictions, references):
    """Compute average ROUGE-L F-measure between generated and reference answers.

    Args:
        predictions (list of str): Generated answers.
        references (list of str): Reference answers.

    Returns:
        float: Mean ROUGE-L F-measure in [0.0, 1.0].
    """
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [scorer.score(ref, pred)["rougeL"].fmeasure for pred, ref in zip(predictions, references)]
    return float(np.mean(scores)) if scores else 0.0


def evaluate_generation(records):
    """Compute ROUGE-L, citation precision, and 'I don't know' rate on generated QA records.

    Args:
        records (list of dict): Records containing `generated_answer`, `reference_answer`,
            `relevant_ids`, and `top_chunks`.

    Returns:
        dict: Generation evaluation summary.
    """
    preds = [r["generated_answer"] for r in records]
    refs = [r["reference_answer"] for r in records]
    rouge_l = compute_rouge_l(preds, refs)

    total_citations = 0
    valid_citations = 0
    idk_count = 0

    for r in records:
        if is_idk(r["generated_answer"]):
            idk_count += 1
        rel = set(r["relevant_ids"])
        chunks = r["top_chunks"]
        for num in extract_citations(r["generated_answer"], max_passage=len(chunks)):
            total_citations += 1
            if chunks[num - 1]["abstract_id"] in rel:
                valid_citations += 1

    cit_prec = (valid_citations / total_citations) if total_citations > 0 else 0.0
    idk_rate = (idk_count / len(records)) if records else 0.0
    return {
        "num_questions": len(records),
        "rouge_l": round(rouge_l, 4),
        "citation_precision": round(cit_prec, 4),
        "valid_citations": valid_citations,
        "total_citations": total_citations,
        "idk_rate": round(idk_rate, 4),
        "idk_count": idk_count,
    }


def check_rag_correctness(chunks, embeddings, max_words=150):
    """Verify Section 3.6 RAG invariants: chunk length, unit norms, and perfect-retriever metrics.

    Args:
        chunks (list of dict): Chunk metadata records with `text`.
        embeddings (np.ndarray): Embedding matrix of shape (M, D).
        max_words (int): Allowed maximum words per chunk (default 150).

    Returns:
        dict: Summary of correctness check results.
    """
    max_len = max(len(c["text"].split()) for c in chunks)
    assert max_len <= max_words, f"Chunk exceeds {max_words} words: {max_len}"

    norms = np.linalg.norm(embeddings, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    assert np.allclose(norms, 1.0, atol=1e-4), f"Embeddings not unit-normalised: max_err={max_norm_err}"

    # Perfect retriever: place relevant IDs first in the ranking
    dummy_rel = [[10, 20], [5], [1, 2, 3, 4, 5, 6]]
    perfect_rankings = [rel + [999, 998, 997, 996, 995, 994, 993, 992, 991, 990] for rel in dummy_rel]
    perfect = evaluate_retrieval(perfect_rankings, dummy_rel, ks=(1, 5, 10), max_k=10)
    for key in ("hit@1", "hit@5", "hit@10", "recall@1", "recall@5", "recall@10", "mrr@10"):
        assert perfect[key] == 1.0, f"Perfect retriever expected 1.0 for {key}, got {perfect[key]}"

    result = {
        "max_chunk_words": max_len,
        "max_norm_error": round(max_norm_err, 6),
        "perfect_retriever_scores": {k: perfect[k] for k in ("hit@1", "hit@5", "hit@10", "recall@1", "recall@5", "recall@10", "mrr@10")},
        "passed": True,
    }
    print(
        f"RAG correctness check PASSED | max_chunk_words={max_len}<=150 "
        f"| max_norm_err={max_norm_err:.2e} | perfect_retriever=1.0"
    )
    return result
