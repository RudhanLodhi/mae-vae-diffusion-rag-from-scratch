"""End-to-end retrieval and generation evaluation for Part D (RAG on BioASQ)."""

import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from part_d_rag.build_index import DEFAULT_INDEX_DIR
from part_d_rag.generator import MEDICAL_NOTICE, RAGGenerator
from part_d_rag.metrics import (
    check_rag_correctness,
    evaluate_generation,
    evaluate_retrieval,
    extract_citations,
    hit_at_k,
    is_idk,
)
from part_d_rag.retriever import Retriever
from utils.bioasq import load_corpus, load_questions
from utils.config import RESULTS_DIR

RESULTS_RAG_DIR = RESULTS_DIR / "rag"


def plot_recall_curve(recall_curve, save_path):
    """Plot Recall@k for k = 1..20 and save the figure to disk.

    Args:
        recall_curve (dict): Mapping from str(k) to Recall@k float.
        save_path (Path or str): Destination image path.
    """
    ks = sorted(int(k) for k in recall_curve.keys())
    vals = [recall_curve[str(k)] for k in ks]

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot(ks, vals, marker="o", linewidth=2, markersize=4)
    ax.set_title("BioASQ Dense Retrieval: Recall@k (k = 1..20)")
    ax.set_xlabel("k (Top-k Abstracts)")
    ax.set_ylabel("Recall@k")
    ax.set_xticks(ks)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_human_eval_template(records, save_path, n_samples=20, seed=42):
    """Save a fixed-seed 20-question CSV template for human evaluation (supported/correct).

    Args:
        records (list of dict): Generated answer records.
        save_path (Path or str): Destination CSV path.
        n_samples (int): Number of questions to sample (default 20).
        seed (int): Random seed for reproducible sampling.
    """
    rng = random.Random(seed)
    chosen = rng.sample(records, k=min(n_samples, len(records)))
    fieldnames = [
        "qid",
        "question",
        "generated_answer",
        "reference_answer",
        "member1_supported",
        "member1_correct",
        "member2_supported",
        "member2_correct",
    ]
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in chosen:
            writer.writerow(
                {
                    "qid": r["qid"],
                    "question": r["question"],
                    "generated_answer": r["generated_answer"],
                    "reference_answer": r["reference_answer"],
                    "member1_supported": "",
                    "member1_correct": "",
                    "member2_supported": "",
                    "member2_correct": "",
                }
            )


def eval_rag(
    index_dir=DEFAULT_INDEX_DIR,
    results_dir=RESULTS_RAG_DIR,
    num_gen=100,
    seed=42,
    run_generation=True,
    device=None,
):
    """Run retrieval evaluation on all test questions and generation on the first `num_gen`.

    Args:
        index_dir (Path or str): Directory containing saved `embeddings.npy` and `chunks.json`.
        results_dir (Path or str): Output directory (defaults to `results/rag/`).
        num_gen (int): Number of test questions to generate answers for (default 100).
        seed (int): Random seed for human evaluation sampling.
        run_generation (bool): Whether to run Qwen answer generation (set False for retrieval-only).
        device (torch.device or str, optional): Target device for embedder and generator.

    Returns:
        dict: Combined retrieval, generation, and correctness-check metrics.
    """
    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus()
    questions = load_questions("test", corpus)
    retriever = Retriever.from_disk(index_dir=index_dir, device=device)

    check_res = check_rag_correctness(retriever.chunks, retriever.embeddings)

    # Encode all test questions once and retrieve top-20 abstracts
    q_texts = [q["question"] for q in questions]
    q_embs = retriever.embedder.encode(q_texts, batch_size=128, max_length=256)
    rankings = retriever.search_abstracts_batch(q_embs, top_k=20)
    relevant_sets = [q["relevant_ids"] for q in questions]

    retrieval_metrics = evaluate_retrieval(rankings, relevant_sets, ks=(1, 5, 10), max_k=20)
    plot_recall_curve(retrieval_metrics["recall_curve"], res / "rag_recall_curve.png")

    failed_qids = [
        q["qid"]
        for q, r, g in zip(questions, rankings, relevant_sets)
        if hit_at_k(r, g, 10) == 0.0
    ]
    print(
        f"RAG Retrieval ({len(questions)} questions) | "
        f"Hit@1={retrieval_metrics['hit@1']:.4f} | Hit@5={retrieval_metrics['hit@5']:.4f} | "
        f"Hit@10={retrieval_metrics['hit@10']:.4f} | Recall@10={retrieval_metrics['recall@10']:.4f} | "
        f"MRR@10={retrieval_metrics['mrr@10']:.4f}"
    )

    gen_metrics = None
    if run_generation:
        generator = RAGGenerator(device=device)
        subset = questions[:num_gen]
        records = []

        for i, q in enumerate(subset):
            top_chunks = retriever.search_chunks(q_embs[i], top_k=5)
            answer = generator.generate(q["question"], top_chunks, max_new_tokens=256)
            record = {
                "qid": q["qid"],
                "question": q["question"],
                "reference_answer": q["answer"],
                "relevant_ids": q["relevant_ids"],
                "top_chunks": top_chunks,
                "generated_answer": answer,
                "citations": extract_citations(answer, max_passage=len(top_chunks)),
                "is_idk": is_idk(answer),
                "retrieval_hit_at_10": bool(hit_at_k(rankings[i], q["relevant_ids"], 10)),
                "notice": MEDICAL_NOTICE,
            }
            records.append(record)
            if (i + 1) % 20 == 0 or (i + 1) == len(subset):
                print(f"Generated {i + 1}/{len(subset)} answers")

        with open(res / "rag_answers.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        gen_metrics = evaluate_generation(records)
        _save_human_eval_template(records, res / "human_eval_rag_template.csv", n_samples=20, seed=seed)
        print(
            f"RAG Generation ({len(records)} questions) | "
            f"ROUGE-L={gen_metrics['rouge_l']:.4f} | "
            f"Citation Precision={gen_metrics['citation_precision']:.4f} | "
            f"IDK Rate={gen_metrics['idk_rate']:.4f}"
        )

    summary = {
        "data_stats": {
            "num_abstracts": len(corpus),
            "num_chunks": len(retriever.chunks),
            "num_test_questions": len(questions),
            "mean_relevant_abstracts": round(float(np.mean([len(g) for g in relevant_sets])), 2),
        },
        "retrieval": retrieval_metrics,
        "generation": gen_metrics,
        "num_retrieval_failures_at_10": len(failed_qids),
        "sample_failed_qids": failed_qids[:10],
        "correctness_check": check_res,
    }
    (res / "rag_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved RAG metrics and outputs to", res)
    return summary
