import csv
import torch
from utils.viz import save_grid
from utils.eurosat import load_eurosat_split, few_label_indices, patchify, unpatchify, CLASS_NAMES
from utils.uhat import load_uhat_characters
from utils.bioasq import load_corpus, load_questions
from utils.config import RESULTS_DIR

RESULTS_STR = RESULTS_DIR / "starter"

if __name__ == "__main__":
    RESULTS_STR.mkdir(parents=True, exist_ok=True)

    # EuroSAT
    x_tr, y_tr = load_eurosat_split("train")
    x_te, y_te = load_eurosat_split("test")
    few = few_label_indices(y_tr)
    p = patchify(x_tr[:8])
    print("EuroSAT train", tuple(x_tr.shape), "test", tuple(x_te.shape))
    print("few-label subset:", len(few), "images; patches per image:", tuple(p.shape))
    assert torch.equal(unpatchify(p), x_tr[:8])
    save_grid(x_tr[:32], str(RESULTS_STR / "eurosat_examples.png"), nrow=8,
        titles=[CLASS_NAMES[i] for i in y_tr[:32]])

    # UHaT characters
    c_tr, l_tr, names = load_uhat_characters(split="train")
    c_te, l_te, _ = load_uhat_characters(split="test", class_names=names)
    print("UHaT train", tuple(c_tr.shape), "test", tuple(c_te.shape), "classes:", len(names))
    print("class names:", names)
    pick = torch.randperm(len(c_tr))[:64]
    save_grid(c_tr[pick], str(RESULTS_STR / "uhat_examples.png"), nrow=8, 
        titles=[names[i] for i in l_tr[pick]])

    # BioASQ
    corpus = load_corpus()
    qs = load_questions("test", corpus)
    print("BioASQ corpus:", len(corpus), "abstracts; test questions:", len(qs))
    print("example:", qs[0]["question"], "| relevant ids:", qs[0]["relevant_ids"][:5])

    # dataset statistics table
    stats = [
        ("EuroSAT", "train images", len(x_tr)),
        ("EuroSAT", "test images", len(x_te)),
        ("EuroSAT", "labelled images used", len(few)),
        ("UHaT", "character classes", len(names)),
        ("UHaT", "train images", len(c_tr)),
        ("UHaT", "test images", len(c_te)),
        ("BioASQ", "abstracts", len(corpus)),
        ("BioASQ", "chunks", ""),
        ("BioASQ", "test questions", len(qs)),
        ("BioASQ", "mean relevant abstracts per test question",
            round(sum(len(q["relevant_ids"]) for q in qs) / len(qs), 2)),
    ]
    with open(RESULTS_DIR / "dataset_stats.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "statistic", "value"])
        writer.writerows(stats)
    print("saved", RESULTS_DIR / "dataset_stats.csv")
