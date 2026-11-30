# Results tables

All values below are taken from the files in `results/` and the reported training/evaluation
logs. Machine-readable copies are in `results/tables/`.

## Table 1 — Data

| Dataset | Statistic | Value |
| :--- | :--- | ---: |
| EuroSAT | train / test images | 16,200 / 5,400 |
| EuroSAT | labelled images used | 160 (16 per class) |
| UHaT | character classes | 40 |
| UHaT | train / test images | 28,328 / 4,747 |
| BioASQ | abstracts / chunks / test questions | 40,181 / 79,332 / 707 |
| BioASQ | mean relevant abstracts per test question | 8.66 |

Source: `results/dataset_stats.csv`, `results/rag/rag_metrics.json`.

## Table 2 — Training

| Model | Parameters | Final training loss | Time / GPU |
| :--- | ---: | ---: | :--- |
| MAE (encoder + decoder) | 3,173,248 | 0.005802 (masked-patch MSE) | 481.7 s / Tesla T4 |
| VAE | 220,385 | 130.85 (negative ELBO, nats/image) | 21.9 s / A100-40GB |
| DDPM U-Net | 4,028,353 | 0.02293 (`L_simple` MSE) | 443.3 s / A100-40GB |

Sources: `results/mae/mae_history.json`, `results/vae_history.json`,
`results/diffusion_history.json`, and the reported run log
(`220,385/130.85/21.9s/A100-40GB`, `4,028,353/0.02293/443.3s/A100-40GB`).
The MAE run recorded in `mae_history.json` used a Tesla T4; the VAE and DDPM times are
from the A100-40GB run log.

## Table 3 — Image results

| Metric | Value |
| :--- | ---: |
| MAE few-label classifier: test accuracy | **54.70%** (2,954 / 5,400; chance 10%) |
| VAE: test negative ELBO | **131.08** = 106.39 (reconstruction) + 24.70 (KL) nats |
| Diffusion: blind test, member 1 correct (of 40) | pending human scoring |
| Diffusion: blind test, member 2 correct (of 40) | pending human scoring |
| Diffusion: images where both members agreed (of 40) | pending human scoring |

Supplementary: DDPM test noise-prediction MSE = **0.02243**.
Sources: `results/mae/mae_metrics.json`, VAE evaluation output, diffusion evaluation
output, `results/human_eval.csv`.

## Table 4 — Retrieval

| Hit@1 | Hit@5 | Hit@10 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6223 | 0.8161 | 0.8614 | 0.6223 | 0.5863 | 0.6024 | 0.7061 |

Source: `results/rag/rag_metrics.json` (all 707 test questions).

## Table 5 — Generation (100 questions)

| Metric | Value |
| :--- | ---: |
| ROUGE-L | 0.2796 |
| Citation precision | 0.7843 (40 valid citations / 51 total) |
| “I don't know” rate | 0.06 (6 / 100) |
| Human: supported, member 1 / member 2 (of 20) | pending human scoring |
| Human: correct, member 1 / member 2 (of 20) | pending human scoring |

Source: `results/rag/rag_metrics.json`; the 20-question human-review sheet is in
`results/human_eval.csv` (rows with `section=rag`).

> Human-evaluation cells are intentionally blank. No member guesses or human
> supported/correct labels were present in `results/`, so they have not been invented.
> The diffusion sheet is in `results/human_eval.csv`; its answer key is kept separately
> in `results/human_eval_diffusion_key.csv` so the test stays blind.
