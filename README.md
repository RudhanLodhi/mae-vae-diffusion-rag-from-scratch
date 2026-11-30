# mae-vae-diffusion-rag-from-scratch

Four generative models from scratch, unified in one web application.

---

## The Four Projects

| Part | Topic | What It Does | Dataset |
| :--- | :--- | :--- | :--- |
| **A** | **Masked Autoencoder (MAE)** | Pretrains an asymmetric ViT encoder–decoder on 64×64 satellite tiles with 75% random patch masking (loss on masked patches only), then trains a linear classifier on only 16 labelled images per class (160 total). | [EuroSAT RGB](https://huggingface.co/datasets/blanchon/EuroSAT_RGB) (10 land-cover classes) |
| **B** | **Variational Autoencoder (VAE)** | Learns a 16-D latent space over 28×28 grayscale handwritten Urdu characters using a convolutional encoder–decoder, reparameterisation trick, and negative ELBO (BCE + closed-form KL). Supports reconstruction, random sampling, and latent interpolation. | [UHaT](https://zenodo.org/records/3670611) (40 character classes) |
| **C** | **Diffusion (DDPM)** | Class-conditioned Denoising Diffusion Probabilistic Model (`T = 1000` linear noise schedule, `diffusers.UNet2DModel` from random init) that generates handwritten Urdu characters from pure noise given a character label. | [UHaT](https://zenodo.org/records/3670611) (40 character classes) |
| **D** | **Retrieval-Augmented Generation (RAG)** | Chunks 40.2k PubMed abstracts (≤150 words, 30-word overlap), builds a mean-pooled L2-normalised embedding index (`all-MiniLM-L6-v2`), retrieves top-k abstracts, and generates cited answers with `Qwen/Qwen2.5-1.5B-Instruct`. Evaluates retrieval (`Hit@k`, `Recall@k`, `MRR@10`) and generation (`ROUGE-L`, citation precision, human eval). | [BioASQ mini](https://huggingface.co/datasets/enelpol/rag-mini-bioasq) (707 test questions) |

> **Medical Content Notice (Part D):** Answers are generated from PubMed research abstracts for learning purposes only. *For educational use only. Not medical advice.*

---

## Repository Structure

```text
.
├── data/                # Local datasets (e.g. data/uhat/; gitignored, not pushed)
├── utils/               # Data loaders, shared config, visualization helpers
│   ├── eurosat.py       # EuroSAT RGB loader, few-label indices, patchify/unpatchify
│   ├── uhat.py          # UHaT character loader (28x28 white-on-black)
│   ├── bioasq.py        # BioASQ corpus and question-answer-passages loaders
│   ├── viz.py           # Image grid saving utility
│   └── config.py        # Paths, dotenv/HF token, checkpoint locations
├── scripts/             # Entry points
│   ├── check_starter.py # Sanity check script for all three datasets
│   ├── train.py         # Unified training CLI (`--part mae|vae|diffusion|rag`)
│   ├── eval.py          # Unified evaluation CLI
│   └── train_modal.py   # Runs training/eval on a Modal GPU
├── part_a_mae/          # Part A: MAE model, pretraining, reconstructions, few-label classifier
├── part_b_vae/          # Part B: VAE model, training, reconstructions, samples, interpolation
├── part_c_diffusion/    # Part C: DDPM noise schedule, training, sampling
├── part_d_rag/          # Part D: chunking, embedding index, search, metrics, generation, eval
├── results/             # Figures, tables, rag_answers.jsonl, human_eval.csv, analysis.md, samples.md
│   └── starter/         # Example grids saved by scripts/check_starter.py
├── app/                 # Unified FastAPI web app with 4 tabs
│   ├── app.py           # Routes (`uvicorn app.app:app`)
│   ├── services.py      # Lazy model registry + inference helpers
│   ├── render.py        # Tensor -> base64 PNG contact sheets
│   ├── templates/       # index.html (nav bar with one icon per tab)
│   └── static/          # style.css, app.js
├── modal_app.py         # Modal deployment of the web app (volume-backed checkpoints)
├── requirements.txt     # Python dependencies
└── README.md            # Setup, run instructions, correctness checks, and weight links
```

---

## How to Run

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Datasets

- **EuroSAT** and **BioASQ** download automatically from Hugging Face on first run.
- **UHaT**: Download `data.zip` from [Zenodo](https://zenodo.org/records/3670611) (or [Kaggle](https://www.kaggle.com/datasets/hazrat/uhat-urdu-handwritten-text-dataset)) and unzip it into `data/uhat/` at the repository root.
- Note: `data/` is listed in `.gitignore` so local datasets are not committed or pushed to GitHub.

### 3. Verify Starter Code (Task 0)

Run from inside `scripts/`:

```bash
cd scripts
python check_starter.py
```

This prints dataset shapes/counts and saves `results/starter/eurosat_examples.png` and `results/starter/uhat_examples.png`. The recorded output is in [`results/starter/task0_output.txt`](results/starter/task0_output.txt).

### 4. Training & Evaluation

Run from the repository root so the `utils/` and `part_*` packages import cleanly:

```bash
python -m scripts.train --part mae          # pretrain + few-label classifier
python -m scripts.train --part vae
python -m scripts.train --part diffusion
python -m scripts.train --part rag          # chunk + embed BioASQ into checkpoints/rag_index/
python -m scripts.eval  --part mae          # writes figures/metrics into results/
python -m scripts.eval  --part vae
python -m scripts.eval  --part diffusion
python -m scripts.eval  --part rag          # retrieval metrics + 100 generated answers
```

Checkpoints are written to `checkpoints/`: `mae.pt`, `mae_clf.pt`, `vae.pt`,
`diffusion.pt`, and `rag_index/{chunks.json,embeddings.npy}`.

### 5. Web App (local)

The unified four-tab studio is in `app/` — FastAPI on the server, vanilla JS on the
client, no build step.

```bash
uvicorn app.app:app --port 8000
```

Open <http://localhost:8000>. The four tabs:

- **Satellite (MAE):** pick a EuroSAT test tile → masked input, reconstruction, and the
  few-label classifier's reading with class probabilities.
- **Handwriting (VAE):** draw 64 samples from `N(0, I)`, then slide along the latent walk
  between two chosen characters.
- **Diffusion (DDPM):** pick one of the 40 Urdu characters and generate 8 samples.
- **Evidence (RAG):** ask a biomedical question → grounded answer, the cited passages with
  their abstract ids, and the medical notice.

Set `APP_DISABLE_GENERATOR=1` to run the RAG tab in retrieval-only mode (handy on a CPU-only
laptop). If a checkpoint is missing, that tab disables itself with a hint instead of failing.

### 6. Web App on Modal (GPU)

`modal_app.py` serves the same FastAPI app on an L4 with the checkpoints read from the
`mae-vae-diffusion-rag-from-scratch` volume. The volume is mounted at `/vol` and the
project's `checkpoints/`, `data/`, and `results/` folders are linked to it, so the
checkpoints uploaded with

```bash
modal volume put --force mae-vae-diffusion-rag-from-scratch ./checkpoints /checkpoints
```

are used directly (`/vol/checkpoints/...`). Deploy with:

```bash
modal serve modal_app.py     # dev endpoint, live-reloads on file changes
modal deploy modal_app.py    # persistent public endpoint
```

On first boot the app preloads MAE, VAE, DDPM, MiniLM, and Qwen2.5-1.5B (cached under
`/vol/hf`), so the first deployment takes a few minutes. Set `PRELOAD=0` in the image env
to skip warmup. The first MAE request downloads the EuroSAT test split into
`/vol/data/eurosat` and commits it back to the volume.


---

## Results

The required result tables and qualitative write-ups are in:

- [`results/tables.md`](results/tables.md) — Tables 1–5 in the assignment layout.
- [`results/tables/`](results/tables/) — the same tables as CSV files.
- [`results/analysis.md`](results/analysis.md) — answers to analysis questions E.1–E.7.
- [`results/samples.md`](results/samples.md) — five RAG examples with answers, cited passages and reference answers.
- [`results/human_eval.csv`](results/human_eval.csv) — RAG review sheet plus the 40-character diffusion blind-test sheet. Human judgement columns are intentionally blank until the blind test/review is completed.
- [`results/human_eval_diffusion_key.csv`](results/diffusion/diffusion_samples.pnghuman_eval_diffusion_key.csv) — answer key mapping the blinded diffusion sheet to the generated character labels. Keep it separate while scoring.
- `results/mae/mae_metrics.json`, `results/vae_history.json`, `results/diffusion_history.json`, `results/rag/rag_metrics.json` — raw metrics.
- `results/rag/rag_answers.jsonl` — 100 generated RAG answers with retrieved chunks.

Key image results: MAE few-label accuracy **54.70%**, VAE test negative ELBO
**131.08 = 106.39 + 24.70 nats**, and DDPM test noise MSE **0.02243**.

---

## Trained Weights

Local checkpoints are ignored by Git (`checkpoints/` is in `.gitignore`). The weights are
hosted on Hugging Face at
**[Muhammad-Huzzaifa/mae-vae-diffusion-rag-from-scratch](https://huggingface.co/Muhammad-Huzzaifa/mae-vae-diffusion-rag-from-scratch)**.

The files used for the reported results are:

- **Part A (MAE):** `checkpoints/mae.pt` (encoder + decoder) and `checkpoints/mae_clf.pt` (linear classifier)
- **Part B (VAE):** `checkpoints/vae.pt`
- **Part C (DDPM):** `checkpoints/diffusion.pt`
- **Part D (Chunk Index):** `checkpoints/rag_index/`

Download them into `checkpoints/` (the web app and evaluation scripts expect that layout):

```bash
huggingface-cli download Muhammad-Huzzaifa/mae-vae-diffusion-rag-from-scratch \
    --local-dir checkpoints
```

---

## Correctness Checks

The Section 3.6 checks pass; the stored evidence is in
`results/mae/mae_metrics.json` and `results/rag/rag_metrics.json`.

### MAE

```text
masked patches per image : 48 / 64
visible-perturbation loss delta : 0.0
masked-perturbation loss delta  : 1.009759
status : PASSED
```

Every image masks exactly 48 of 64 patches, and changing visible patches does not change
the loss while changing masked patches does.

### VAE

The closed-form KL term is a sum of `0.5 * (mu^2 + exp(logvar) - logvar - 1)`. Each
summand is `>= 0` because `exp(x) - x - 1 >= 0`, so the KL term is never negative.
At `mu = 0, logvar = 0`:

```text
KL(mu=0, logvar=0) = 0.0000
min KL over 1000 random (mu, logvar) draws = 8.6425
number of negative KL values = 0
```

### DDPM

With `T = 1000`, `beta` linear from `1e-4` to `0.02`:

```text
alpha_bar_T = 4.0358e-05
```

This is close to `4e-5`, so `x_T` is almost pure noise. The t = 999 panel of
`results/diffusion_progression.png` shows a noise-like image before denoising.

### RAG

```text
max chunk words : 150 (limit 150)
max embedding norm error : 0.0
perfect-retriever Hit@1 / Hit@5 / Hit@10 : 1.0 / 1.0 / 1.0
perfect-retriever Recall@1 / Recall@5 / Recall@10 : 1.0 / 1.0 / 1.0
perfect-retriever MRR@10 : 1.0
status : PASSED
```

### App screenshots

| MAE (`/#mae`) | VAE (`/#vae`) |
| :---: | :---: |
| ![MAE](./results/frontend1_mae.png) | ![VAE](./results/frontend2_vae.png) |

| Diffusion (`/#diffusion`) | RAG (`/#rag`) |
| :---: | :---: |
| ![Diffusion](./results/frontend3_diffusion.png) | ![RAG](./results/frontend4_rag.png) |

---

**Trained weights:** https://huggingface.co/Muhammad-Huzzaifa/mae-vae-diffusion-rag-from-scratch
