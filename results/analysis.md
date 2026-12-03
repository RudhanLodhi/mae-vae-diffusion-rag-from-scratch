# Analysis

All numbers below are read from the artefacts in `results/`, including the completed
human evaluation and blind-recognition scores in `results/human_eval.csv`.

## E.1 Why does MAE mask 75% when BERT masks only 15%?

A natural image is spatially redundant. A masked 8×8 tile usually shares colour,
texture and structure with its visible neighbours, so a high masking ratio still leaves
enough context to infer the missing content. Language is much less redundant: removing
15% of the tokens already destroys a large part of the syntactic and semantic signal,
and removing 75% would make the task under-determined. The asymmetric MAE also benefits
from a high ratio computationally, because the encoder sees only 16 of 64 patches.

The reconstructions in `results/mae/mae_reconstructions.png` show what the model had to
learn. It recovers the broad layout — field boundaries, road lines, water/vegetation
colour — but not the exact pixels. The masked input row is mostly grey; the reconstruction
row is smooth and blurry, while the original row contains sharp field edges and texture.
That is the expected behaviour: the model learns global scene structure and low-frequency
appearance, not a memorised copy of each tile.

## E.2 Which classes does the 160-label classifier confuse?

Test accuracy is **54.70%** (2,954/5,400), well above the 10% chance level. The largest
off-diagonal entries of the confusion matrix are:

| True class | Predicted class | Count |
| :--- | :--- | ---: |
| SeaLake | Pasture | 147 |
| AnnualCrop | PermanentCrop | 142 |
| Residential | HerbaceousVegetation | 133 |
| River | Highway | 130 |
| PermanentCrop | HerbaceousVegetation | 122 |
| HerbaceousVegetation | Residential | 99 |
| Highway | River | 94 |

Per-class recall is lowest for **Highway (28.0%)**, **River (42.3%)**,
**AnnualCrop (42.8%)**, **HerbaceousVegetation (50.3%)** and **SeaLake (51.2%)**.
These are plausible confusions from 64×64 tiles. AnnualCrop and PermanentCrop are both
cultivated fields with similar row/plot textures; Residential and HerbaceousVegetation
both contain green/soil mixtures at this scale; River and Highway are both narrow linear
structures crossing the tile; and SeaLake can share flat blue-green/vegetation boundaries
with Pasture. With only 16 labelled examples per class, the linear probe cannot learn the
fine boundaries between these visually similar land-cover types.

## E.3 How did the VAE loss terms change, and what if KL were removed?

Averaged per image, the training terms moved as follows over 30 epochs
(`results/vae_history.json`, plotted in `results/vae_loss.png`):

| Term | Epoch 1 | Epoch 30 | Change |
| :--- | ---: | ---: | ---: |
| Reconstruction BCE | 202.13 | 105.83 | −96.30 |
| KL divergence | 14.83 | 25.02 | +10.19 |
| Negative ELBO | 216.95 | 130.85 | −86.10 |

The reconstruction term falls steeply at first and then more slowly, while the KL term
*rises*. This is the usual VAE trade-off: early in training the decoder is weak and the
posterior stays close to the prior; as the decoder improves, the encoder starts using the
latent dimensions to preserve information, so KL grows. Reconstruction still dominates
the objective. On the test split the final total is **131.08 = 106.39 + 24.70 nats**.

If the KL term were removed, there would be no pressure on the encoder to place codes
near `N(0, I)`. The encoder could use an arbitrary, widely spread or shifted latent
distribution, and the decoder would only be trained on those codes. Sampling
`z ~ N(0, I)` would then land in regions the decoder never saw, producing blurry,
incoherent or empty characters; interpolation between two means could also pass through
undefined regions. The KL term is what makes the prior a usable generator, not just a
regulariser.

## E.4 VAE vs diffusion: which samples are sharper?

The diffusion samples in `results/diffusion_samples_all_classes.png` and
`results/diffusion_samples.png` are visibly sharper than the VAE samples in
`results/vae_samples.png`. The VAE samples are soft grey blobs with fuzzy stroke
boundaries; the DDPM samples are high-contrast white strokes on black, with cleaner
loops and endpoints (though some are fragmented or have stray marks).

The reason is the objective. The VAE decoder is trained with a per-pixel Bernoulli
cross-entropy and a single stochastic latent draw per image; averaging pixel
probabilities under a Gaussian bottleneck produces blur, and the KL term limits how much
detail the 16-D code can carry. DDPM instead learns a noise-conditioned denoising model
and generates by repeatedly removing noise. It models the data distribution directly,
without a low-dimensional Gaussian bottleneck, and each reverse step refines
high-frequency structure. This is consistent with the lecture comparison: likelihood
training with a decoder tends to produce blurry conditional means, while score/noise
prediction with iterative sampling produces sharper samples.

## E.5 Which characters does diffusion write worst?

From a visual inspection of `results/diffusion_samples_all_classes.png`, the weakest
rows are the characters whose identity depends on small dots or on a subtle variation of
a shared base stroke: **haa1 / haa2 / haa3**, **zhaa**, **zwaa**, **zwaad**, **ttaa** and
**hamza**. The model often draws the main loop or bowl correctly but drops, merges or
misplaces the distinguishing dots. As a result these samples resemble other characters:
the three haa forms resemble one another, zhaa/zwaa/zwaad resemble the raa/zaa/zaal
family, ttaa resembles taa, and hamza resembles ayn. A few samples, such as bari yaa and
ttaa, also touch or cross the image border, which creates a stray vertical/horizontal
stroke.

In the blind recognisability test (`results/human_eval.csv`), both members scored **34 / 40 (85.0%)**
and agreed on **32 / 40 (80.0%)** images, with most errors concentrated on these dot-dependent
and visually similar forms.

## E.6 Three retrieval failures

There are **98 questions with no relevant abstract in the top 10** over all 707 test
questions (`num_retrieval_failures_at_10` in `results/rag/rag_metrics.json`); 14 of the
first 100 generation questions failed. Three examples:

1. **qid 4213 — “Is capmatinib effective for glioblastoma?”** (relevant abstract
   `31776899`). The top 10 contained general glioblastoma treatment papers
   (`18366283`, `18035958`, `22413865`) and a capmatinib review focused on lung cancer
   (`32557339`), but not the relevant combination trial. The retriever matched the
   disease and the drug separately; the relevant abstract is about a specific
   capmatinib + buparlisib trial in PTEN-deficient glioblastoma and does not repeat the
   query terms strongly enough to outrank generic “glioblastoma” chunks. The generator
   did **not** abstain: it answered “Yes, capmatinib is effective for glioblastoma. [3]”.
   Passage [3] only says capmatinib is approved for MET-exon-14-skipping lung cancer and
   that glioblastoma development is ongoing, so the answer is not supported and is wrong.

2. **qid 4456 — “What is F105-P?”** (relevant abstract `15908939`). This is a short
   entity-name query. The top chunks were unrelated papers about ACVR1 mutations,
   driver-gene databases, cholesterol probes and iron export (`26058333`, `24214964`,
   `30258093`, `23943237`, `29059618`). The embedding has little context to match and
   apparently latches onto “F105”/“FP” character fragments. The generator correctly said
   “I do not know based on the provided passages”, so no unsupported answer was produced.

3. **qid 3886 — “What is the mode of administration of AZD8601?”** (relevant abstract
   `32438492`). The retrieved chunks concern AZD0530 and AZD3759, plus unrelated
   administrative/ERAD papers (`20356359`, `25874001`, `16573238`). Rare drug codes are
   hard for a sentence encoder: AZD8601 is not distinguished from other AZD identifiers,
   and the single relevant abstract is not retrieved. The generator abstained with
   “I do not know based on the provided passages.”

## E.7 Why is Recall@k lower than Hit@k?

Hit@k is a binary per-question indicator: it is 1 as soon as *at least one* relevant
abstract appears in the top k. Recall@k is a fraction:
`|top_k ∩ R_q| / min(k, |R_q|)`. A question has on average **8.66** relevant abstracts,
so finding one of them gives Hit@k = 1 but Recall@k can be only 1/5 or 1/10. A perfect
Hit score therefore does not imply that most of the relevant set was retrieved.

Recall can even decrease as k grows when the denominator `min(k, |R_q|)` increases faster
than the number of newly found relevant abstracts. That is what happens here between
k = 1 and k = 5: Recall@1 = 0.6223, Recall@5 = 0.5863, while Hit@5 = 0.8161. By k = 10,
Recall@10 = 0.6024 and Hit@10 = 0.8614. Hit@k is monotone non-decreasing by construction;
Recall@k is not, and it is always bounded by the fraction of the relevant set that can fit
into k.
