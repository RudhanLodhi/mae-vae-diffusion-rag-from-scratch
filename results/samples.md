# Qualitative RAG samples

**Medical notice: For educational use only. Not medical advice.**

These examples are taken directly from `results/rag/rag_answers.jsonl` (first 100 test
questions). Passage numbers in square brackets are the numbers used by the generator;
they correspond to the five retrieved chunks, in rank order.

---

## 1. Correct answer with a relevant citation — qid 2791

**Question:** Is erythropoietin effective for treatment of amyotrophic lateral sclerosis?

**Reference answer:** No, erythropoietin is not effective for treatment of amyotrophic
lateral sclerosis.

**Generated answer:** No, erythropoietin (EPO) is not effective for treating amyotrophic
lateral sclerosis (ALS). [1]

**Cited passage [1] — abstract 25886781** (retrieval rank 1, score 0.5923):

> OBJECTIVE: The choice of adequate proxy for long-term survival ... in randomised
> clinical trials (RCT) assessing disease-modifying treatments for amyotrophic lateral
> sclerosis (ALS) is a key issue. ... METHODS: Analyses were performed on data from the
> recombinant human erythropoietin RCT that failed to demonstrate differences between
> groups for both primary and secondary outcomes. ...

**Assessment:** Retrieval found a relevant abstract in the top 10. The answer agrees with
the reference, and the cited passage supports “not effective” by reporting that the EPO
trial failed to show differences. This is a supported and correct answer.

---

## 2. Retrieval succeeded but the generated answer is wrong — qid 1156

**Question:** Is armodafinil used for treatment of insomnia?

**Reference answer:** No, armodafinil is not used for treatment of insomnia. Armodafinil
is a wakefulness-promoting medication. Its efficacy and tolerability have been established
in patients with excessive sleepiness associated with treated obstructive sleep apnea,
shift work disorder, or narcolepsy.

**Generated answer:** Yes, armodafinil is used for the treatment of insomnia. [1]

**Cited passage [1] — abstract 18596995** (retrieval rank 1, score 0.7735):

> Armodafinil is the (R)-enantiomer of the wakepromoting compound modafinil ... Armodafinil
> ... was approved in June 2007 for the treatment of excessive sleepiness associated with
> narcolepsy, obstructive sleep apnea syndrome and shift work disorder ... The safety
> profile is consistent with that of modafinil ...

**Assessment:** Retrieval succeeded; the top-10 set contains the relevant abstracts. The
answer is nevertheless wrong: the passage lists excessive sleepiness, narcolepsy, sleep
apnea and shift-work disorder as indications, not insomnia. In the retrieved set insomnia
appears as an *adverse event*, not as a treated condition. The generator inverted the
relation, so the answer is neither supported nor correct even though citation precision
counts [1] as a valid citation.

---

## 3. Retrieval failure with a confident wrong answer — qid 4213

**Question:** Is capmatinib effective for glioblastoma?

**Reference answer:** No. Combination of capmatinib buparlisib resulted in no clear
activity in patients with recurrent PTEN-deficient glioblastoma.

**Generated answer:** Yes, capmatinib is effective for glioblastoma. [3]

**Retrieved top-5 abstract ids:** 18366283, 18035958, 32557339, 22413865, 23363814.
The relevant abstract **31776899** is not in the top 10.

**Cited passage [3] — abstract 32557339** (retrieval rank 3, score 0.6591):

> Capmatinib (Tabrecta™) is an oral, small molecule mesenchymal-epithelial transition
> (MET) inhibitor ... for the treatment of lung cancer. ... In May 2020, oral capmatinib
> received its first global approval in the USA for the treatment of adults with
> metastatic non-small cell lung cancer (NSCLC) ... Clinical development for the treatment
> of glioblastoma ... is ongoing in several countries.

**Assessment:** This is a retrieval failure: the retriever matched “capmatinib” and
“glioblastoma” separately, and the top chunks are general glioblastoma reviews plus a
capmatinib lung-cancer review. The passage only says glioblastoma development is ongoing;
it does not report efficacy. The generated “Yes” is therefore unsupported and contradicts
the reference answer, which reports no clear activity in the relevant trial.

---

## 4. Retrieval failure and a correct abstention — qid 4456

**Question:** What is F105-P?

**Reference answer:** F105-P is a protamine-antibody fusion protein designed to deliver
siRNA to HIV-infected or envelope-transfected cells. In specific, it was designed with the
protamine coding sequence linked to the C terminus of the heavy chain Fab fragment of an
HIV-1 envelope antibody.

**Generated answer:** I do not know based on the provided passages.

**Retrieved top-5 abstract ids:** 26058333, 24214964, 30258093, 23943237, 29059618.
The relevant abstract **15908939** is not in the top 10.

**Cited passages:** none.

**Example retrieved text (abstract 30258093, rank 3):**

> ... with a genetic mutation of cholesterol transporting protein NPC1, exhibited strong
> and fast FP-5 signal in the endo/lysosomal compartment, co-localizing with filipin
> staining of cholesterol. ...

**Assessment:** The query is a short, rare entity name. The retriever returned papers
about ACVR1 mutations, driver-gene databases, a cholesterol probe and iron export, which
share character fragments but not the requested concept. The generator correctly refused
to answer, so the abstention is appropriate even though retrieval failed.

---

## 5. Retrieval failure on a rare drug code — qid 3886

**Question:** What is the mode of administration of AZD8601?

**Reference answer:** AZD8601 is administered intradermally.

**Generated answer:** I do not know based on the provided passages.

**Retrieved top-5 abstract ids:** 20356359, 25874001, 16573238, 8371833, 27928026.
The relevant abstract **32438492** is not in the top 10.

**Cited passages:** none.

**Example retrieved text (abstract 25874001, rank 2):**

> ... a 4-week Phase Ib multiple ascending dose, randomized, double-blind,
> placebo-controlled trial of AZD0530 in AD patients ... Primary endpoints were safety,
> tolerability, and cerebrospinal fluid (CSF) penetration of AZD0530 ...

**Assessment:** The retriever confused AZD8601 with other AZD-prefixed compounds such as
AZD0530 and AZD3759, and the remaining chunks are unrelated. The single relevant abstract
was not retrieved. The generator abstained, which is safer than guessing an administration
route, but the user still receives no answer because retrieval failed.
