# Viva preparation (keep extending; each member answers every question)
**Why is this a supervised problem?** We learn pair → overlap label from human-annotated pairs; embeddings/LSA are only feature generators.
**Why a pair-based formulation?** Similarity is a relation between two documents; features describe the pair, so one model scores any new syllabus against every existing one.
**What is your baseline and why?** TF-IDF cosine with two thresholds tuned on the training fold – it is what a plain similarity tool does; beating it shows the learned model adds value.
**How did you prevent leakage?** Split by course, grouped CV, TF-IDF/BM25/embedding fitted in the training fold only, thresholds tuned on train, test used once, asserts + unit test (METHODOLOGY §4).
**Why drop cross-split pairs?** A pair with one training course and one test course would let the model see half of the test pair.
**Why macro-F1, not accuracy?** Classes are imbalanced (High is rare); macro-F1 weights classes equally.
**Why does gradient boosting beat logistic regression here?** Interactions between lexical and semantic signals are non-linear; boosting captures them on small tabular data. Differences among tree ensembles are within CV noise (p≈0.24).
**What does TF-IDF/BM25 do?** TF-IDF weights words by rarity; BM25 adds term-frequency saturation and length normalisation. Both capture lexical overlap; embeddings capture paraphrase.
**How is the novelty score defined and validated?** 1 − (w·top-k similarity + (1−w)·unit coverage); tuned on training courses, validated by Spearman against ground-truth novelty on unseen courses.
**What is SHAP / how did you explain a prediction?** Per-prediction feature attribution (permutation/occlusion fallback if SHAP not installed); plus a unit-by-unit alignment matrix showing which sections overlap.
**What are the limitations?** See LIMITATIONS.md (label subjectivity, depth vs topic, domain shift, corpus-relative novelty).
**What would you do with more time?** Cross-encoder fine-tuning on pairs, OCR for scans, active learning for annotation, calibration of probabilities.
> Add 3 questions per component after you finish it (Python details of `PairFeatureExtractor`, `course_folds`, the CV loop, tuning, the Streamlit flow).
