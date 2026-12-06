# Methodology

## 1. Problem formulation
*Users:* faculty, curriculum committees. *ML objective:* given two syllabi (A, B) predict (a) an overlap class **Low/Medium/High**
(supervised classification) and (b) a continuous similarity in [0,1] (supervised regression variant). *Input:* pair features built from
the two parsed syllabi. *Output:* ranked similar courses, section-level explanation, novelty score. *Success criteria (set before modelling):*
macro-F1 ≥ 0.75 and clearly above the TF-IDF-cosine baseline; Spearman ≥ 0.8 against human similarity; inter-annotator κ ≥ 0.6.

## 2. Why supervised?
Cosine similarity alone has no notion of "how similar is *too* similar". We learn the mapping from many weak similarity signals
(lexical, semantic, structural, bibliographic) to human judgements. The unsupervised parts (LSA/embeddings, keyword extraction) are
*feature generators*; the decision is made by supervised models trained on human-labelled pairs.

## 3. Pipeline
`ingest.py` (PDF/DOCX/TXT → sections & units) → `preprocess.py` → `features.py::PairFeatureExtractor` (17 pair features) →
`models.py` (baselines, 6+ models, stacking, tuning) → `explain.py` → `novelty.py` → `service.py` → Streamlit/FastAPI.
The deployed object is a scikit-learn `Pipeline([("features", PairFeatureExtractor), ("clf", model)])` saved with joblib.

## 4. Leakage checks (what we actually did)
1. **Split by course, not by pair.** `split_courses` assigns whole courses to train/test (stratified by department). Pairs whose two
   courses sit on different sides are *dropped* (reported as `dropped_cross_split_pairs`), because keeping them leaks one side.
   `train.py` asserts the train/test course sets are disjoint; `tests/test_core.py` re-checks it.
2. **CV is course-grouped too** (`course_folds`): validation pairs have both courses in the held-out fold.
3. **All fitted components live inside the pipeline**: TF-IDF vocabulary/IDF, BM25 document frequencies, LSA/embedding fit, are fitted by
   `PairFeatureExtractor.fit` on training courses only; the extractor is re-fitted inside every CV fold (`cv_features`).
4. **Thresholds of the baselines** are tuned on the training fold only.
5. **Hyper-parameters** are chosen by CV on the training courses; the test set is used once for reporting.
6. **Novelty parameters** (w, τ) are tuned on training courses and validated on held-out test courses.
7. Weak labels (if used) are never in the test set; the gold test set is human-labelled only.
8. The deployment model is refit on *all* labelled pairs **after** evaluation; reported metrics come from the train-only model.

## 5. Features (17)
Lexical: TF-IDF cosine, symmetric BM25. Semantic: document embedding cosine; unit-to-unit best-match mean, top-k mean, fraction of
units with a counterpart. Section-wise TF-IDF cosines (objectives, outcomes, units). Topic/keyword Jaccards. Textbook & prerequisite
overlap. Length ratio, entity overlap, unit-count difference, same-department flag.

## 6. Models and why
| Model | Why it is in the study |
|---|---|
| TF-IDF-cosine threshold, embedding-cosine threshold | Meaningful baselines: what a plain similarity tool does |
| Logistic Regression | Linear, interpretable reference |
| SVM (RBF) | Non-linear margin model on small tabular data |
| Random Forest | Bagging; robust to feature scale/noise |
| Gradient Boosting (+XGBoost/LightGBM if installed) | Boosting; usually best on tabular features |
| MLP | Tests whether a small neural model helps |
| Stacking (LR+RF+GB → LR) | Ensemble that combines complementary inductive biases |

Optimisation: grid search (Random Forest), random search (Gradient Boosting) and Bayesian/TPE with Optuna when installed — all logged in
`reports/tuning_log.csv`. Selection metric: course-grouped CV macro-F1 (classes are imbalanced, so accuracy is not used).

## 7. Novelty score
`novelty = 1 − ( w · weighted-top-k predicted similarity + (1−w) · unit coverage )`, where *unit coverage* is the share of the proposed
course's units that have a counterpart (embedding cosine ≥ τ) in any existing course. w, τ are tuned on training courses and validated on
unseen courses (Spearman against ground-truth novelty). It is transparent: every term can be shown to a committee.

## 8. Evaluation
Macro-F1, per-class P/R, confusion matrix, PR & ROC (one-vs-rest), balanced accuracy; regression: MAE/RMSE/Spearman; ranking:
Precision@5, NDCG@5; paired t-test across CV folds (indicative only: 5 folds); error analysis (`reports/error_analysis.csv` with a
model-based explanation per error); permutation importance / SHAP.
