# 📚 AI-Based Syllabus Similarity & Curriculum Novelty Detection System
*INT395 Supervised Learning · Project 19*

Upload a proposed syllabus → get **ranked similar courses**, a **section-level overlap explanation**, a **novelty score**, charts and a
downloadable **committee report**. The core is a **supervised model on syllabus pairs** (Low / Medium / High overlap + a continuous
similarity), compared against TF-IDF and embedding-cosine baselines.

> ## ⚠️ Read this first — the bundled data is SYNTHETIC
> `data/raw/syllabi/` contains **160 synthetic demo syllabi** and `data/processed/pairs.csv` has labels derived from their hidden topic sets
> (+6 % simulated annotator noise). They exist so the pipeline, app and tests run end-to-end. **The numbers below are demo numbers, not
> research results.** Replace them with real syllabi and human labels (steps below) before submitting. The rubric asks for a real,
> cited, non-toy dataset and forbids fabricated data.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py                  # ~3–5 min on demo data; writes models/bundle.joblib and reports/
streamlit run app/streamlit_app.py       # faculty dashboard
uvicorn app.api:app --reload             # optional REST API, docs at /docs
python -m pytest -q                      # unit tests
```
Everything runs without the optional packages: without `sentence-transformers` it uses a TF-IDF+LSA embedder, without `shap` it uses
permutation/occlusion attribution, without `xgboost/lightgbm/optuna` it skips those models/searches (the logs say so). **For your final
run install them all** (`requirements.txt`) so the study includes SBERT embeddings, SHAP, XGBoost/LightGBM and Bayesian optimisation.

## Going from demo to the real project
1. **Collect 300+ syllabi** (own university with permission, MIT OCW, public catalogues). Save as `data/raw/syllabi/<DEPT><NUM>.pdf|docx|txt`
   (the file stem is the course id; the letters become the department). Fill `data/DATA_SOURCES.md`.
2. Delete the demo `.txt` files, `data/raw/_demo_truth.json` and `data/processed/pairs.csv`.
3. `make annotate` → three members label the sheet independently using `docs/ANNOTATION_RUBRIC.md` → `make aggregate` (prints Fleiss/Cohen κ, writes `pairs.csv`).
4. `make eda && make train`, then read `reports/` and write your own interpretation into `docs/`.
5. Optional: add `data/processed/novelty_ratings.csv` (`course_id,rating`) to validate the novelty score against human judgement.

## What is implemented (maps to the rubric)
| Rubric item | Where |
|---|---|
| Problem formulation, success criteria | `docs/METHODOLOGY.md` §1 |
| Dataset, sources, limitations | `data/DATA_SOURCES.md`, `docs/LIMITATIONS.md` |
| EDA (length, units, missing sections, outliers, class balance, top terms, t-SNE) | `src/eda.py` → `reports/figures/eda_*.png`, `reports/eda_summary.json` |
| Preprocessing & 17 engineered pair features | `src/preprocess.py`, `src/ingest.py`, `src/features.py` |
| Baselines + 6–8 models + stacking, justified | `src/models.py`, `docs/METHODOLOGY.md` §6 |
| Hyper-parameter optimisation (grid, random, Bayesian) | `src/models.py`, `reports/tuning_log.csv` |
| Evaluation: macro-F1, PR/ROC, confusion, regression, ranking, significance | `train.py`, `reports/*.csv`, `reports/figures/` |
| Error analysis with per-error explanation | `reports/error_analysis.csv` |
| Explainability (global + local + section alignment) | `src/explain.py`, app tab "Why similar?" |
| Leakage prevention (course-grouped split & CV, fitted-in-pipeline) | `docs/METHODOLOGY.md` §4, `tests/` |
| Reproducible pipeline | `Pipeline([features, clf])` saved via joblib; `train.py` regenerates it |
| Deployment | `app/streamlit_app.py`, `app/api.py`, `docs/DEPLOYMENT.md` |
| Novelty score + validation | `src/novelty.py`, `train.py` §10 |
| Viva preparation | `docs/VIVA_PREP.md` |

## Demo-data results (synthetic — do not quote as findings)
Course-grouped hold-out: 121 train / 39 test courses, 188 test pairs (1,236 cross-split pairs dropped to avoid leakage).

| Model | CV macro-F1 (5 folds) | Test macro-F1 |
|---|---|---|
| TF-IDF cosine + thresholds (baseline) | 0.641 ± 0.113 | 0.665 |
| Embedding (LSA) cosine + thresholds (baseline) | 0.657 ± 0.119 | 0.670 |
| Logistic Regression / SVM / MLP | 0.851 / 0.826 / 0.823 | – |
| Random Forest / Gradient Boosting / Stacking | 0.899 / 0.896 / 0.891 | – |
| **Gradient Boosting (random-search tuned)** | **0.905 ± 0.066** | **0.899** (ROC-AUC 0.949) |

Regression variant: test Spearman 0.967, MAE 0.012. Novelty score vs ground-truth novelty on unseen courses: Spearman 0.83.
The tuned model beats the best baseline significantly (paired t-test p≈0.004) but **not** the next-best model (p≈0.24), so the honest
statement is "tree ensembles ≫ baselines; differences among tree ensembles are within noise". Only a handful of features carry the signal
(see `reports/feature_importance.csv`) because the synthetic data is easy; real syllabi will be much noisier.

## Repository layout
```
app/        streamlit_app.py (dashboard) · api.py (FastAPI)
src/        ingest · preprocess · embeddings · features · models · novelty · explain · service · report · eda
scripts/    make_demo_data.py (DEMO) · make_annotation_sheet.py · aggregate_annotations.py (κ)
notebooks/  01_eda · 02_features · 03_modeling · 04_explainability (thin, call src/)
tests/      test_core.py   docs/  methodology, limitations, viva prep, team, deployment, rubric
reports/    figures, comparison/tuning tables, results.json, sample_report.html
```

## Acknowledgements
scikit-learn, pandas, NumPy, SciPy, Matplotlib, Seaborn, Streamlit, Plotly, FastAPI, pypdf, python-docx; optional: Sentence-Transformers
(all-MiniLM-L6-v2), SHAP, XGBoost, LightGBM, Optuna. All code in this repository was written for this project; list any external code,
data or AI assistance you use here, as the course requires.

## 🌐 HTML (browser) version — `web/`
A fully client-side build of the dashboard: **open `web/index.html`** in any browser (no Python, no server, nothing uploaded).
- `web/core.js` – JS port of the parser, 12 pair features, TF-IDF, supervised models and novelty score (parity-tested against Python: `node web/test_parity.js`).
- `web/export_web.py` – trains logistic regression (overlap class) + ridge (similarity) on the same 12 features with a course-grouped split, then bakes the corpus and model weights into `web/index.html`.
- Rebuild after changing data: `python web/export_web.py`.
- Differences vs the Streamlit app: linear models and TF-IDF similarity (no sentence embeddings/XGBoost/SHAP), paste or `.txt` input (no PDF/DOCX). Use it for demos; use the Python pipeline for the reported experiments.

### New in the HTML version
Dark mode, drag-and-drop upload, animated gauge and counters, searchable/filterable matches with model-confidence bars, "Where the overlap comes from" department chart, a **Next steps** tab with unit-level advice, a "built from existing content" verdict, analysis history (kept in your browser), copy-summary, Ctrl+Enter shortcut and a responsive mobile layout.

### Multi-page HTML app (web/)
Hash-routed pages in one file: **Analyse** · **Explorer** (browse/search all courses, closest neighbours) · **Compare** (any two syllabi head-to-head) · **Insights** (department stats, similarity map, possible duplicates) · **Annotate** (label pairs in the browser with active-learning order, export `annotations_<name>.csv`; merge the CSVs from your three annotators into `data/processed/annotation_sheet.csv` format or concatenate and feed `pairs.csv`) · **Model** (metrics, confusion matrix, feature weights, leakage checks) · **About** (help, glossary, shortcuts).
Source: `web/template.html` (layout) · `web/pages.js` (pages) · `web/core.js` (ML logic) · rebuild with `python web/export_web.py`.
