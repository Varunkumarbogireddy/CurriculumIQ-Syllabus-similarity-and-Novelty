# Team contributions (edit — every member must still understand everything)
| Member | Technical ownership | Files |
|---|---|---|
| Member 1 | Data acquisition, parsing, preprocessing, EDA, annotation workflow | `ingest.py`, `preprocess.py`, `eda.py`, `scripts/` |
| Member 2 | Feature engineering, models, tuning, evaluation, error analysis, novelty score | `features.py`, `models.py`, `novelty.py`, `train.py` |
| Member 3 | Explainability, pipeline/serialisation, API + Streamlit deployment, tests, report | `explain.py`, `service.py`, `report.py`, `app/`, `tests/` |
Rule: each member reviews the other two members' pull requests, and commits to their own area regularly (see `git shortlog -s`).
