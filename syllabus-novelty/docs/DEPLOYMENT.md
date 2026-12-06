# Deployment
**Streamlit Community Cloud (free):** push the repo to GitHub (commit `models/bundle.joblib` for deployment — remove it from `.gitignore`
or use Git LFS if > 100 MB) → share.streamlit.io → New app → main file `app/streamlit_app.py`, Python 3.11 → Deploy. Put your demo URL in README.
**Hugging Face Spaces:** create a Streamlit Space, upload the repo, set `app_file: app/streamlit_app.py` in the Space README header.
**REST API:** `uvicorn app.api:app --host 0.0.0.0 --port 8000`; `POST /compare` and `POST /novelty` accept a multipart `file`.
Example: `curl -F file=@proposed.pdf http://localhost:8000/novelty`.
If deployment memory is tight, remove `sentence-transformers` from requirements, train with `--backend lsa`, and redeploy the smaller bundle.
