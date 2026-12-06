"""Inference service shared by the Streamlit app, FastAPI endpoint and report generator."""
from __future__ import annotations
import joblib, pathlib
import numpy as np
import pandas as pd
from .ingest import parse_text, read_file, Course
from .novelty import novelty_score, topic_coverage
from .explain import align_sections, local_contributions, interpret_local

UPLOAD_ID = "__UPLOADED__"
BUNDLE = pathlib.Path(__file__).resolve().parents[1] / "models" / "bundle.joblib"


def load_bundle(path=BUNDLE):
    return joblib.load(path)


def course_from_file(fileobj, name=None) -> Course:
    if name:
        fileobj.name = name
    return parse_text(read_file(fileobj), course_id=UPLOAD_ID, dept="UPLOAD", source=getattr(fileobj, "name", ""))


def analyze(bundle, course: Course, top_n=10, exclude_id=None) -> dict:
    clf, reg = bundle["clf"], bundle["reg"]
    ext = clf.named_steps["features"]
    ext_r = reg.named_steps["features"]
    others = [cid for cid in ext.store if cid not in (UPLOAD_ID, exclude_id)]
    ext.store[UPLOAD_ID] = course; ext_r.store[UPLOAD_ID] = course
    try:
        pairs = pd.DataFrame({"a_id": UPLOAD_ID, "b_id": others})
        X = ext.transform(pairs)
        proba = clf.named_steps["clf"].predict_proba(X)
        classes = list(clf.named_steps["clf"].classes_)
        sim = np.clip(reg.named_steps["clf"].predict(ext_r.transform(pairs)), 0, 1)
        df = pd.DataFrame({"course_id": others, "title": [ext.store[o].title for o in others],
                           "dept": [ext.store[o].dept for o in others], "similarity": sim,
                           "overlap_class": [classes[i] for i in proba.argmax(1)],
                           **{f"p_{c}": proba[:, classes.index(c)] for c in classes}})
        df = df.sort_values("similarity", ascending=False).reset_index(drop=True)
        cover, best_unit = topic_coverage(ext, UPLOAD_ID, others, tau=bundle["meta"]["match_tau"])
        nov = novelty_score(df.similarity.values, cover, w=bundle["meta"]["novelty_w"])
        toks = [t for t in __import__('src.preprocess', fromlist=['tokenize']).tokenize(course.full_text)]
        vocab = ext.tfidf_.vocabulary_
        vocab_cov = float(np.mean([t in vocab for t in toks])) if toks else 0.0
        top_id = df.course_id.iloc[0]
        M, matches, shared = align_sections(ext, UPLOAD_ID, top_id)
        x = X.iloc[[others.index(top_id)]]
        contrib, p_high = local_contributions(clf.named_steps["clf"], x, bundle["background"])
        return dict(ranked=df.head(top_n), all=df, novelty=nov, vocab_coverage=vocab_cov, coverage=cover, matrix=M, matches=matches,
                    shared=shared, top_id=top_id, contrib=contrib, p_high=p_high,
                    interpretation=interpret_local(contrib, x), features=x,
                    unit_best=pd.Series(best_unit, index=[t for t, _ in (course.units or [(course.title, "")])]))
    finally:
        ext.store.pop(UPLOAD_ID, None); ext_r.store.pop(UPLOAD_ID, None)


def novelty_band(n: float) -> str:
    return "Highly novel" if n >= 0.6 else ("Moderately novel" if n >= 0.4 else ("Substantial overlap" if n >= 0.2 else "Largely duplicates existing content"))
