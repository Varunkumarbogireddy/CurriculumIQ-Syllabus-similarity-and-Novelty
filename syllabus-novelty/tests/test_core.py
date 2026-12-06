"""Run with:  pytest -q   (or  python -m tests.test_core)"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.ingest import parse_text
from src.preprocess import clean_text, tokenize
from src.features import PairFeatureExtractor, FEATURES
from src.models import split_courses, pairs_within, course_folds, ThresholdBaseline
from src.novelty import weighted_topk, novelty_score
from scripts.aggregate_annotations import fleiss_kappa

TXT = """Course Title: Intro to ML
Course Code: CSE999
Prerequisites:
- Linear Algebra
Objectives:
- Learn regression and classification.
Syllabus:
Unit 1: Regression
Covers least squares and gradient descent.
Unit 2: Classification
Covers logistic regression and trees.
Textbooks:
- Bishop (2006). Pattern Recognition.
"""


def test_parser_sections_and_units():
    c = parse_text(TXT, "CSE999")
    assert c.dept == "CSE" and len(c.units) == 2
    assert c.units[0][0] == "Regression" and "gradient" in c.units[0][1]
    assert "Bishop" in c.sections["textbooks"] and "Linear Algebra" in c.sections["prerequisites"]


def test_cleaning_removes_boilerplate():
    assert "page" not in clean_text("Page 3 of 9 hello  world").lower()
    assert tokenize("The Students learn Regression") == ["learn", "regression"]


def _store():
    a = parse_text(TXT, "CSE1"); b = parse_text(TXT.replace("Regression", "Sorting"), "CSE2")
    c = parse_text("Course Title: Marketing\nSyllabus:\nUnit 1: Branding\nBrand equity and pricing.\n", "MGT1")
    return {"CSE1": a, "CSE2": b, "MGT1": c}


def test_features_shape_and_range():
    s = _store(); P = pd.DataFrame({"a_id": ["CSE1", "CSE1"], "b_id": ["CSE2", "MGT1"]})
    X = PairFeatureExtractor(store=s, backend="lsa", n_components=4).fit(P).transform(P)
    assert list(X.columns) == FEATURES and not X.isna().any().any()
    assert X.tfidf_cos_doc.iloc[0] > X.tfidf_cos_doc.iloc[1]            # similar pair scores higher
    assert 0 <= X.tfidf_cos_doc.max() <= 1.0001


def test_no_course_leakage_between_splits():
    ids = [f"C{i}" for i in range(40)]; depts = ["A", "B"] * 20
    tr, te = split_courses(ids, depts, 0.25)
    assert not tr & te
    rng = np.random.RandomState(0)
    pairs = pd.DataFrame([(a, b) for a in ids for b in ids if a < b and rng.rand() < .3], columns=["a_id", "b_id"])
    ptr, pte = pairs_within(pairs, tr), pairs_within(pairs, te)
    assert not (set(ptr.a_id) | set(ptr.b_id)) & (set(pte.a_id) | set(pte.b_id))
    for ftr, fva in course_folds(ptr, tr, {}, k=3):
        assert not (set(ftr.a_id) | set(ftr.b_id)) & (set(fva.a_id) | set(fva.b_id))


def test_threshold_baseline_orders_classes():
    X = pd.DataFrame({"tfidf_cos_doc": np.linspace(0, 1, 90)}); y = np.array(["Low"] * 30 + ["Medium"] * 30 + ["High"] * 30)
    m = ThresholdBaseline().fit(X, y); assert (m.predict(X) == y).mean() > .9


def test_novelty_bounds_and_monotonic():
    assert weighted_topk([.9, .1, .1]) > weighted_topk([.3, .1, .1])
    assert novelty_score([1, 1, 1], 1.0) < novelty_score([.1, .1, .1], 0.0)
    assert 0 <= novelty_score([.5], .5) <= 1


def test_fleiss_perfect_agreement():
    M = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3], [3, 0, 0]])
    assert abs(fleiss_kappa(M) - 1) < 1e-9


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
