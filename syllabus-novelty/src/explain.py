"""Explainability: global/local feature attribution (SHAP if installed) + section alignment views."""
from __future__ import annotations
import html, re
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from .features import FEATURES
from .preprocess import tokenize

FEATURE_HELP = {
    "tfidf_cos_doc": "Whole-document TF-IDF cosine similarity",
    "bm25_sym": "Symmetric BM25 lexical match",
    "emb_cos_doc": "Whole-document embedding cosine",
    "sec_maxmean": "Average best unit-to-unit match (semantic)",
    "sec_topk_mean": "Mean of the strongest unit-to-unit matches",
    "sec_frac_matched": "Share of units that have a close counterpart",
    "cos_objectives": "Objectives section similarity",
    "cos_outcomes": "Learning-outcomes similarity",
    "cos_units": "Syllabus-units text similarity",
    "topic_jaccard": "Overlap of unit-heading keywords",
    "keyword_jaccard": "Overlap of top-20 TF-IDF keywords",
    "textbook_overlap": "Shared textbooks / references",
    "prereq_overlap": "Shared prerequisites",
    "len_ratio": "Relative document length",
    "entity_overlap": "Shared named entities / capitalised terms",
    "unit_count_diff": "Difference in number of units",
    "same_dept": "Same department",
}


def global_importance(model, X, y, class_index=2):
    """SHAP mean |value| for the 'High' class when shap is available, else permutation importance."""
    try:
        import shap
        expl = shap.TreeExplainer(model)
        sv = expl.shap_values(X)
        arr = np.array(sv[class_index] if isinstance(sv, list) else sv[..., class_index])
        return pd.Series(np.abs(arr).mean(0), index=FEATURES).sort_values(ascending=False), "SHAP (mean |value|, class High)"
    except Exception:
        r = permutation_importance(model, X, y, scoring="f1_macro", n_repeats=10, random_state=42)
        return pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False), "Permutation importance (macro-F1 drop)"


def local_contributions(model, x_row: pd.DataFrame, background: pd.DataFrame, target="High"):
    """Per-feature effect on P(target) for ONE pair. SHAP when available, else occlusion
    (replace a feature with its training median and measure the drop in probability)."""
    classes = list(model.classes_)
    ti = classes.index(target)
    base = model.predict_proba(x_row)[0, ti]
    med = background.median()
    contrib = {}
    for f in FEATURES:
        z = x_row.copy(); z[f] = med[f]
        contrib[f] = base - model.predict_proba(z)[0, ti]
    s = pd.Series(contrib).sort_values(key=np.abs, ascending=False)
    return s, base


def interpret_local(contrib: pd.Series, x_row: pd.DataFrame, target="High", top=4) -> str:
    pos = [(f, v) for f, v in contrib.items() if v > 0][:top]
    neg = [(f, v) for f, v in contrib.items() if v < 0][:2]
    t = "; ".join(f"{FEATURE_HELP[f].lower()} = {x_row[f].iloc[0]:.2f}" for f, _ in pos)
    out = f"Raises P({target}): {t}." if pos else f"No feature clearly raises P({target})."
    if neg:
        out += " Lowers it: " + "; ".join(f"{FEATURE_HELP[f].lower()} = {x_row[f].iloc[0]:.2f}" for f, _ in neg) + "."
    return out


def align_sections(extractor, a_id, b_id, tau=0.45):
    """Unit-by-unit similarity matrix + best matches for display."""
    A, B = extractor.store[a_id], extractor.store[b_id]
    ra, rb = extractor.rep(a_id), extractor.rep(b_id)
    S = ra["unit_emb"] @ rb["unit_emb"].T
    ua = [t for t, _ in (A.units or [(A.title, "")])]
    ub = [t for t, _ in (B.units or [(B.title, "")])]
    matches = []
    for i in range(S.shape[0]):
        j = int(S[i].argmax())
        matches.append(dict(unit_a=ua[i], unit_b=ub[j], similarity=float(S[i, j]), matched=bool(S[i, j] >= tau)))
    shared = sorted((ra["top"] & rb["top"]) | (ra["unit_kw"] & rb["unit_kw"]))
    return pd.DataFrame(S, index=ua, columns=ub), pd.DataFrame(matches), shared


def highlight(text: str, terms) -> str:
    """HTML-escape text and <mark> terms that appear in both syllabi."""
    out = html.escape(text)
    stems = {t.split("_")[0] for t in terms if len(t) > 3}
    for t in sorted(stems, key=len, reverse=True):
        out = re.sub(rf"(?i)\b({re.escape(t)}\w*)", r"<mark>\1</mark>", out)
    return out
