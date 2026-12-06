"""Pair feature engineering as a scikit-learn transformer (fit on TRAIN courses only -> no leakage)."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from .preprocess import analyzer, tokenize
from .embeddings import TextEmbedder

FEATURES = [
    "tfidf_cos_doc", "bm25_sym", "emb_cos_doc",
    "sec_maxmean", "sec_topk_mean", "sec_frac_matched",
    "cos_objectives", "cos_outcomes", "cos_units",
    "topic_jaccard", "keyword_jaccard", "textbook_overlap", "prereq_overlap",
    "len_ratio", "entity_overlap", "unit_count_diff", "same_dept",
]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


class PairFeatureExtractor(BaseEstimator, TransformerMixin):
    """X = DataFrame with columns a_id, b_id. `store` maps course_id -> Course."""

    def __init__(self, store=None, backend="auto", n_components=64, topk=3, match_tau=0.55):
        self.store, self.backend, self.n_components = store, backend, n_components
        self.topk, self.match_tau = topk, match_tau

    # ---------- fitting (corpus statistics from training courses only) ----------
    def fit(self, X, y=None):
        ids = sorted(set(X["a_id"]) | set(X["b_id"]))
        courses = [self.store[i] for i in ids]
        self.tfidf_ = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True).fit([c.full_text for c in courses])
        pieces = []
        for c in courses:
            pieces += [c.full_text] + [f"{t}. {d}" for t, d in c.units]
        self.embedder_ = TextEmbedder(self.backend, self.n_components).fit(pieces)
        # document frequencies for BM25
        df = {}
        for c in courses:
            for t in set(tokenize(c.full_text)):
                df[t] = df.get(t, 0) + 1
        self.df_, self.n_docs_ = df, len(courses)
        self.avg_len_ = float(np.mean([len(tokenize(c.full_text)) for c in courses]))
        self.cache_ = {}
        return self

    # ---------- per-course representation (cached) ----------
    def rep(self, cid):
        c = self.store[cid]
        key = (cid, c.fingerprint)
        if key not in self.cache_:
            toks = tokenize(c.full_text)
            units = c.units or [(c.title, c.full_text)]
            ue = self.embedder_.transform([f"{t}. {d}" for t, d in units])
            sec = lambda k: self.tfidf_.transform([c.sections.get(k, "")])
            tf = self.tfidf_.transform([c.full_text])
            vocab = np.array(self.tfidf_.get_feature_names_out())
            top = set(vocab[np.argsort(tf.toarray()[0])[::-1][:20]])
            self.cache_[key] = dict(
                tokens=toks, tf=tf, sec={k: sec(k) for k in ("objectives", "outcomes", "units")},
                doc_emb=self.embedder_.transform([c.full_text])[0], unit_emb=ue,
                unit_kw=set(w for t, _ in units for w in tokenize(t)),
                top=top, books=set(tokenize(c.sections.get("textbooks", ""))),
                prereq=set(tokenize(c.sections.get("prerequisites", ""))),
                ents=set(w.lower() for w in __import__("re").findall(r"\b[A-Z][a-zA-Z]{3,}\b", c.raw_text)),
                n_units=len(units), dept=c.dept)
        return self.cache_[key]

    def _bm25(self, q, d):
        k1, b, score = 1.5, 0.75, 0.0
        from collections import Counter
        tf = Counter(d)
        for t in set(q):
            if t in tf:
                df = self.df_.get(t, 0)
                idf = math.log(1 + (self.n_docs_ - df + 0.5) / (df + 0.5))
                f = tf[t]
                score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / self.avg_len_))
        return score

    def pair(self, a_id, b_id) -> dict:
        A, B = self.rep(a_id), self.rep(b_id)
        cos = lambda x, y: float((x @ y.T).toarray()[0, 0])
        S = A["unit_emb"] @ B["unit_emb"].T
        bm = 0.5 * (self._bm25(A["tokens"], B["tokens"]) / max(self._bm25(A["tokens"], A["tokens"]), 1e-9)
                    + self._bm25(B["tokens"], A["tokens"]) / max(self._bm25(B["tokens"], B["tokens"]), 1e-9))
        k = min(self.topk, S.size)
        return {
            "tfidf_cos_doc": cos(A["tf"], B["tf"]),
            "bm25_sym": bm,
            "emb_cos_doc": float(A["doc_emb"] @ B["doc_emb"]),
            "sec_maxmean": 0.5 * (S.max(1).mean() + S.max(0).mean()),
            "sec_topk_mean": float(np.sort(S.ravel())[::-1][:k].mean()),
            "sec_frac_matched": 0.5 * ((S.max(1) >= self.match_tau).mean() + (S.max(0) >= self.match_tau).mean()),
            "cos_objectives": cos(A["sec"]["objectives"], B["sec"]["objectives"]),
            "cos_outcomes": cos(A["sec"]["outcomes"], B["sec"]["outcomes"]),
            "cos_units": cos(A["sec"]["units"], B["sec"]["units"]),
            "topic_jaccard": jaccard(A["unit_kw"], B["unit_kw"]),
            "keyword_jaccard": jaccard(A["top"], B["top"]),
            "textbook_overlap": jaccard(A["books"], B["books"]),
            "prereq_overlap": jaccard(A["prereq"], B["prereq"]),
            "len_ratio": min(len(A["tokens"]), len(B["tokens"])) / max(len(A["tokens"]), len(B["tokens"]), 1),
            "entity_overlap": jaccard(A["ents"], B["ents"]),
            "unit_count_diff": abs(A["n_units"] - B["n_units"]),
            "same_dept": float(A["dept"] == B["dept"]),
        }

    def transform(self, X):
        rows = [self.pair(a, b) for a, b in zip(X["a_id"], X["b_id"])]
        return pd.DataFrame(rows, columns=FEATURES, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES)
