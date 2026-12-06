"""Text embedder. Uses Sentence-Transformers when installed, else a TF-IDF + LSA fallback.

Both back-ends expose .fit(texts) and .transform(texts) -> L2-normalised matrix.
"""
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from .preprocess import analyzer


class TextEmbedder:
    def __init__(self, backend="auto", n_components=64, st_model="all-MiniLM-L6-v2"):
        self.backend, self.n_components, self.st_model = backend, n_components, st_model

    def fit(self, texts):
        self.backend_ = self.backend
        if self.backend_ in ("auto", "sbert"):
            try:
                from sentence_transformers import SentenceTransformer
                self.model_ = SentenceTransformer(self.st_model)
                self.backend_ = "sbert"
                return self
            except Exception:
                if self.backend_ == "sbert":
                    raise
                self.backend_ = "lsa"
        self.vec_ = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True).fit(texts)
        X = self.vec_.transform(texts)
        k = max(2, min(self.n_components, X.shape[0] - 1, X.shape[1] - 1))
        self.svd_ = TruncatedSVD(n_components=k, random_state=42).fit(X)
        return self

    def transform(self, texts):
        if self.backend_ == "sbert":
            return normalize(self.model_.encode(list(texts), show_progress_bar=False))
        return normalize(self.svd_.transform(self.vec_.transform(texts)))
