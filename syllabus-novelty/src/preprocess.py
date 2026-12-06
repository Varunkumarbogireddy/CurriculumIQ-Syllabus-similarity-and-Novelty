"""Text cleaning utilities: boilerplate removal, tokenisation, light lemmatisation."""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOPWORDS = set(ENGLISH_STOP_WORDS) | {
    "course", "unit", "students", "student", "understand", "introduce", "introduction",
    "emphasis", "covers", "concepts", "basic", "basics", "topics", "including", "using",
}
BOILERPLATE = re.compile(
    r"(page\s*\d+(\s*of\s*\d+)?|all rights reserved|confidential|printed on|"
    r"^\s*(university|institute of technology|department of)\b.*$)", re.I | re.M)
_SUFFIXES = ("ations", "ation", "ings", "ing", "ies", "ness", "ment", "ers", "ed", "es", "s")


def clean_text(text: str) -> str:
    """Remove boilerplate/page furniture and normalise whitespace."""
    text = BOILERPLATE.sub(" ", text or "")
    text = re.sub(r"(^|\s)[\u2022\u25cf\u25aa\-\*]\s+", " ", text)   # bullets
    return re.sub(r"\s+", " ", text).strip()


def lemma(token: str) -> str:
    """Tiny rule-based normaliser (swap in NLTK/spaCy lemmatiser if available)."""
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token


def tokenize(text: str, keep_stop: bool = False) -> list:
    toks = re.findall(r"[a-z][a-z0-9+#]{1,}", clean_text(text).lower())
    if not keep_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    return [lemma(t) for t in toks]


def analyzer(text: str) -> list:
    """Analyzer for TfidfVectorizer: lemmatised unigrams + bigrams."""
    toks = tokenize(text)
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
