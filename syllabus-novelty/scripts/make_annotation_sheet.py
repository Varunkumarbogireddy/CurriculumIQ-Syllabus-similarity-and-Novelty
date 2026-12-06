"""Create the stratified pair-annotation sheet for the 3 team members (REAL data workflow).

python scripts/make_annotation_sheet.py --n 600 --shared 120
Outputs data/processed/annotation_sheet.csv with columns a_id,b_id,titles, ann1,ann2,ann3 (empty) + sim_hint.
The first --shared rows are given to ALL annotators (used for agreement); the rest are split between them.
Stratification uses TF-IDF similarity bins so that Low/Medium/High pairs are all represented (not trivially separable).
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, random, itertools
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from src.ingest import load_corpus
from src.preprocess import analyzer

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/raw/syllabi"); ap.add_argument("--n", type=int, default=600)
ap.add_argument("--shared", type=int, default=120); ap.add_argument("--seed", type=int, default=7); a = ap.parse_args()
store = load_corpus(a.data); ids = sorted(store)
X = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True).fit_transform([store[i].full_text for i in ids])
S = (X @ X.T).toarray()
cand = [(ids[i], ids[j], S[i, j], store[ids[i]].dept == store[ids[j]].dept) for i, j in itertools.combinations(range(len(ids)), 2)]
df = pd.DataFrame(cand, columns=["a_id", "b_id", "sim_hint", "same_dept"])
df["bin"] = pd.qcut(df.sim_hint, 5, labels=False, duplicates="drop")
per = a.n // df.bin.nunique()
samp = pd.concat([g.sample(min(per, len(g)), random_state=a.seed) for _, g in df.groupby("bin")]).sample(frac=1, random_state=a.seed)
samp["title_a"] = samp.a_id.map(lambda i: store[i].title); samp["title_b"] = samp.b_id.map(lambda i: store[i].title)
samp["assigned_to"] = "all"; rest = samp.index[a.shared:]
samp.loc[rest, "assigned_to"] = [f"ann{(k % 3) + 1}" for k in range(len(rest))]
for c in ("ann1", "ann2", "ann3"):
    samp[c] = ""
samp.drop(columns=["bin"]).to_csv("data/processed/annotation_sheet.csv", index=False)
print("wrote data/processed/annotation_sheet.csv", len(samp), "rows; fill ann1..ann3 with Low/Medium/High using docs/ANNOTATION_RUBRIC.md")
