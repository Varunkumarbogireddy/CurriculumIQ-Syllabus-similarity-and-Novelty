"""Merge annotator labels -> data/processed/pairs.csv (+ Fleiss/Cohen kappa on the shared subset)."""
import numpy as np, pandas as pd
from itertools import combinations
from sklearn.metrics import cohen_kappa_score

C = ["Low", "Medium", "High"]; SCORE = {"Low": 0.1, "Medium": 0.35, "High": 0.75}


def fleiss_kappa(M):
    """M: n_items x n_categories matrix of rating counts."""
    n = M.sum(1)[0]; N = len(M)
    p = M.sum(0) / (N * n)
    P = ((M ** 2).sum(1) - n) / (n * (n - 1))
    Pe = (p ** 2).sum()
    return (P.mean() - Pe) / (1 - Pe) if Pe < 1 else 1.0


if __name__ == "__main__":
    d = pd.read_csv("data/processed/annotation_sheet.csv")
    ann = d[["ann1", "ann2", "ann3"]]
    shared = d[(d.assigned_to == "all") & ann.notna().all(axis=1) & (ann != "").all(axis=1)]
    if len(shared) > 5:
        M = np.array([[sum(r == c for r in row) for c in C] for row in shared[["ann1", "ann2", "ann3"]].values])
        print("Fleiss kappa (3 annotators):", round(fleiss_kappa(M), 3))
        for x, y in combinations(["ann1", "ann2", "ann3"], 2):
            print(f"Cohen kappa {x}-{y}:", round(cohen_kappa_score(shared[x], shared[y], labels=C), 3))
    rows = []
    for r in d.itertuples():
        votes = [v for v in (r.ann1, r.ann2, r.ann3) if isinstance(v, str) and v in C]
        if not votes:
            continue
        lab = max(set(votes), key=lambda v: (votes.count(v), C.index(v)))   # majority; ties -> higher class, flag for discussion
        rows.append(dict(a_id=r.a_id, b_id=r.b_id, label=lab, similarity=np.mean([SCORE[v] for v in votes]),
                         label_source="human", n_votes=len(votes), disputed=len(set(votes)) == len(votes) and len(votes) > 1))
    pd.DataFrame(rows).to_csv("data/processed/pairs.csv", index=False)
    print("wrote pairs.csv:", len(rows), "pairs;", sum(r["disputed"] for r in rows), "disputed -> resolve in a team meeting")
