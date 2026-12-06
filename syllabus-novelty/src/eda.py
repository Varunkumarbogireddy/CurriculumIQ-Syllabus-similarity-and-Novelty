"""Exploratory data analysis: python -m src.eda  -> reports/figures/eda_*.png + reports/eda_summary.json"""
import json, pathlib, collections
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.manifold import TSNE
from .ingest import load_corpus
from .preprocess import tokenize
from .embeddings import TextEmbedder

FIG = pathlib.Path("reports/figures")


def run(data="data/raw/syllabi", pairs="data/processed/pairs.csv"):
    FIG.mkdir(parents=True, exist_ok=True)
    store = load_corpus(data)
    df = pd.DataFrame([dict(id=c.course_id, dept=c.dept, tokens=len(tokenize(c.full_text)), units=len(c.units),
                            missing=sum(k not in c.sections for k in ("objectives", "outcomes", "units", "textbooks", "prerequisites")))
                       for c in store.values()])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    sns.histplot(data=df, x="tokens", hue="dept", multiple="stack", ax=ax[0]); ax[0].set_title("Syllabus length (tokens)")
    sns.countplot(data=df, x="units", hue="dept", ax=ax[1]); ax[1].set_title("Units per syllabus")
    sns.boxplot(data=df, x="dept", y="tokens", ax=ax[2]); ax[2].set_title("Length outliers by department")
    plt.tight_layout(); plt.savefig(FIG / "eda_lengths.png", dpi=140); plt.close()

    P = pd.read_csv(pairs)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    sns.countplot(data=P, x="label", order=["Low", "Medium", "High"], ax=ax[0]); ax[0].set_title("Pair label balance")
    sns.histplot(P.similarity, bins=30, ax=ax[1]); ax[1].set_title("Annotated similarity distribution")
    plt.tight_layout(); plt.savefig(FIG / "eda_labels.png", dpi=140); plt.close()

    top = {}
    for d, g in df.groupby("dept"):
        cnt = collections.Counter(w for i in g.id for w in tokenize(store[i].full_text))
        top[d] = [w for w, _ in cnt.most_common(10)]

    texts = [c.full_text for c in store.values()]
    E = TextEmbedder("auto").fit(texts).transform(texts)
    xy = TSNE(n_components=2, perplexity=min(30, len(texts) - 1), random_state=0, init="pca").fit_transform(E)
    plt.figure(figsize=(6.5, 5)); sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=[c.dept for c in store.values()], s=28)
    plt.title("t-SNE of course embeddings by department"); plt.tight_layout(); plt.savefig(FIG / "eda_tsne.png", dpi=140); plt.close()

    summary = dict(n_courses=len(df), missing_sections=int((df.missing > 0).sum()), mean_tokens=float(df.tokens.mean()),
                   length_outliers=int(((df.tokens - df.tokens.mean()).abs() > 3 * df.tokens.std()).sum()),
                   class_balance=P.label.value_counts().to_dict(), top_terms_by_dept=top)
    json.dump(summary, open("reports/eda_summary.json", "w"), indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2)[:900])
