"""End-to-end training / evaluation script:  python train.py [--quick]

Reproduces every number in reports/ from the raw syllabi and the labelled pairs.
"""
from __future__ import annotations
import argparse, json, time, pathlib, warnings
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, ttest_rel
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             precision_recall_curve, roc_curve, ndcg_score)
from sklearn.pipeline import Pipeline

from src.ingest import load_corpus
from src.features import PairFeatureExtractor, FEATURES
from src.models import (CLASSES, SEED, model_zoo, stacking_model, regressor_zoo, split_courses, pairs_within,
                        course_folds, cv_features, cv_eval, clf_metrics, grid_search, random_search, optuna_search)
from src.novelty import novelty_score, topic_coverage, weighted_topk
from src.explain import global_importance, local_contributions, interpret_local

warnings.filterwarnings("ignore")
FIG = pathlib.Path("reports/figures"); FIG.mkdir(parents=True, exist_ok=True)
REP = pathlib.Path("reports")


def main(a):
    t0 = time.time()
    store = load_corpus(a.data)
    pairs = pd.read_csv(a.pairs)
    pairs = pairs[pairs.a_id.isin(store) & pairs.b_id.isin(store)].reset_index(drop=True)
    pairs["label"] = pd.Categorical(pairs.label, CLASSES).astype(str)
    depts = {c: s.dept for c, s in store.items()}
    print(f"[data] {len(store)} courses, {len(pairs)} labelled pairs; classes:", pairs.label.value_counts().to_dict())

    # ---------- 1. split by COURSE ----------
    used = sorted(set(pairs.a_id) | set(pairs.b_id))
    train_ids, test_ids = split_courses(used, [depts[c] for c in used], a.test_size)
    tr, te = pairs_within(pairs, train_ids), pairs_within(pairs, test_ids)
    dropped = len(pairs) - len(tr) - len(te)
    assert not (set(tr.a_id) | set(tr.b_id)) & (set(te.a_id) | set(te.b_id)), "LEAKAGE: a course is in train and test"
    split_info = dict(train_courses=len(train_ids), test_courses=len(test_ids), train_pairs=len(tr),
                      test_pairs=len(te), dropped_cross_split_pairs=dropped)
    print("[split]", split_info)
    factory = lambda: PairFeatureExtractor(store=store, backend=a.backend)

    # ---------- 2. course-grouped CV features (extractor refit inside each fold) ----------
    folds = list(course_folds(tr, train_ids, depts, k=a.folds))
    cached = cv_features(factory, folds)
    print(f"[cv] {a.folds} course-grouped folds ready ({time.time()-t0:.0f}s)")

    # ---------- 3. model comparison ----------
    zoo = model_zoo(); zoo["Stacking (LR+RF+GB)"] = stacking_model()
    rows, fold_scores = [], {}
    for name, m in zoo.items():
        d = cv_eval(lambda m=m: clone(m), cached)
        fold_scores[name] = d.macro_f1.values
        rows.append({"model": name, **{f"{k}_mean": d[k].mean() for k in d}, **{f"{k}_std": d[k].std() for k in d}})
        print(f"   {name:28s} macroF1 {d.macro_f1.mean():.3f} ± {d.macro_f1.std():.3f}")

    # ---------- 4. hyper-parameter optimisation ----------
    small_rf = {"n_estimators": [100, 300], "max_depth": [None, 8], "min_samples_leaf": [1, 3]}
    hgb_space = {"learning_rate": [0.03, 0.06, 0.1, 0.2], "max_depth": [None, 3, 5],
                 "max_leaf_nodes": [15, 31, 63], "l2_regularization": [0.0, 0.5, 2.0]}
    tune_log, tuned = [], {}
    def run(method, cls, space, fn, tag, **kw):
        t = time.time(); res = fn(cls, space, cached, **kw)
        if res is None:
            tune_log.append(dict(method=method, model=tag, note="skipped (package not installed)")); return
        p, s = res[0]; tuned[f"{tag} (tuned, {method})"] = (cls, p)
        tune_log.append(dict(method=method, model=tag, best_params=json.dumps(p), cv_macro_f1=round(s, 4),
                             n_evals=len(res), seconds=round(time.time() - t, 1)))
        print(f"   tuned {tag} via {method}: {s:.3f}")
    run("grid", RandomForestClassifier, small_rf, grid_search, "Random Forest")
    run("random", HistGradientBoostingClassifier, hgb_space, random_search, "Gradient Boosting", n_iter=6 if a.quick else 14)
    run("bayesian-optuna", HistGradientBoostingClassifier, hgb_space, optuna_search, "Gradient Boosting", n_trials=10 if a.quick else 25)
    for name, (cls, p) in tuned.items():
        kw = dict(random_state=SEED, **p) if cls is not RandomForestClassifier else dict(random_state=SEED, n_jobs=-1, **p)
        m = cls(**kw); zoo[name] = m
        d = cv_eval(lambda m=m: clone(m), cached); fold_scores[name] = d.macro_f1.values
        rows.append({"model": name, **{f"{k}_mean": d[k].mean() for k in d}, **{f"{k}_std": d[k].std() for k in d}})
    comp = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
    comp.round(4).to_csv(REP / "model_comparison.csv", index=False)
    pd.DataFrame(tune_log).to_csv(REP / "tuning_log.csv", index=False)
    cand = comp[~comp.model.str.startswith("Baseline")].model.tolist()
    best_name = cand[0]; second = cand[1]
    base_best = comp[comp.model.str.startswith("Baseline")].model.iloc[0]
    sig = {"best": best_name,
           "vs_second": dict(model=second, p=float(ttest_rel(fold_scores[best_name], fold_scores[second]).pvalue)),
           "vs_best_baseline": dict(model=base_best, p=float(ttest_rel(fold_scores[best_name], fold_scores[base_best]).pvalue))}
    print("[best classifier]", best_name, sig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    c2 = comp.iloc[::-1]
    ax.barh(c2.model, c2.macro_f1_mean, xerr=c2.macro_f1_std, color=["#9aa5b1" if m.startswith("Baseline") else "#4f46e5" for m in c2.model])
    ax.set_xlabel("Course-grouped CV macro-F1"); ax.set_title("Model comparison (grey = baselines)")
    plt.tight_layout(); plt.savefig(FIG / "model_comparison.png", dpi=150); plt.close()

    # ---------- 5. final fit on TRAIN, evaluate once on held-out TEST courses ----------
    best_model = zoo[best_name]
    clf_pipe = Pipeline([("features", factory()), ("clf", clone(best_model))]).fit(tr, tr.label)
    ext = clf_pipe.named_steps["features"]
    Xtr, Xte = ext.transform(tr), ext.transform(te)
    test_m = clf_metrics(clf_pipe.named_steps["clf"], Xte, te.label)
    pred = clf_pipe.named_steps["clf"].predict(Xte)
    base_m = {}
    for bn in [m for m in zoo if m.startswith("Baseline")]:
        b = clone(zoo[bn]).fit(Xtr, tr.label); base_m[bn] = clf_metrics(b, Xte, te.label)
    rep = classification_report(te.label, pred, labels=CLASSES, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(3).to_csv(REP / "classification_report_test.csv")
    ConfusionMatrixDisplay(confusion_matrix(te.label, pred, labels=CLASSES), display_labels=CLASSES).plot(cmap="Blues", colorbar=False)
    plt.title(f"Test confusion matrix – {best_name}"); plt.tight_layout(); plt.savefig(FIG / "confusion_matrix.png", dpi=150); plt.close()
    P = pd.DataFrame(clf_pipe.named_steps["clf"].predict_proba(Xte), columns=list(clf_pipe.named_steps["clf"].classes_))[CLASSES]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for c in CLASSES:
        y = (te.label.values == c).astype(int)
        if y.sum() == 0: continue
        p_, r_, _ = precision_recall_curve(y, P[c]); ax[0].plot(r_, p_, label=c)
        f_, t_, _ = roc_curve(y, P[c]); ax[1].plot(f_, t_, label=c)
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision–Recall (one-vs-rest)"); ax[1].set(xlabel="FPR", ylabel="TPR", title="ROC (one-vs-rest)")
    ax[1].plot([0, 1], [0, 1], "k:"); ax[0].legend(); plt.tight_layout(); plt.savefig(FIG / "pr_roc_curves.png", dpi=150); plt.close()

    # ---------- 6. regression variant (continuous similarity) ----------
    rz = regressor_zoo(); rrows = []
    for name, m in rz.items():
        d = cv_eval(lambda m=m: clone(m), cached, task="reg")
        rrows.append({"model": name, "spearman_mean": d.spearman.mean(), "spearman_std": d.spearman.std(), "mae_mean": d.mae.mean()})
    rcomp = pd.DataFrame(rrows).sort_values("spearman_mean", ascending=False); rcomp.round(4).to_csv(REP / "regression_comparison.csv", index=False)
    reg_name = rcomp.model.iloc[0]
    reg_pipe = Pipeline([("features", factory()), ("clf", clone(rz[reg_name]))]).fit(tr, tr.similarity)
    sp = np.clip(reg_pipe.predict(te), 0, 1)
    reg_test = dict(model=reg_name, spearman=float(spearmanr(sp, te.similarity)[0]), mae=float(np.mean(np.abs(sp - te.similarity))),
                    rmse=float(np.sqrt(np.mean((sp - te.similarity) ** 2))))
    plt.figure(figsize=(4.8, 4.4)); plt.scatter(te.similarity, sp, s=8, alpha=.5, c="#4f46e5"); plt.plot([0, 1], [0, 1], "k:")
    plt.xlabel("Annotated similarity"); plt.ylabel("Predicted similarity"); plt.title(f"Regression variant ({reg_name})"); plt.tight_layout()
    plt.savefig(FIG / "regression_scatter.png", dpi=150); plt.close()

    # ---------- 7. ranking quality: does the model retrieve the most similar courses? ----------
    tmp = te.assign(pred=sp)
    both = pd.concat([tmp, tmp.rename(columns={"a_id": "b_id", "b_id": "a_id"})])
    p5, n5 = [], []
    for cid, g in both.groupby("a_id"):
        if len(g) < 5 or (g.similarity >= 0.5).sum() == 0: continue
        top = g.sort_values("pred", ascending=False).head(5)
        p5.append((top.similarity >= 0.5).mean()); n5.append(ndcg_score([g.similarity.values], [g.pred.values], k=5))
    rank = dict(precision_at_5=float(np.mean(p5)) if p5 else None, ndcg_at_5=float(np.mean(n5)) if n5 else None, n_queries=len(p5))

    # ---------- 8. error analysis ----------
    err = te.assign(pred=pred).reset_index(drop=True)
    err = pd.concat([err, Xte.reset_index(drop=True)], axis=1)
    err["title_a"] = err.a_id.map(lambda i: store[i].title); err["title_b"] = err.b_id.map(lambda i: store[i].title)
    wrong = err[err.label != err.pred].copy()
    wrong["error_type"] = wrong.label + " -> " + wrong.pred
    notes = []
    for i in wrong.index[:25]:
        s, _ = local_contributions(clf_pipe.named_steps["clf"], Xte.iloc[[i]], Xtr, target=err.pred[i])
        notes.append(interpret_local(s, Xte.iloc[[i]], target=err.pred[i], top=3))
    wrong = wrong.assign(explanation=notes + [""] * (len(wrong) - len(notes)))
    wrong[["a_id", "title_a", "b_id", "title_b", "label", "pred", "similarity", "error_type", "explanation"]].to_csv(REP / "error_analysis.csv", index=False)
    err_summary = wrong.error_type.value_counts().to_dict()

    # ---------- 9. explainability ----------
    imp, imp_method = global_importance(clf_pipe.named_steps["clf"], Xte, te.label)
    imp.to_csv(REP / "feature_importance.csv", header=["importance"])
    plt.figure(figsize=(7, 4.6)); imp.iloc[:12][::-1].plot.barh(color="#4f46e5"); plt.title(imp_method); plt.tight_layout()
    plt.savefig(FIG / "feature_importance.png", dpi=150); plt.close()

    # ---------- 10. novelty: tune on TRAIN courses, validate on TEST courses ----------
    truth = None
    tp = pathlib.Path("data/raw/_demo_truth.json")
    if tp.exists():
        T = {k: set(v) for k, v in json.loads(tp.read_text())["topics"].items()}
        truth = lambda q, pool: 1 - max(len(T[q] & T[o]) / len(T[q] | T[o]) for o in pool)
    novelty = {"note": "no novelty ground truth found (add data/processed/novelty_ratings.csv)"}
    nw, ntau = 0.6, 0.55
    if truth:
        rng = np.random.RandomState(SEED)
        def collect(queries, pool):
            out = []
            for q in queries:
                ids = [o for o in pool if o != q]
                pp = pd.DataFrame({"a_id": q, "b_id": ids})
                sims = np.clip(reg_pipe.predict(pp), 0, 1)
                covs = {tau: topic_coverage(ext, q, ids, tau)[0] for tau in (0.4, 0.55, 0.7)}
                out.append((sims, covs, truth(q, ids)))
            return out
        pool_tr = sorted(train_ids)
        val_q = list(rng.choice(pool_tr, size=min(30, len(pool_tr)), replace=False))
        V = collect(val_q, pool_tr)
        best = (-9, None)
        for w in (0.4, 0.6, 0.8, 1.0):
            for tau in (0.4, 0.55, 0.7):
                r = spearmanr([novelty_score(s, c[tau], w=w) for s, c, _ in V], [t for *_, t in V])[0]
                if r > best[0]: best = (r, (w, tau))
        nw, ntau = best[1]
        test_q = sorted(test_ids)[:40]
        Tt = collect(test_q, pool_tr)
        pr = [novelty_score(s, c[ntau], w=nw) for s, c, _ in Tt]
        novelty = dict(w=nw, tau=ntau, val_spearman=float(best[0]), test_spearman=float(spearmanr(pr, [t for *_, t in Tt])[0]), n_test_queries=len(Tt))
    print("[novelty]", novelty)

    # ---------- 11. refit on ALL labelled pairs for deployment ----------
    clf_all = Pipeline([("features", factory()), ("clf", clone(best_model))]).fit(pairs, pairs.label)
    reg_all = Pipeline([("features", factory()), ("clf", clone(rz[reg_name]))]).fit(pairs, pairs.similarity)
    bg = clf_all.named_steps["features"].transform(pairs.sample(min(600, len(pairs)), random_state=SEED))
    for p_ in (clf_all, reg_all):
        p_.named_steps["features"].cache_ = {}
    pathlib.Path("models").mkdir(exist_ok=True)
    joblib.dump(dict(clf=clf_all, reg=reg_all, background=bg,
                     meta=dict(best_classifier=best_name, regressor=reg_name, novelty_w=nw, match_tau=ntau,
                               backend=clf_all.named_steps["features"].embedder_.backend_, n_courses=len(store),
                               classes=CLASSES, features=FEATURES)), "models/bundle.joblib", compress=3)

    results = dict(split=split_info, best_classifier=best_name, significance=sig, test_classifier=test_m,
                   test_baselines=base_m, test_regression=reg_test, ranking=rank, error_summary=err_summary,
                   novelty=novelty, embedding_backend=clf_all.named_steps["features"].embedder_.backend_,
                   importance_method=imp_method, top_features=imp.head(6).round(4).to_dict(), seconds=round(time.time() - t0, 1))
    json.dump(results, open(REP / "results.json", "w"), indent=2, default=float)
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/syllabi"); ap.add_argument("--pairs", default="data/processed/pairs.csv")
    ap.add_argument("--test-size", type=float, default=0.25); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--backend", default="auto", help="auto | sbert | lsa"); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args())
