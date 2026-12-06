"""Models, baselines, course-grouped CV, tuning (grid / random / Bayesian)."""
from __future__ import annotations
import itertools, random
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, StackingClassifier)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.stats import spearmanr

CLASSES = ["Low", "Medium", "High"]
SEED = 42

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None


# ---------------------------- baselines ----------------------------
class ThresholdBaseline(BaseEstimator, ClassifierMixin):
    """Baseline: one similarity feature + two thresholds (tuned on the training fold)."""
    def __init__(self, column="tfidf_cos_doc"):
        self.column = column

    def fit(self, X, y):
        v = np.asarray(X[self.column]); y = np.asarray(y)
        self.classes_ = np.array(CLASSES)
        grid = np.quantile(v, np.linspace(0.05, 0.95, 40))
        best = (-1, None)
        for lo, hi in itertools.combinations(grid, 2):
            pred = np.where(v < lo, "Low", np.where(v < hi, "Medium", "High"))
            f = f1_score(y, pred, average="macro")
            if f > best[0]:
                best = (f, (lo, hi))
        self.lo_, self.hi_ = best[1]
        return self

    def predict(self, X):
        v = np.asarray(X[self.column])
        return np.where(v < self.lo_, "Low", np.where(v < self.hi_, "Medium", "High"))

    def predict_proba(self, X):
        p = self.predict(X)
        return np.stack([(p == c).astype(float) for c in CLASSES], 1)


# ---------------------------- model zoo ----------------------------
def hgb_or_boost(**kw):
    """XGBoost / LightGBM when installed, otherwise sklearn's HistGradientBoosting."""
    if XGBClassifier is not None:
        return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.9,
                             eval_metric="mlogloss", random_state=SEED, **kw)
    return HistGradientBoostingClassifier(random_state=SEED, **kw)


def model_zoo() -> dict:
    zoo = {
        "Baseline: TF-IDF cosine": ThresholdBaseline("tfidf_cos_doc"),
        "Baseline: Embedding cosine": ThresholdBaseline("emb_cos_doc"),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=1e-3, max_iter=500, random_state=SEED)),
    }
    if XGBClassifier is not None:
        zoo["XGBoost"] = hgb_or_boost()
    if LGBMClassifier is not None:
        zoo["LightGBM"] = LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=SEED)
    return zoo


def stacking_model():
    return StackingClassifier(
        estimators=[("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))),
                    ("rf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)),
                    ("gb", HistGradientBoostingClassifier(random_state=SEED))],
        final_estimator=LogisticRegression(max_iter=2000), cv=5, n_jobs=1)


def regressor_zoo() -> dict:
    return {"Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
            "Gradient Boosting": HistGradientBoostingRegressor(random_state=SEED)}


# ---------------------------- course-grouped splitting ----------------------------
def split_courses(course_ids, depts, test_size=0.25, seed=SEED):
    """Stratified-by-department split of COURSES (not pairs)."""
    rng = random.Random(seed)
    train, test = [], []
    by = {}
    for c, d in zip(course_ids, depts):
        by.setdefault(d, []).append(c)
    for d, lst in by.items():
        lst = sorted(lst); rng.shuffle(lst)
        k = max(1, int(round(len(lst) * test_size)))
        test += lst[:k]; train += lst[k:]
    return set(train), set(test)


def pairs_within(pairs: pd.DataFrame, ids: set) -> pd.DataFrame:
    return pairs[pairs.a_id.isin(ids) & pairs.b_id.isin(ids)].reset_index(drop=True)


def course_folds(pairs: pd.DataFrame, train_ids, depts: dict, k=5, seed=SEED):
    """k folds over COURSES; val pairs = both courses in fold i, train pairs = both in the rest."""
    ids = sorted(train_ids)
    rng = random.Random(seed); rng.shuffle(ids)
    parts = [set(ids[i::k]) for i in range(k)]
    for i in range(k):
        rest = set(ids) - parts[i]
        yield pairs_within(pairs, rest), pairs_within(pairs, parts[i])


# ---------------------------- metrics ----------------------------
def clf_metrics(model, X, y) -> dict:
    pred = model.predict(X)
    out = {"macro_f1": f1_score(y, pred, average="macro"), "balanced_acc": balanced_accuracy_score(y, pred)}
    try:
        P = model.predict_proba(X)
        classes = list(getattr(model, "classes_", CLASSES))
        P = pd.DataFrame(P, columns=classes)[CLASSES].values
        out["roc_auc_ovr"] = roc_auc_score(pd.Categorical(y, CLASSES).codes, P, multi_class="ovr", labels=[0, 1, 2])
    except Exception:
        out["roc_auc_ovr"] = np.nan
    return out


def cv_features(extractor_factory, folds):
    """Fit the feature extractor on each TRAIN fold only, then featurise train & val."""
    cached = []
    for tr, va in folds:
        ext = extractor_factory().fit(tr)
        cached.append((ext.transform(tr), tr["label"].values, tr["similarity"].values,
                       ext.transform(va), va["label"].values, va["similarity"].values))
    return cached


def cv_eval(model_factory, cached, task="clf") -> pd.DataFrame:
    rows = []
    for Xtr, ytr, str_, Xva, yva, sva in cached:
        m = model_factory()
        if task == "clf":
            m.fit(Xtr, ytr); rows.append(clf_metrics(m, Xva, yva))
        else:
            m.fit(Xtr, str_); p = m.predict(Xva)
            rows.append({"spearman": spearmanr(p, sva)[0], "mae": float(np.mean(np.abs(p - sva)))})
    return pd.DataFrame(rows)


# ---------------------------- hyper-parameter search ----------------------------
RF_SPACE = {"n_estimators": [100, 200, 400], "max_depth": [None, 6, 12], "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", 0.5]}
HGB_SPACE = {"learning_rate": [0.03, 0.06, 0.1, 0.2], "max_depth": [None, 3, 5], "max_leaf_nodes": [15, 31, 63],
             "l2_regularization": [0.0, 0.5, 2.0]}


def _score(cls, params, cached):
    mk = lambda: cls(random_state=SEED, **params) if cls is not RandomForestClassifier else cls(random_state=SEED, n_jobs=-1, **params)
    df = cv_eval(mk, cached)
    return df.macro_f1.mean()


def grid_search(cls, space, cached):
    keys = list(space)
    res = [(dict(zip(keys, vals)), _score(cls, dict(zip(keys, vals)), cached)) for vals in itertools.product(*space.values())]
    return sorted(res, key=lambda r: -r[1])


def random_search(cls, space, cached, n_iter=12, seed=SEED):
    rng = random.Random(seed)
    res = []
    for _ in range(n_iter):
        p = {k: rng.choice(v) for k, v in space.items()}
        res.append((p, _score(cls, p, cached)))
    return sorted(res, key=lambda r: -r[1])


def optuna_search(cls, space, cached, n_trials=20):
    """Bayesian optimisation (TPE). Returns None when Optuna is not installed."""
    try:
        import optuna
    except Exception:
        return None
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        p = {k: trial.suggest_categorical(k, v) for k, v in space.items()}
        return _score(cls, p, cached)
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(objective, n_trials=n_trials)
    return [(st.best_params, st.best_value)]
