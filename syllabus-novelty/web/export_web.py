"""Train browser-sized supervised models on the same features the JS computes, then build web/index.html.
python web/export_web.py   (run from project root)"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import sys, json, math, re, pathlib
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from src.ingest import load_corpus
from src.models import split_courses, pairs_within

EXTRA = {"course","unit","students","student","understand","introduce","introduction","emphasis","covers","concepts","basic","basics","topics","including","using"}
STOP = sorted(set(ENGLISH_STOP_WORDS) | EXTRA)
SUF = ["ations","ation","ings","ing","ies","ness","ment","ers","ed","es","s"]
TAU, NW = 0.3, 0.6
FEATS = ["tfidf_cos_doc","sec_maxmean","sec_topk_mean","sec_frac_matched","cos_objectives","cos_outcomes","cos_units",
         "topic_jaccard","keyword_jaccard","textbook_overlap","prereq_overlap","len_ratio"]
SS = set(STOP)
def lemma(t):
    for s in SUF:
        if t.endswith(s) and len(t) - len(s) >= 4: return t[:-len(s)]
    return t
tok = lambda t: [lemma(x) for x in re.findall(r"[a-z][a-z0-9+#]{1,}", re.sub(r"\s+", " ", t or "").lower()) if x not in SS]

def fields(c):
    S = c.sections
    return dict(id=c.course_id, title=c.title, dept=c.dept, doc=c.full_text, obj=S.get("objectives", ""), out=S.get("outcomes", ""),
                uni=S.get("units", ""), books=S.get("textbooks", ""), pre=S.get("prerequisites", ""), units=[[t, d] for t, d in c.units])

def build_idf(cs):
    df = Counter(); 
    for c in cs: df.update(set(tok(c["doc"])))
    n = len(cs); return {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}

def make(idf):
    def vec(tokens):
        tf = Counter(tokens); v = {t: (1 + math.log(c)) * idf[t] for t, c in tf.items() if t in idf}
        n = math.sqrt(sum(x * x for x in v.values())); return {t: x / n for t, x in v.items()} if n else {}
    def cos(a, b):
        if len(a) > len(b): a, b = b, a
        return sum(w * b.get(t, 0) for t, w in a.items())
    def rep(c):
        dt = tok(c["doc"]); dv = vec(dt)
        return dict(dv=dv, obj=vec(tok(c["obj"])), out=vec(tok(c["out"])), uni=vec(tok(c["uni"])), units=[vec(tok(t + ". " + d)) for t, d in c["units"]],
                    ukw={w for t, _ in c["units"] for w in tok(t)}, top=set(t for t, _ in sorted(dv.items(), key=lambda x: (-x[1], x[0]))[:20]),
                    books=set(tok(c["books"])), pre=set(tok(c["pre"])), n=len(dt))
    jac = lambda a, b: len(a & b) / len(a | b) if (a or b) else 0.0
    def feats(A, B):
        S = np.array([[cos(a, b) for b in B["units"]] for a in A["units"]]); rm, cm = S.max(1), S.max(0); fl = np.sort(S.ravel())[::-1]
        return [cos(A["dv"], B["dv"]), .5 * (rm.mean() + cm.mean()), fl[:min(3, fl.size)].mean(), .5 * ((rm >= TAU).mean() + (cm >= TAU).mean()),
                cos(A["obj"], B["obj"]), cos(A["out"], B["out"]), cos(A["uni"], B["uni"]), jac(A["ukw"], B["ukw"]), jac(A["top"], B["top"]),
                jac(A["books"], B["books"]), jac(A["pre"], B["pre"]), min(A["n"], B["n"]) / max(A["n"], B["n"], 1)]
    return rep, feats

def table(pairs, courses, idf):
    rep, feats = make(idf); R = {c["id"]: rep(c) for c in courses}
    return np.array([feats(R[a], R[b]) for a, b in zip(pairs.a_id, pairs.b_id)])

def fit(X, y, s):
    sc = StandardScaler().fit(X); Z = sc.transform(X)
    lr = LogisticRegression(max_iter=3000).fit(Z, y); rg = Ridge(alpha=1.0).fit(Z, s); return sc, lr, rg

store = load_corpus("data/raw/syllabi"); C = {k: fields(v) for k, v in store.items()}
pairs = pd.read_csv("data/processed/pairs.csv"); pairs = pairs[pairs.a_id.isin(C) & pairs.b_id.isin(C)].reset_index(drop=True)
ids = sorted(set(pairs.a_id) | set(pairs.b_id)); trn, tst = split_courses(ids, [C[i]["dept"] for i in ids], 0.25)
ptr, pte = pairs_within(pairs, trn), pairs_within(pairs, tst)
idf_tr = build_idf([C[i] for i in trn])
sc, lr, rg = fit(table(ptr, [C[i] for i in trn], idf_tr), ptr.label, ptr.similarity)
Xte = sc.transform(table(pte, [C[i] for i in tst], idf_tr))
metrics = dict(test_macro_f1=round(f1_score(pte.label, lr.predict(Xte), average="macro"), 3),
               test_spearman=round(float(spearmanr(np.clip(rg.predict(Xte), 0, 1), pte.similarity)[0]), 3), n_test_pairs=len(pte))
print("hold-out (course-split):", metrics)
from sklearn.metrics import confusion_matrix, classification_report
LB = ["Low", "Medium", "High"]; pr_ = lr.predict(Xte)
ev = dict(cm=confusion_matrix(pte.label, pr_, labels=LB).tolist(), labels=LB, report=classification_report(pte.label, pr_, labels=LB, output_dict=True, zero_division=0),
          n_train=len(ptr), n_test=len(pte), train_courses=len(trn), test_courses=len(tst))
allc = list(C.values()); idf = build_idf(allc); sc, lr, rg = fit(table(pairs, allc, idf), pairs.label, pairs.similarity)
data = dict(courses=allc, idf={k: round(v, 6) for k, v in idf.items()}, stop=STOP, feats=FEATS, tau=TAU, nw=NW, metrics=metrics,
            model=dict(classes=list(lr.classes_), mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_.tolist(), icpt=lr.intercept_.tolist(),
                       rcoef=rg.coef_.tolist(), ricpt=float(rg.intercept_)))
from sklearn.manifold import MDS
rep_, feats_ = make(idf); RR = [rep_(c) for c in allc]; n = len(allc); ids_ = [c["id"] for c in allc]
iu = [(i, j) for i in range(n) for j in range(i + 1, n)]
Z = sc.transform(np.array([feats_(RR[i], RR[j]) for i, j in iu])); P = lr.predict_proba(Z); sm = np.clip(rg.predict(Z), 0, 1); cl = lr.classes_[P.argmax(1)]
M = np.eye(n)
for (i, j), v in zip(iu, sm): M[i, j] = M[j, i] = v
xy = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=1, max_iter=300).fit_transform(1 - M)
xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
dep = sorted({c["dept"] for c in allc}); di = {d: k for k, d in enumerate(dep)}; dm = np.zeros((len(dep), len(dep))); dc = np.zeros_like(dm)
for (i, j), v in zip(iu, sm):
    a, b = di[allc[i]["dept"]], di[allc[j]["dept"]]; dm[a, b] += v; dc[a, b] += 1
    if a != b: dm[b, a] += v; dc[b, a] += 1
top = np.argsort(-sm)[:20]; ent = -(P * np.log(P + 1e-9)).sum(1); rs = np.random.RandomState(1)
unc = list(np.argsort(-ent)[:100]); rnd = list(rs.choice(np.setdiff1d(np.arange(len(iu)), unc), 100, replace=False)); pool = unc + rnd; rs.shuffle(pool)
data.update(ev=ev, ins=dict(map=[[ids_[k], round(float(xy[k, 0]), 4), round(float(xy[k, 1]), 4)] for k in range(n)], depts=dep, dmat=np.round(dm / np.maximum(dc, 1), 3).tolist(),
    top=[[ids_[iu[k][0]], ids_[iu[k][1]], round(float(sm[k]), 3), str(cl[k])] for k in top], cls={c: int((cl == c).sum()) for c in LB}, n_pairs=len(iu)),
    pool=[[ids_[iu[k][0]], ids_[iu[k][1]], str(cl[k]), round(float(sm[k]), 3)] for k in pool], ev_=None)
data.pop("ev_"); data["ev"]["note"] = "course-grouped hold-out, synthetic demo data"
pathlib.Path("web/data.json").write_text(json.dumps(data, separators=(",", ":")))
tpl = pathlib.Path("web/template.html").read_text(encoding="utf8")
html = tpl.replace("/*CORE*/", pathlib.Path("web/core.js").read_text()).replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
pathlib.Path("web/index.html").write_text(html, encoding="utf8"); print("wrote web/index.html", len(html) // 1024, "KB")
