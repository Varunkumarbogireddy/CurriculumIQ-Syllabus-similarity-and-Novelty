"""Self-contained HTML report (print to PDF from any browser) for curriculum committees."""
from __future__ import annotations
import base64, io, datetime, html
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .explain import FEATURE_HELP, highlight
from .service import novelty_band

CSS = """body{font-family:Inter,Segoe UI,Arial,sans-serif;color:#1f2937;max-width:900px;margin:30px auto;padding:0 18px}
h1{color:#3730a3;margin-bottom:0}h2{color:#4f46e5;border-bottom:2px solid #e0e7ff;padding-bottom:4px;margin-top:32px}
.card{background:#eef2ff;border-radius:12px;padding:14px 18px;margin:10px 0}.big{font-size:34px;font-weight:700;color:#3730a3}
table{border-collapse:collapse;width:100%;font-size:14px}th{background:#4f46e5;color:#fff;text-align:left;padding:7px}
td{padding:7px;border-bottom:1px solid #e5e7eb}mark{background:#fde68a;padding:0 2px;border-radius:3px}.small{color:#6b7280;font-size:12px}"""


def _png(fig) -> str:
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=130, bbox_inches="tight"); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def similarity_bar(ranked):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    r = ranked.iloc[::-1]
    ax.barh([f"{i} · {t[:34]}" for i, t in zip(r.course_id, r.title)], r.similarity, color="#4f46e5")
    ax.set_xlim(0, 1); ax.set_xlabel("Predicted similarity"); ax.set_title("Most similar existing courses")
    return fig


def heatmap(M):
    fig, ax = plt.subplots(figsize=(6.2, 0.55 * max(len(M), 4) + 1.4))
    im = ax.imshow(M.values, cmap="Purples", vmin=0, vmax=1)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([c[:22] for c in M.columns], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels([c[:26] for c in M.index], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M.values[i, j] > .55 else "#111")
    fig.colorbar(im, shrink=.8); ax.set_title("Unit-to-unit semantic similarity")
    return fig


def contrib_bar(c):
    c = c.head(8)[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.barh([FEATURE_HELP[f][:44] for f in c.index], c.values, color=["#16a34a" if v > 0 else "#dc2626" for v in c.values])
    ax.axvline(0, color="k", lw=.8); ax.set_title("What drives the 'High overlap' probability for the top match")
    return fig


def build_html(res: dict, course, bundle) -> str:
    r = res["ranked"]; top = r.iloc[0]
    rows = "".join(f"<tr><td>{html.escape(x.course_id)}</td><td>{html.escape(x.title)}</td><td>{x.dept}</td>"
                   f"<td>{x.similarity:.2f}</td><td>{x.overlap_class}</td></tr>" for x in r.itertuples())
    m = res["matches"]
    mrows = "".join(f"<tr><td>{html.escape(x.unit_a)}</td><td>{html.escape(x.unit_b)}</td><td>{x.similarity:.2f}</td>"
                    f"<td>{'overlap' if x.matched else 'distinct'}</td></tr>" for x in m.itertuples())
    cand = bundle["clf"].named_steps["features"].store[res["top_id"]]
    shared = ", ".join(res["shared"][:25]) or "—"
    return f"""<!doctype html><html><head><meta charset=utf-8><title>Curriculum novelty report</title><style>{CSS}</style></head><body>
<h1>Curriculum Novelty Report</h1><div class=small>Generated {datetime.date.today():%d %b %Y} · model: {bundle['meta']['best_classifier']} · embeddings: {bundle['meta']['backend']}</div>
<h2>Proposed course</h2><div class=card><b>{html.escape(course.title or 'Untitled')}</b><br>{len(course.units)} units detected</div>
<div class=card><span class=big>{res['novelty']:.2f}</span> novelty (0 = duplicate, 1 = entirely new) — <b>{novelty_band(res['novelty'])}</b><br>
<span class=small>{res['coverage']*100:.0f}% of the proposed units have a close counterpart in the existing curriculum.</span></div>
<h2>Closest existing courses</h2><img src="{_png(similarity_bar(r))}" width=640>
<table><tr><th>ID</th><th>Title</th><th>Dept</th><th>Similarity</th><th>Overlap class</th></tr>{rows}</table>
<h2>Why is “{html.escape(top.title)}” similar?</h2><p><b>Model reading:</b> {html.escape(res['interpretation'])}</p>
<img src="{_png(contrib_bar(res['contrib']))}" width=560>
<h2>Section-level comparison with {html.escape(top.course_id)}</h2><img src="{_png(heatmap(res['matrix']))}" width=560>
<table><tr><th>Proposed unit</th><th>Best match in {html.escape(top.course_id)}</th><th>Sim.</th><th>Verdict</th></tr>{mrows}</table>
<p><b>Shared topics / keywords:</b> {html.escape(shared)}</p>
<p>{highlight(cand.sections.get('units', '')[:900], res['shared'])}</p>
<h2>Caveats</h2><p class=small>Similarity is a decision-support signal, not a verdict. The model was trained on human-labelled pairs and can miss
differences in depth, level or pedagogy. Committees should read the matched sections before acting.</p></body></html>"""
