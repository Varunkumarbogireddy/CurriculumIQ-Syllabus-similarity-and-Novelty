"""Streamlit faculty dashboard:  streamlit run app/streamlit_app.py"""
import io, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from src.service import load_bundle, analyze, course_from_file, novelty_band
from src.ingest import parse_text
from src.explain import FEATURE_HELP, highlight
from src.report import build_html

st.set_page_config(page_title="Syllabus Similarity & Novelty", page_icon="📚", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(120deg,#3730a3,#7c3aed);padding:26px 30px;border-radius:16px;color:#fff;margin-bottom:18px}
.hero h1{margin:0;font-size:30px}.hero p{margin:4px 0 0;opacity:.9}
.kpi{background:#f5f3ff;border-radius:14px;padding:16px 18px;border:1px solid #e0e7ff}
.kpi b{font-size:30px;color:#4338ca}.kpi span{color:#6b7280;font-size:13px}
mark{background:#fde68a;border-radius:3px;padding:0 2px}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>📚 Syllabus Similarity & Curriculum Novelty</h1>'
            '<p>Upload a proposed syllabus. See what it overlaps with, why, and how novel it is.</p></div>', unsafe_allow_html=True)


@st.cache_resource
def get_bundle():
    return load_bundle()


try:
    bundle = get_bundle()
except Exception:
    st.error("Model bundle not found. Run `python train.py` first (see README).")
    st.stop()
store = bundle["clf"].named_steps["features"].store

with st.sidebar:
    st.header("Input")
    mode = st.radio("Source", ["Upload file", "Paste text", "Try an existing syllabus"])
    top_n = st.slider("Courses to show", 3, 20, 8)
    st.caption(f"Corpus: {bundle['meta']['n_courses']} courses · model: {bundle['meta']['best_classifier']} · "
               f"embeddings: {bundle['meta']['backend']}")
    st.caption("⚠️ Decision support only — read the matched sections before acting.")

course, exclude = None, None
if mode == "Upload file":
    f = st.file_uploader("PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
    if f:
        course = course_from_file(io.BytesIO(f.getvalue()), f.name)
elif mode == "Paste text":
    t = st.text_area("Paste syllabus text (use headings like Objectives:, Syllabus:, Unit 1: ...)", height=260)
    if t.strip():
        course = parse_text(t, "UPLOADED", "UPLOAD")
else:
    pick = st.selectbox("Existing course", sorted(store))
    course = parse_text(store[pick].raw_text, "UPLOADED", "UPLOAD"); exclude = pick
    st.caption("This course is excluded from the comparison pool so you can see how its neighbours rank.")

if not course:
    st.info("Provide a syllabus to begin.")
    st.stop()
if not course.units:
    st.warning("No 'Unit n:' structure detected — the whole text is treated as one unit, so section-level results will be coarse.")

with st.spinner("Comparing against the curriculum…"):
    res = analyze(bundle, course, top_n=top_n, exclude_id=exclude)

if res["vocab_coverage"] < 0.6:
    st.warning(f"Only {res['vocab_coverage']*100:.0f}% of this syllabus's vocabulary was seen when the model was trained. "
               "Scores may be unreliable (domain shift) — add similar syllabi to the corpus and retrain.")

c1, c2, c3 = st.columns(3)
top = res["ranked"].iloc[0]
c1.markdown(f'<div class="kpi"><b>{res["novelty"]:.2f}</b><br><span>Novelty · {novelty_band(res["novelty"])}</span></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="kpi"><b>{top.similarity:.2f}</b><br><span>Closest: {top.course_id} · {top.title}</span></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="kpi"><b>{res["coverage"]*100:.0f}%</b><br><span>Units with a close counterpart</span></div>', unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs(["🔎 Ranked matches", "🧩 Section comparison", "🧠 Why similar?", "📄 Report"])
with t1:
    r = res["ranked"]
    fig = px.bar(r.iloc[::-1], x="similarity", y=r.iloc[::-1].course_id + " · " + r.iloc[::-1].title.str[:38], orientation="h",
                 color="overlap_class", color_discrete_map={"High": "#dc2626", "Medium": "#f59e0b", "Low": "#10b981"}, range_x=[0, 1])
    fig.update_layout(height=420, yaxis_title=None, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(r[["course_id", "title", "dept", "similarity", "overlap_class", "p_Low", "p_Medium", "p_High"]]
                 .style.format({"similarity": "{:.2f}", "p_Low": "{:.2f}", "p_Medium": "{:.2f}", "p_High": "{:.2f}"}), use_container_width=True)
with t2:
    pick = st.selectbox("Compare against", list(res["ranked"].course_id), index=0)
    from src.explain import align_sections
    ext = bundle["clf"].named_steps["features"]; ext.store["__UPLOADED__"] = course
    try:
        M, matches, shared = align_sections(ext, "__UPLOADED__", pick)
    finally:
        ext.store.pop("__UPLOADED__", None)
    h = go.Figure(go.Heatmap(z=M.values, x=[c[:30] for c in M.columns], y=[i[:30] for i in M.index], colorscale="Purples", zmin=0, zmax=1,
                             text=M.round(2).values, texttemplate="%{text}"))
    h.update_layout(height=60 * max(len(M), 5) + 120, margin=dict(l=0, r=0, t=10, b=0), yaxis_autorange="reversed")
    st.plotly_chart(h, use_container_width=True)
    st.dataframe(matches.style.format({"similarity": "{:.2f}"}), use_container_width=True)
    st.markdown("**Shared topics:** " + (", ".join(shared[:30]) or "—"))
    st.markdown(highlight(store[pick].sections.get("units", "")[:1200], shared), unsafe_allow_html=True)
with t3:
    st.write(res["interpretation"])
    c = res["contrib"].head(8)[::-1]
    f = px.bar(x=c.values, y=[FEATURE_HELP[i] for i in c.index], orientation="h", color=(c.values > 0),
               color_discrete_map={True: "#16a34a", False: "#dc2626"})
    f.update_layout(showlegend=False, height=340, xaxis_title=f"Effect on P(High overlap) with {res['top_id']}", yaxis_title=None)
    st.plotly_chart(f, use_container_width=True)
    st.caption("Occlusion attribution: each feature is replaced by its training median and the drop in P(High) is shown.")
with t4:
    html = build_html(res, course, bundle)
    st.download_button("⬇️ Download HTML report (print to PDF from your browser)", html, file_name="novelty_report.html", mime="text/html")
    st.components.v1.html(html, height=700, scrolling=True)
