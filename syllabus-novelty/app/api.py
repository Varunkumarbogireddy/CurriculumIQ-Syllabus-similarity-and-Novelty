"""FastAPI service:  uvicorn app.api:app --reload   (docs at /docs)"""
import io, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fastapi import FastAPI, File, UploadFile, Query
from src.service import load_bundle, analyze, course_from_file, novelty_band

app = FastAPI(title="Syllabus Similarity & Novelty API", version="1.0")
bundle = load_bundle()


@app.get("/health")
def health():
    return {"status": "ok", **{k: bundle["meta"][k] for k in ("best_classifier", "backend", "n_courses")}}


async def _run(file, top_n):
    course = course_from_file(io.BytesIO(await file.read()), file.filename)
    return analyze(bundle, course, top_n=top_n)


@app.post("/compare")
async def compare(file: UploadFile = File(...), top_n: int = Query(5, ge=1, le=50)):
    res = await _run(file, top_n)
    return {"closest": res["ranked"].round(4).to_dict("records"), "novelty": round(res["novelty"], 4),
            "interpretation": res["interpretation"], "vocab_coverage": round(res["vocab_coverage"], 3)}


@app.post("/novelty")
async def novelty(file: UploadFile = File(...)):
    res = await _run(file, 3)
    return {"novelty": round(res["novelty"], 4), "band": novelty_band(res["novelty"]),
            "unit_coverage": round(res["coverage"], 4), "closest_course": res["top_id"]}
