demo-data:   ; python scripts/make_demo_data.py          # DEMO ONLY - synthetic syllabi
eda:         ; python -m src.eda
train:       ; python train.py
quick:       ; python train.py --quick --folds 3
test:        ; python -m pytest -q
app:         ; streamlit run app/streamlit_app.py
api:         ; uvicorn app.api:app --reload
annotate:    ; python scripts/make_annotation_sheet.py --n 600 --shared 120
aggregate:   ; python scripts/aggregate_annotations.py
