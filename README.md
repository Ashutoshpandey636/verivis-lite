# VeriVis Lite (MCARP31)

A Streamlit web application that audits business charts for **data**, **visual**, and **narrative** misinformation, computes a **Trust Score (0–100)**, displays a side-by-side **Auto-Repaired Plotly chart**, and highlights caption provenance.

## File Ownership
- **Shared (agreed Day 1):** `requirements.txt`, `src/schema.py`
- **Person A owns:** `src/data_audit.py`, `data/samples/`, `benchmark/`
- **Person B owns:** `app.py`, `src/vis_linter.py`, `src/narrative_audit.py`

## Quick Start (Day 1)
```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
streamlit run app.py
```
