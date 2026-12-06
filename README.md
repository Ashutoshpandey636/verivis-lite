<p align="center">
<img src="assets/logo.png" alt="VeriVis Lite Logo" width="88" />
</p><h1 align="center">VeriVis Lite</h1><p align="center">
<strong>Provenance-Grounded Auditing for BI &amp; AI-Generated Analytics</strong><br />
Master's Research Project (MCARP31)
</p><p align="center">
<img src="https://img.shields.io/badge/Python-3.10%2B-38BDF8?style=flat-square" alt="Python 3.10+" />
<img src="https://img.shields.io/badge/Streamlit-Command%20Center-0B1120?style=flat-square" alt="Streamlit" />
<img src="https://img.shields.io/badge/VeriVis%20F1-98.8%25-10B981?style=flat-square" alt="VeriVis F1 98.8%" />
<img src="https://img.shields.io/badge/McNemar%20p-9.54e--7-10B981?style=flat-square" alt="McNemar p = 9.54e-7" />
</p>OverviewVeriVis Lite is a 3-layer auditing and auto-repair platform that catches data, visual, and narrative misinformation in business charts and AI-generated executive summaries before they reach decision-makers.Given a CSV dataset, a Plotly chart specification (or in-app chart), and a written caption, VeriVis Lite:Layer 1 — Data & Statistical Integrity (src/data_audit.py): Audits the underlying dataset for missingness, extreme outliers, skewed aggregations, and sample/date anomalies.Layer 2 — Visual Specification Linter & Auto-Repair (src/vis_linter.py): Deterministically inspects Plotly JSON for truncated bar baselines (VIS_TRUNCATED_BAR), inverted axes (VIS_INVERTED_AXIS), dual-axis scale distortion (VIS_DUAL_AXIS_DISTORTION), and uneven bin widths (VIS_UNEVEN_BINS), then generates a side-by-side Auto-Repaired Chart.Layer 3 — Narrative & Caption Provenance (src/narrative_audit.py): Verifies numeric and percentage claims against dataset statistics within ±5% tolerance, flags unsupported causal phrasing on observational data, and renders a color-coded Provenance Overlay (Verified, Caveat, Contradicted).Trust Score & Audit Certificate (app.py, src/pdf_report.py): Computes a transparent Trust Score (0–100) (before vs. after auto-repair), provides a Live AI Copilot Guardrail (offline-safe demo + optional Gemini API), and exports a 1-page Executive Audit Certificate PDF.60-Case Empirical Benchmark ResultsEvaluated head-to-head across 60 real-world business chart audit cases derived from Supply Chain and Online Retail datasets (Clean, Data Flaw, Visual Flaw, and Narrative Flaw):SystemEvaluation SetF1 ScoreF1 Gain vs. BaselineStatistical Significance (McNemar's Test)VeriVis Lite (3-Layer Provenance Engine)60 Cases98.8% (0.988)+31.2 ptsp = 9.54e-7 (H1 Statistically Proven, p < 0.05)Gemini 3.5 Flash Lite (Vision-Only LLM)60 Cases67.6% (0.676)Baseline—<p align="center">
<img src="benchmark/plots/overall_metrics.png" alt="Overall Detection Metrics" width="48%" />
<img src="benchmark/plots/category_accuracy.png" alt="Category Accuracy Breakdown" width="48%" />
</p>Co-Authors & ContributionsBoth teammates contributed equally across independent, modularly owned subsystems integrated through a shared Pydantic contract (src/schema.py):RoleTeam MemberCore Responsibilities & Owned ModulesPerson A[Person A Name]Data Integrity Engine (src/data_audit.py), 15k-Row Sample Datasets (data/samples/), 60-Case Benchmark Suite & Vision-Only LLM Statistical Evaluation (benchmark/)Person B[Person B Name]Visual Linter & Auto-Repair (src/vis_linter.py), Narrative & Caption Provenance Verifier (src/narrative_audit.py), Executive PDF Certificate (src/pdf_report.py), and Streamlit Command Center (app.py)Quick Start (Run Locally)git clone https://github.com/<your-username>/verivis-lite.git
cd verivis-lite

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
Open http://localhost:8501 in your browser. All 4 tabs—Live AI Copilot Guardrail, Benchmark Explorer (60 Real Cases), Upload Your Own Chart, and Research & Benchmark Results—work out of the box without requiring an API key.Deploying to Streamlit Community CloudPush your merged main branch to GitHub.In Streamlit Community Cloud, select the repository, branch main, and main file path app.py.(Optional) Add GEMINI_API_KEY = "your-key" under App Settings → Secrets to enable live Gemini Copilot mode alongside the built-in offline demo engine.