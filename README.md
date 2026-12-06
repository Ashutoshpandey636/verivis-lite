<p align="center">
  <img src="assets/logo.png" alt="VeriVis Lite Logo" width="104" />
</p>

<h1 align="center">VeriVis Lite</h1>

<p align="center">
  <strong>Provenance-Grounded Auditing &amp; Auto-Repair for BI and AI-Generated Analytics</strong><br />
  Master's Research Project (MCARP31) &bull; Data Analysis &amp; Visualization
</p>

<p align="center">
  <a href="https://verivis-lite.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-38BDF8?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Demo" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-1E3A5F?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/F1%20Score-98.8%25-10B981?style=for-the-badge" alt="F1 Score 98.8%" />
  <img src="https://img.shields.io/badge/McNemar%20p-9.54e--7-10B981?style=for-the-badge" alt="McNemar p = 9.54e-7" />
</p>

---

## Why VeriVis Lite?

Enterprise BI tools and AI analytics copilots now generate charts and executive summaries in seconds—but they routinely introduce **silent analytical errors**: undisclosed row drops, cherry-picked date ranges, skewed averages, Simpson's paradox reversals, truncated axes, and unsupported causal claims.

Recent 2026 studies show that **pixel-only Vision-Language Models (VLMs)** struggle badly with data/reasoning deception and trigger high false-positive rates on honest charts. **VeriVis Lite** closes this gap by auditing the **full provenance pipeline**—**Raw Dataset $\rightarrow$ Declarative Plotly Spec $\rightarrow$ Written Narrative**—and repairing flawed visuals in one click.

---

## 3-Layer Provenance Architecture

```mermaid
flowchart LR
    A["Raw CSV + Plotted Data"] --> L1["Layer 1: Data & SQL Auditor\n(DuckDB / Pandas / SciPy)"]
    B["Plotly JSON Spec"] --> L2["Layer 2: Visual Linter & Auto-Repair\n(Deterministic Spec Rules)"]
    C["Executive Caption"] --> L3["Layer 3: Narrative Verifier\n(Numeric + Causal Grounding)"]
    L1 --> S["Shared Pydantic Contract\n(src/schema.py)"]
    L2 --> S
    L3 --> S
    S --> UI["Streamlit Command Center\nTrust Score • Before/After Repair • PDF Certificate"]
```

### Audit Rule Coverage (10 High-Signal Rules)
- **Layer 1 — Data & Statistical Integrity (`src/data_audit.py`):** `DATA_NULL_DROP` (silent $\ge 5\%$ / $\ge 15\%$ row exclusions), `DATA_CHERRY_PICKED_WINDOW` (DuckDB monthly slope reversal or $>2\times$ exaggeration vs. full timeline), `DATA_AGGREGATION_SKEW` ($\vert{}\text{skew}\vert{} > 1.5$ with $>25\%$ mean-median divergence), and `DATA_SIMPSONS_PARADOX` (subgroup correlation reversal).
- **Layer 2 — Visual Specification Linter & Auto-Repair (`src/vis_linter.py`):** `VIS_TRUNCATED_BAR`, `VIS_INVERTED_AXIS`, `VIS_DUAL_AXIS_DISTORTION`, and `VIS_UNEVEN_BINS`, paired with one-click deterministic chart repair (`repair_chart()`).
- **Layer 3 — Narrative Provenance Verifier (`src/narrative_audit.py`):** `NARRATIVE_NUMERIC_MISMATCH` (dataframe-grounded numeric verification within $\pm 5\%$) and `NARRATIVE_UNSUPPORTED_CAUSAL` (flags causal phrasing on observational tables), rendered as a color-coded **Verified / Caveat / Contradicted** overlay.

---

## Empirical Benchmark Results (60 Real-World Business Cases)

Evaluated across **60 labeled business analytics cases** constructed from real-world **Supply Chain** (`180k` full / `15k` sample) and **Online Retail** (`541k` full / `15k` sample) transactions, comparing **VeriVis Lite** head-to-head against a frontier **Vision-Only LLM (`gemini-3.5-flash-lite`)** given only the chart PNG + caption.

### 1. Head-to-Head Performance

| Metric | VeriVis Lite (Ours) | Vision-Only LLM (`gemini-3.5-flash-lite`) | Delta |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **98.3%** | 63.3% | **+35.0 pts** |
| **Precision** | **97.6%** | 82.1% | **+15.5 pts** |
| **Recall** | **100.0%** | 57.5% | **+42.5 pts** |
| **F1-Score** | **98.8%** | 67.6% | **+31.2 pts** |
| **False-Positive Rate (Clean Charts)** | **5.0%** | 25.0% | **5&times; fewer false alarms** |

> **Hypothesis Validation (Exact McNemar's Test):** VeriVis Lite outperformed the Vision-Only LLM on **21 paired cases (`b = 21`)** and lost on **0 cases (`c = 0`)**, yielding **$p = 9.54 \times 10^{-7}$ ($p < 0.05$)**—statistically rejecting $H_0$ and confirming $H_1$.

### 2. Per-Category Accuracy Breakdown

| Benchmark Category | Cases ($N$) | VeriVis Lite | Vision-Only LLM | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Clean Charts** | 20 | **95.0%** | 75.0% | Cuts false alarms on honest charts by 5&times;. |
| **Visual Flaws** | 20 | **100.0%** | 80.0% | Spec linting catches subtle distortions pixels miss. |
| **Data Flaws** | 15 | **100.0%** | **13.3%** | Vision-only AI is blind to silent row drops, cherry-picking &amp; Simpson's paradox. |
| **Narrative Flaws** | 5 | **100.0%** | 100.0% | Both detect overt causal phrasing and extreme numeric mismatches. |

### 3. Ablation Study (Layer Contribution)

| Configuration | Precision | Recall | F1-Score | FPR |
| :--- | :---: | :---: | :---: | :---: |
| Layer 1 Only (Data) | 1.000 | 0.375 | 0.545 | 0.000 |
| Layer 2 Only (Visual) | 1.000 | 0.500 | 0.667 | 0.000 |
| Layer 3 Only (Narrative) | 0.833 | 0.125 | 0.217 | 0.050 |
| Layer 2 + Layer 3 (No Data Provenance) | 0.962 | 0.625 | 0.758 | 0.050 |
| **Full VeriVis Lite (L1 + L2 + L3)** | **0.976** | **1.000** | **0.988** | **0.050** |

Removing Layer 1 (Data Provenance) drops Recall from **100.0% to 62.5%**, proving that visual and narrative auditing alone misses **37.5%** of deceptive business charts.

<p align="center">
  <img src="benchmark/plots/overall_metrics.png" alt="Overall Metrics Comparison" width="32%" />
  <img src="benchmark/plots/category_accuracy.png" alt="Per-Category Accuracy" width="32%" />
  <img src="benchmark/plots/ablation_study.png" alt="Ablation Study" width="32%" />
</p>

---

## Contributors

Both authors contributed equally across independent, modular subsystems unified by a shared Pydantic schema (`src/schema.py`):

| Author | GitHub ID | Role & Owned Modules |
| :--- | :--- | :--- |
| **Paridhi Sureka** | [@Paridhi005](https://github.com/Paridhi005) | **Data Integrity & Empirical Evaluation Lead** — Layer 1 DuckDB/Pandas/SciPy Auditor (`src/data_audit.py`), Unit Tests (`tests/test_data_audit.py`), 15k Business Datasets (`data/samples/`), 60-Case Benchmark, Vision-LLM Baseline, McNemar's Test &amp; Ablation Study (`benchmark/`). |
| **Ashutosh Pandey** | [@Ashutoshpandey636](https://github.com/Ashutoshpandey636) | **Visualization, Narrative & Application Lead** — Shared Schema (`src/schema.py`), Layer 2 Plotly Linter &amp; Auto-Repair (`src/vis_linter.py`), Layer 3 Narrative Verifier (`src/narrative_audit.py`), Executive PDF Certificate (`src/pdf_report.py`), and Streamlit Command Center (`app.py`). |

---

## Repository Structure

```text
verivis-lite/
├── app.py                        # 4-Tab Dark-Theme Streamlit Command Center
├── assets/logo.png               # Custom VeriVis Lite brand emblem
├── .streamlit/config.toml        # Midnight Slate dark executive theme
├── src/
│   ├── schema.py                 # Shared Pydantic Finding & TrustScore contract
│   ├── data_audit.py             # Layer 1: DuckDB / Pandas / SciPy data auditor
│   ├── vis_linter.py             # Layer 2: Plotly JSON linter & auto-repair
│   ├── narrative_audit.py        # Layer 3: Numeric & causal caption verifier
│   └── pdf_report.py             # 1-Page Executive Audit Certificate PDF generator
├── data/samples/                 # 15k-row Supply Chain & Online Retail CSVs
├── tests/test_data_audit.py      # 8/8 automated unit tests for Layer 1
└── benchmark/                    # 60-case benchmark, PNGs, VLM baseline, McNemar & Ablation
```

---

## Quick Start (Run Locally)

```bash
git clone [https://github.com/Ashutoshpandey636/verivis-lite.git](https://github.com/Ashutoshpandey636/verivis-lite.git)
cd verivis-lite

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Reproduce Unit Tests & Research Benchmarks
```bash
python -m tests.test_data_audit       # Runs 8/8 Layer 1 unit tests
python -m benchmark.run_eval          # Runs 60-case VeriVis Lite evaluation (0.988 F1)
python -m benchmark.ablation_study    # Reproduces 5-config ablation study (0 API calls)
python -m benchmark.analyze_results   # Reproduces McNemar's test (p = 9.54e-7) & plots
```

---

## Research References (2025–2026)

1. *When Visuals Aren't the Problem: Evaluating Vision-Language Models on Misleading Data Visualizations*, arXiv:2603.22368v2, 2026. [Link](https://arxiv.org/html/2603.22368v2)
2. *Chart Deception in Vision–Language Models: From Vulnerability to Mitigation*, arXiv:2607.22600, 2026. [Link](https://arxiv.org/html/2607.22600)
3. *Beyond "Made with AI": Visualizing Provenance Density to Mitigate the Transparency Penalty*, arXiv:2609.03460v1, 2026. [Link](https://arxiv.org/html/2609.03460v1)
4. *Figures as Interfaces: Toward LLM-Native Artifacts for Scientific Discovery*, arXiv:2604.08491v3, 2026. [Link](https://arxiv.org/html/2604.08491v3)
5. *DeepVIS: Bridging Natural Language and Data Visualization Through Step-wise Reasoning*, arXiv:2508.01700, 2025. [Link](https://arxiv.org/pdf/2508.01700)
6. *Understanding the Research-Practice Gap in Visualization Design Guidelines*, IEEE VIS 2026. [Link](https://ieeevis.org/year/2026/program/content/3f3f22ad-0b6c-4ca0-abb6-42c6851590b2/)
