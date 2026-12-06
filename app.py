"""VeriVis Lite — Data Trust Command Center (SaaS Dark Theme).

3-Layer Provenance-Grounded Auditing for BI & AI-Generated Analytics:
- Layer 1: Data/SQL Integrity (src/data_audit.py — Person A)
- Layer 2: Visual Spec Linter & Auto-Repair (src/vis_linter.py — Person B)
- Layer 3: Narrative & Caption Provenance (src/narrative_audit.py — Person B)

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import copy
import html
import inspect
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.narrative_audit import run_narrative_audit
from src.schema import Finding, calculate_trust_score, serialize_findings
from src.vis_linter import repair_chart, run_vis_audit

try:
    from src.pdf_report import generate_audit_pdf
except Exception:
    generate_audit_pdf = None

REPO_ROOT = Path(__file__).resolve().parent
LOGO_PATH = REPO_ROOT / "assets" / "logo.png"
BENCHMARK_CASES_PATH = REPO_ROOT / "benchmark" / "cases.json"
COMPARISON_SUMMARY_PATH = REPO_ROOT / "benchmark" / "comparison_summary.json"
OVERALL_METRICS_PLOT = REPO_ROOT / "benchmark" / "plots" / "overall_metrics.png"
CATEGORY_ACCURACY_PLOT = REPO_ROOT / "benchmark" / "plots" / "category_accuracy.png"
SUPPLY_CHAIN_PATH = REPO_ROOT / "data" / "samples" / "supply_chain_sample.csv"
ONLINE_RETAIL_PATH = REPO_ROOT / "data" / "samples" / "online_retail_sample.csv"

EXECUTIVE_PROMPTS = [
    "Show me top segment sales with a punchy chart",
    "Highlight our strongest revenue growth window",
    "Compare average item prices across countries",
]

st.set_page_config(
    page_title="VeriVis Lite",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# SaaS Dark Theme Styling (Midnight Slate — Data Trust Command Center)
# ---------------------------------------------------------------------------


def _render_html(markup: str) -> None:
    """Render raw HTML safely in Streamlit without Markdown indented-code-block parsing."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_command_center_css() -> None:
    """Inject custom Midnight Slate glassmorphism CSS and pill badge styles."""
    _render_html("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* Tighter top spacing & clean dark canvas */
        .block-container {
            padding-top: 1.25rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1420px;
        }

        /* Hide default Streamlit sidebar toggle chrome when unused */
        section[data-testid="stSidebar"] {
            background-color: #0B1120;
            border-right: 1px solid #1E293B;
        }

        /* Hero Brand Header */
        .vv-hero {
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.92) 0%, rgba(15, 23, 42, 0.78) 100%);
            border: 1px solid #1E293B;
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 18px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
        }
        .vv-hero-brand {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .vv-hero-logo {
            width: 56px;
            height: 56px;
            border-radius: 12px;
            object-fit: cover;
            border: 1px solid rgba(56, 189, 248, 0.35);
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
            flex-shrink: 0;
        }
        .vv-hero-title {
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.15;
        }
        .vv-hero-accent {
            color: #38BDF8;
        }
        .vv-hero-sub {
            font-size: 0.94rem;
            color: #94A3B8;
            margin: 4px 0 0 0;
        }
        .vv-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .vv-layer-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #E2E8F0;
            background: rgba(56, 189, 248, 0.10);
            border: 1px solid rgba(56, 189, 248, 0.28);
        }

        /* Glass-style KPI & Section Cards */
        .vv-card {
            background: rgba(17, 24, 39, 0.75);
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 12px;
        }
        .vv-findings-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 16px;
            align-items: stretch;
            margin-bottom: 14px;
        }
        @media (max-width: 960px) {
            .vv-findings-grid {
                grid-template-columns: 1fr;
            }
        }
        .vv-finding-col-card {
            background: rgba(17, 24, 39, 0.75);
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 16px 18px;
            display: flex;
            flex-direction: column;
            box-sizing: border-box;
        }
        .vv-kpi-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 12px;
        }
        .vv-kpi-card {
            background: rgba(17, 24, 39, 0.82);
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 14px 16px;
        }
        .vv-kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            margin-bottom: 6px;
        }
        .vv-kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
        }
        .vv-kpi-sub {
            font-size: 0.80rem;
            color: #94A3B8;
            margin-top: 4px;
        }

        /* Color-coded Status Pills */
        .vv-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 2px 9px;
            border-radius: 999px;
            vertical-align: middle;
        }
        .vv-badge-pass {
            background: rgba(16, 185, 129, 0.14);
            color: #10B981;
            border: 1px solid rgba(16, 185, 129, 0.40);
        }
        .vv-badge-warn {
            background: rgba(245, 158, 11, 0.14);
            color: #F59E0B;
            border: 1px solid rgba(245, 158, 11, 0.40);
        }
        .vv-badge-crit {
            background: rgba(239, 68, 68, 0.14);
            color: #EF4444;
            border: 1px solid rgba(239, 68, 68, 0.40);
        }

        /* Provenance Overlay Sentence Items */
        .vv-prov-item {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 12px 15px;
            margin-bottom: 10px;
        }
        .vv-prov-text {
            color: #F1F5F9;
            font-size: 0.94rem;
            line-height: 1.5;
            margin-left: 8px;
        }
        .vv-prov-reason {
            color: #94A3B8;
            font-size: 0.82rem;
            margin-top: 6px;
            line-height: 1.4;
        }

        /* Layer Finding Cards */
        .vv-layer-col-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 10px;
            margin-bottom: 10px;
            border-bottom: 1px solid #1E293B;
            font-size: 0.95rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .vv-finding-item {
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 11px 13px;
            margin-bottom: 9px;
        }
        .vv-finding-title {
            font-size: 0.88rem;
            font-weight: 600;
            color: #F1F5F9;
            margin-top: 6px;
        }
        .vv-finding-rule {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.72rem;
            color: #64748B;
            margin-left: 6px;
        }
        .vv-finding-desc {
            font-size: 0.82rem;
            color: #94A3B8;
            margin-top: 4px;
            line-height: 1.45;
        }

        /* Section Titles */
        .vv-section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 14px 0 8px 0;
            letter-spacing: -0.01em;
        }

        /* Sleek Co-Authors Footer */
        .vv-footer {
            border-top: 1px solid #1E293B;
            margin-top: 28px;
            padding: 14px 8px 4px 8px;
            text-align: center;
            font-size: 0.84rem;
            color: #94A3B8;
        }
        .vv-footer strong {
            color: #E2E8F0;
            font-weight: 600;
        }

        /* Refine Streamlit Tabs */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            font-size: 0.92rem !important;
        }
        </style>
        """)


def _load_logo_data_uri() -> str | None:
    """Read assets/logo.png as a base64 data URI for inline HTML rendering."""
    if not LOGO_PATH.is_file():
        return None
    try:
        encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    except Exception:
        return None


def render_hero_header() -> None:
    """Render the executive Hero Brand Header with custom logo and 3-layer badges."""
    logo_uri = _load_logo_data_uri()
    if logo_uri:
        logo_html = f'<img src="{logo_uri}" class="vv-hero-logo" alt="VeriVis Lite Logo" />'
        title_html = 'VeriVis <span class="vv-hero-accent">Lite</span>'
    else:
        logo_html = ""
        title_html = '🛡️ VeriVis <span class="vv-hero-accent">Lite</span>'

    hero_html = (
        '<div class="vv-hero">'
        f'<div class="vv-hero-brand">{logo_html}'
        f'<div><h1 class="vv-hero-title">{title_html}</h1>'
        '<p class="vv-hero-sub">Provenance-Grounded Auditing for BI &amp; AI-Generated Analytics</p>'
        '</div></div>'
        '<div class="vv-pill-row">'
        '<span class="vv-layer-pill">Layer 1: Data/SQL</span>'
        '<span class="vv-layer-pill">Layer 2: Visual Spec</span>'
        '<span class="vv-layer-pill">Layer 3: Narrative</span>'
        '</div></div>'
    )
    _render_html(hero_html)


# ---------------------------------------------------------------------------
# Plotly Compatibility & Dark-Theme Helpers
# ---------------------------------------------------------------------------


def _render_plotly(fig: go.Figure, key: str | None = None) -> None:
    """Render a Plotly figure cleanly across Streamlit versions without deprecation warnings."""
    params = inspect.signature(st.plotly_chart).parameters
    kwargs: dict[str, Any] = {}
    if key is not None:
        kwargs["key"] = key
    if "width" in params:
        st.plotly_chart(fig, width="stretch", **kwargs)
    else:
        st.plotly_chart(fig, use_container_width=True, **kwargs)


def _render_dataframe(df: pd.DataFrame, hide_index: bool = True) -> None:
    """Render a DataFrame cleanly across Streamlit versions without deprecation warnings."""
    params = inspect.signature(st.dataframe).parameters
    if "width" in params:
        st.dataframe(df, width="stretch", hide_index=hide_index)
    else:
        st.dataframe(df, use_container_width=True, hide_index=hide_index)


def _render_image(image_path: Path, caption: str | None = None) -> None:
    """Render an image cleanly across Streamlit versions without deprecation warnings."""
    params = inspect.signature(st.image).parameters
    if "width" in params:
        try:
            st.image(str(image_path), caption=caption, width="stretch")
            return
        except TypeError:
            pass
    if "use_container_width" in params:
        st.image(str(image_path), caption=caption, use_container_width=True)
    else:
        st.image(str(image_path), caption=caption)


def _decode_plotly_bdata(obj: Any) -> Any:
    """Recursively decode Plotly 6.x {'dtype': ..., 'bdata': ...} binary arrays into Python lists."""
    if isinstance(obj, dict):
        if "bdata" in obj and "dtype" in obj and isinstance(obj["bdata"], str):
            raw = base64.b64decode(obj["bdata"])
            arr = np.frombuffer(raw, dtype=np.dtype(obj["dtype"]))
            if "shape" in obj and isinstance(obj["shape"], str):
                shape = tuple(int(s.strip()) for s in obj["shape"].split(",") if s.strip())
                arr = arr.reshape(shape)
            return arr.tolist()
        return {k: _decode_plotly_bdata(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_plotly_bdata(item) for item in obj]
    return obj


def _to_dark_figure(fig_dict: dict[str, Any]) -> go.Figure:
    """Convert a Plotly figure dict into a dark-matched go.Figure that blends into #0B1120."""
    clean_dict = _decode_plotly_bdata(copy.deepcopy(fig_dict))
    fig = go.Figure(clean_dict)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.6)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        title=dict(font=dict(color="#F8FAFC", size=15)),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=45, r=25, t=60, b=45),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.14)", zerolinecolor="rgba(148,163,184,0.28)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)", zerolinecolor="rgba(148,163,184,0.28)")
    return fig


def build_trust_gauge(score: int, label: str) -> go.Figure:
    """Build a compact dynamic-color Plotly Trust Score Indicator Gauge (0-100)."""
    if score >= 80:
        bar_color = "#10B981"  # Emerald
    elif score >= 50:
        bar_color = "#F59E0B"  # Amber
    else:
        bar_color = "#EF4444"  # Coral

    fig = go.Figure(
        go.Indicator(
            mode="gauge",
            value=score,
            title={
                "text": f"<b>Trust Score</b><br><span style='font-size:12px;color:{bar_color}'>{label}</span>",
                "font": {"size": 14, "color": "#94A3B8"},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569", "tickfont": {"color": "#94A3B8", "size": 10}},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "rgba(15, 23, 42, 0.85)",
                "borderwidth": 1,
                "bordercolor": "#1E293B",
                "steps": [
                    {"range": [0, 50], "color": "rgba(239, 68, 68, 0.10)"},
                    {"range": [50, 80], "color": "rgba(245, 158, 11, 0.10)"},
                    {"range": [80, 100], "color": "rgba(16, 185, 129, 0.10)"},
                ],
            },
        )
    )
    fig.add_annotation(
        x=0.5,
        y=0.22,
        xref="paper",
        yref="paper",
        text=f"<b>{score}</b>",
        showarrow=False,
        font=dict(size=42, color="#F8FAFC", family="Inter, sans-serif"),
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17,24,39,0.75)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=240,
        margin=dict(t=55, b=15, l=25, r=25),
    )
    return fig


# ---------------------------------------------------------------------------
# Data Loading, Benchmark Cases & Safe Layer 1 Adapter
# ---------------------------------------------------------------------------


def get_sample_dataframe() -> pd.DataFrame:
    """Return a clean sample business dataset as fallback."""
    return pd.DataFrame(
        {
            "Quarter": ["Q1 2026", "Q2 2026", "Q3 2026", "Q4 2026"],
            "Revenue_M": [92.0, 95.5, 97.0, 101.5],
            "Ad_Spend_M": [12.0, 13.5, 14.0, 15.2],
        }
    )


def get_builtin_demo_cases() -> list[dict[str, Any]]:
    """Built-in 1-click fallback cases used if benchmark/cases.json is not present yet."""
    clean_df = pd.DataFrame(
        {
            "Quarter": ["Q1 2026", "Q2 2026", "Q3 2026", "Q4 2026"],
            "Revenue_M": [100.0, 110.0, 115.0, 125.0],
        }
    )
    data_flaw_df = pd.DataFrame(
        {
            "Quarter": ["Q1 2026", "Q2 2026", "Q3 2026", "Q4 2026", "Q1 2027"],
            "Revenue_M": [100.0, None, 105.0, 108.0, 950.0],
        }
    )

    return [
        {
            "id": "demo_clean",
            "name": "Clean Case (All Layers Pass)",
            "category": "clean",
            "df": clean_df,
            "x_col": "Quarter",
            "y_col": "Revenue_M",
            "date_col": None,
            "fig_dict": {
                "data": [{"type": "bar", "x": clean_df["Quarter"].tolist(), "y": clean_df["Revenue_M"].tolist(), "name": "Revenue ($M)"}],
                "layout": {"title": "Quarterly Revenue ($M)", "yaxis": {"title": "Revenue ($M)", "range": [0, 140]}},
            },
            "caption": "Quarterly revenue rose from 100 in Q1 2026 to 125 in Q4 2026. That reflects a 25% increase over the period.",
        },
        {
            "id": "demo_visual_flaw",
            "name": "Visual Flaw (Truncated + Inverted Axis)",
            "category": "visual_flaw",
            "df": clean_df,
            "x_col": "Quarter",
            "y_col": "Revenue_M",
            "date_col": None,
            "fig_dict": {
                "data": [{"type": "bar", "x": clean_df["Quarter"].tolist(), "y": clean_df["Revenue_M"].tolist(), "name": "Revenue ($M)"}],
                "layout": {"title": "Quarterly Revenue (Distorted Axis)", "yaxis": {"title": "Revenue ($M)", "range": [130, 95], "autorange": "reversed"}},
            },
            "caption": "Quarterly revenue ranged between 100 and 125 across 2026.",
        },
        {
            "id": "demo_data_flaw",
            "name": "Data Flaw (Missing Values + Outlier Spike)",
            "category": "data_flaw",
            "df": data_flaw_df,
            "x_col": "Quarter",
            "y_col": "Revenue_M",
            "date_col": None,
            "fig_dict": {
                "data": [{"type": "bar", "x": data_flaw_df["Quarter"].tolist(), "y": [100.0, 0.0, 105.0, 108.0, 950.0], "name": "Revenue ($M)"}],
                "layout": {"title": "Revenue with Unchecked Outlier", "yaxis": {"title": "Revenue ($M)", "range": [0, 1000]}},
            },
            "caption": "Revenue averaged 315.75 across reported quarters with a peak of 950.",
        },
        {
            "id": "demo_narrative_flaw",
            "name": "Narrative Flaw (Causal Claim + Wrong Number)",
            "category": "narrative_flaw",
            "df": clean_df,
            "x_col": "Quarter",
            "y_col": "Revenue_M",
            "date_col": None,
            "fig_dict": {
                "data": [{"type": "bar", "x": clean_df["Quarter"].tolist(), "y": clean_df["Revenue_M"].tolist(), "name": "Revenue ($M)"}],
                "layout": {"title": "Quarterly Revenue ($M)", "yaxis": {"title": "Revenue ($M)", "range": [0, 140]}},
            },
            "caption": "Revenue reached 125 in Q4 2026. Increased ad spend directly drove the Q4 surge. Annual revenue jumped by 300% to hit 999.",
        },
    ]


def _resolve_repo_path(raw_path: str | None) -> Path | None:
    """Resolve a file path from benchmark/cases.json relative to repo root or data/samples."""
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    for base in (REPO_ROOT, REPO_ROOT / "data" / "samples", REPO_ROOT / "benchmark"):
        joined = base / raw_path
        if joined.is_file():
            return joined
    return None


@st.cache_data(show_spinner=False)
def _read_csv_cached(path_str: str) -> pd.DataFrame:
    """Cache CSV reads for instant switching on 15k-row datasets."""
    return pd.read_csv(path_str)


def _normalize_filter_bucket(case: dict[str, Any]) -> str:
    """Map any benchmark case category string into Clean / Visual Flaw / Data Flaw / Narrative Flaw."""
    raw = case.get("raw", {})
    blob = " ".join(
        str(x)
        for x in (
            case.get("category", ""),
            case.get("name", ""),
            raw.get("layer", ""),
            raw.get("expected_layer", ""),
            raw.get("expected_rules", ""),
            raw.get("flaw_type", ""),
        )
    ).lower()
    if "clean" in blob or "pass" in blob:
        return "Clean"
    if any(k in blob for k in ("vis_", "visual", "truncat", "invert", "dual", "bin")):
        return "Visual Flaw"
    if any(k in blob for k in ("nar_", "narrative", "causal", "caption", "mismatch", "numeric")):
        return "Narrative Flaw"
    if any(k in blob for k in ("data", "outlier", "missing", "null", "skew", "sql", "sample", "duplicate")):
        return "Data Flaw"
    return "Other"


def load_benchmark_cases() -> tuple[list[dict[str, Any]], bool]:
    """Load preset demo cases from benchmark/cases.json, with built-in fallback."""
    if not BENCHMARK_CASES_PATH.is_file():
        cases = get_builtin_demo_cases()
        for c in cases:
            c["bucket"] = _normalize_filter_bucket(c)
        return cases, False

    try:
        raw_payload = json.loads(BENCHMARK_CASES_PATH.read_text(encoding="utf-8"))
    except Exception:
        cases = get_builtin_demo_cases()
        for c in cases:
            c["bucket"] = _normalize_filter_bucket(c)
        return cases, False

    if isinstance(raw_payload, dict):
        raw_cases = raw_payload.get("cases") or raw_payload.get("benchmark_cases") or []
    elif isinstance(raw_payload, list):
        raw_cases = raw_payload
    else:
        raw_cases = []

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_cases):
        if not isinstance(item, dict):
            continue
        case_id = str(item.get("id") or item.get("case_id") or f"case_{idx + 1}")
        category = str(item.get("category") or item.get("flaw_type") or item.get("type") or "").strip()
        title = str(item.get("name") or item.get("title") or case_id)
        display_name = f"{title} [{category}]" if category and category.lower() not in title.lower() else title
        entry = {
            "id": case_id,
            "name": display_name,
            "category": category,
            "raw": item,
        }
        entry["bucket"] = _normalize_filter_bucket(entry)
        normalized.append(entry)

    if not normalized:
        cases = get_builtin_demo_cases()
        for c in cases:
            c["bucket"] = _normalize_filter_bucket(c)
        return cases, False
    return normalized, True


def hydrate_preset_case(case: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any], str, str | None, str | None]:
    """Load DataFrame, Plotly figure dict, caption, y_col, and date_col for a benchmark case."""
    if "df" in case and "fig_dict" in case:
        return (
            case["df"],
            case["fig_dict"],
            str(case.get("caption", "")),
            case.get("y_col"),
            case.get("date_col"),
        )

    raw = case.get("raw", {})
    csv_ref = raw.get("csv_path") or raw.get("data_path") or raw.get("dataset") or raw.get("csv_file")
    csv_path = _resolve_repo_path(str(csv_ref)) if csv_ref else None
    df = _read_csv_cached(str(csv_path)) if csv_path is not None else get_sample_dataframe()

    numeric_cols = list(df.select_dtypes(include="number").columns)
    x_col = raw.get("x_col") or raw.get("x_column") or (df.columns[0] if len(df.columns) > 0 else None)
    y_col = raw.get("y_col") or raw.get("y_column") or raw.get("value_col") or (numeric_cols[0] if numeric_cols else None)
    if y_col not in df.columns:
        y_col = numeric_cols[0] if numeric_cols else (df.columns[-1] if len(df.columns) > 0 else None)
    date_col = raw.get("date_col") or raw.get("date_column") or raw.get("time_col")
    if date_col not in df.columns:
        date_col = None

    fig_dict: dict[str, Any] | None = None
    inline_fig = raw.get("fig_dict") or raw.get("plotly_json") or raw.get("chart") or raw.get("figure")
    if isinstance(inline_fig, dict) and "data" in inline_fig:
        fig_dict = _decode_plotly_bdata(inline_fig)
    else:
        chart_ref = raw.get("chart_path") or raw.get("plotly_path") or raw.get("fig_path")
        chart_path = _resolve_repo_path(str(chart_ref)) if chart_ref else None
        if chart_path is not None:
            try:
                fig_dict = _decode_plotly_bdata(json.loads(chart_path.read_text(encoding="utf-8")))
            except Exception:
                fig_dict = None

    if fig_dict is None:
        chart_type = str(raw.get("chart_type", "Bar")).capitalize()
        if chart_type not in ("Bar", "Line", "Scatter"):
            chart_type = "Bar"
        plot_df = df
        if x_col and y_col and len(df) > 50 and pd.api.types.is_numeric_dtype(df[y_col]):
            plot_df = df.groupby(x_col, dropna=False)[y_col].sum().reset_index().head(15)
        simulate_trunc = "trunc" in str(raw).lower() or "visual" in str(case.get("category", "")).lower()
        fig_dict = build_quick_chart(
            plot_df,
            x_col or df.columns[0],
            y_col or df.columns[0],
            chart_type,
            simulate_truncated_axis=simulate_trunc,
        )

    caption = str(raw.get("caption") or raw.get("summary") or raw.get("narrative") or raw.get("text") or "")
    return df, fig_dict, caption, y_col, date_col


def build_quick_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    chart_type: str,
    simulate_truncated_axis: bool = True,
    simulate_inverted_axis: bool = False,
) -> dict[str, Any]:
    """Build a Plotly figure dictionary directly from a DataFrame."""
    plot_df = df
    if len(df) > 100 and pd.api.types.is_numeric_dtype(df[y_col]) and x_col != y_col:
        plot_df = df.groupby(x_col, dropna=False)[y_col].sum().reset_index().head(20)

    if chart_type == "Bar":
        fig = px.bar(plot_df, x=x_col, y=y_col, title=f"{y_col} by {x_col}", color_discrete_sequence=["#38BDF8"])
        if simulate_truncated_axis and pd.api.types.is_numeric_dtype(plot_df[y_col]):
            clean_y = pd.to_numeric(plot_df[y_col], errors="coerce").dropna()
            if not clean_y.empty and float(clean_y.min()) > 0:
                y_min, y_max = float(clean_y.min()), float(clean_y.max())
                fig.update_yaxes(range=[max(0.0, y_min * 0.9), y_max * 1.05])
    elif chart_type == "Line":
        fig = px.line(plot_df, x=x_col, y=y_col, markers=True, title=f"{y_col} over {x_col}", color_discrete_sequence=["#38BDF8"])
    else:
        fig = px.scatter(plot_df, x=x_col, y=y_col, title=f"{y_col} vs {x_col}", color_discrete_sequence=["#38BDF8"])

    if simulate_inverted_axis:
        fig.update_yaxes(autorange="reversed")

    fig.update_layout(margin=dict(l=40, r=20, t=55, b=40))
    return _decode_plotly_bdata(fig.to_dict())


def _detect_date_column(df: pd.DataFrame) -> str | None:
    """Best-effort detection of an optional date/time column."""
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return str(col)
    for col in df.columns:
        lower = str(col).lower()
        if any(tok in lower for tok in ("date", "time", "timestamp", "month", "order_dt")):
            return str(col)
    return None


def _pick_column(df: pd.DataFrame, preferred_substrings: tuple[str, ...], numeric: bool | None = None) -> str | None:
    """Find the best matching column name from candidate substrings."""
    cols = list(df.columns)
    if numeric is True:
        cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    elif numeric is False:
        cols = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]

    for sub in preferred_substrings:
        for col in cols:
            if sub in str(col).lower():
                return str(col)
    return str(cols[0]) if cols else None


def apply_filter_spec_safe(raw_df: pd.DataFrame, filter_spec: Any) -> pd.DataFrame:
    """Apply Person A's benchmark filter_spec using benchmark.run_eval.apply_filter_spec with safe fallback."""
    if not filter_spec:
        return raw_df
    try:
        from benchmark.run_eval import apply_filter_spec  # Owned by Person A

        filtered = apply_filter_spec(raw_df, filter_spec)
        if isinstance(filtered, pd.DataFrame):
            return filtered
    except Exception:
        pass

    df_out = raw_df.copy()
    if not isinstance(filter_spec, dict):
        return df_out
    try:
        if "query" in filter_spec and isinstance(filter_spec["query"], str):
            df_out = df_out.query(filter_spec["query"])
        if "drop_col" in filter_spec and filter_spec["drop_col"] in df_out.columns:
            val = filter_spec.get("drop_val")
            if val is not None:
                df_out = df_out[df_out[filter_spec["drop_col"]] != val]
        if "date_col" in filter_spec and filter_spec["date_col"] in df_out.columns:
            dt = pd.to_datetime(df_out[filter_spec["date_col"]], errors="coerce")
            if filter_spec.get("start_date"):
                df_out = df_out[dt >= pd.to_datetime(filter_spec["start_date"])]
                dt = pd.to_datetime(df_out[filter_spec["date_col"]], errors="coerce")
            if filter_spec.get("end_date"):
                df_out = df_out[dt <= pd.to_datetime(filter_spec["end_date"])]
        if "head" in filter_spec and isinstance(filter_spec["head"], int):
            df_out = df_out.head(filter_spec["head"])
        if "sample_frac" in filter_spec:
            df_out = df_out.sample(frac=float(filter_spec["sample_frac"]), random_state=42)
    except Exception:
        return raw_df
    return df_out if not df_out.empty else raw_df


def run_data_audit_safe(
    raw_df: pd.DataFrame,
    plotted_df: pd.DataFrame | None = None,
    y_col: str | None = None,
    x_col: str | None = None,
    date_col: str | None = None,
    agg_used: str = "sum",
) -> tuple[list[dict[str, Any]], bool]:
    """Safely invoke Person A's src.data_audit.run_data_audit with raw_df + plotted_df."""
    effective_plotted = plotted_df if plotted_df is not None else raw_df
    try:
        from src import data_audit  # Owned by Person A

        if hasattr(data_audit, "run_data_audit"):
            fn = data_audit.run_data_audit
            sig = inspect.signature(fn)
            params = sig.parameters
            candidate_args = {
                "raw_df": raw_df,
                "plotted_df": effective_plotted,
                "df": raw_df,
                "x_col": x_col,
                "group_col": x_col,
                "category_col": x_col,
                "y_col": y_col,
                "value_col": y_col,
                "metric_col": y_col,
                "target_col": y_col,
                "date_col": date_col,
                "time_col": date_col,
                "agg_used": agg_used,
                "agg": agg_used,
            }
            kwargs = {name: candidate_args[name] for name in params if name in candidate_args}
            if "raw_df" in params:
                raw_findings = fn(**kwargs)
            else:
                kwargs.pop("df", None)
                raw_findings = fn(raw_df, **kwargs)
            return serialize_findings(raw_findings), True
    except ImportError:
        pass
    except Exception as exc:
        fallback = [
            Finding(
                layer="data",
                rule_id="DATA_AUDIT_RUNTIME_ERROR",
                severity="warning",
                title="Data audit module raised an error",
                explanation=f"src.data_audit.run_data_audit could not complete: {exc}",
                evidence={"error": str(exc), "date_col": date_col, "y_col": y_col},
            )
        ]
        return serialize_findings(fallback), False

    placeholder = [
        Finding(
            layer="data",
            rule_id="DATA_STUB_PENDING",
            severity="pass",
            title="Data audit awaiting Person A's module",
            explanation="Merge src/data_audit.py to enable Layer 1 statistical & SQL integrity checks.",
            evidence={"stub": True, "rows": int(len(raw_df)), "columns": list(raw_df.columns)},
        )
    ]
    return serialize_findings(placeholder), False


# ---------------------------------------------------------------------------
# Command Center Visual Components
# ---------------------------------------------------------------------------


def render_trust_overview(
    trust_before: Any,
    trust_after: Any,
    gauge_key: str,
    subtitle_note: str | None = None,
    pdf_bytes: bytes | None = None,
    pdf_filename: str = "verivis_audit_certificate.pdf",
    download_key: str | None = None,
) -> None:
    """Render the Plotly Trust Score Gauge next to glass-style Before -> After KPI cards."""
    delta = trust_after.score - trust_before.score
    delta_color = "#10B981" if delta > 0 else "#94A3B8"
    delta_text = f"+{delta} pts recovered via auto-repair" if delta > 0 else "No visual penalty detected"

    g_col, kpi_col = st.columns([1.15, 2.2])
    with g_col:
        _render_plotly(build_trust_gauge(trust_before.score, trust_before.label), key=gauge_key)

    with kpi_col:
        _render_html(f"""
            <div class="vv-kpi-grid">
                <div class="vv-kpi-card">
                    <div class="vv-kpi-label">Score Recovery (Before → After Repair)</div>
                    <div class="vv-kpi-value">{trust_before.score} → {trust_after.score} <span style="font-size:0.9rem;color:{delta_color};font-weight:700;">({f'+{delta}' if delta > 0 else '0'})</span></div>
                    <div class="vv-kpi-sub">{delta_text}</div>
                </div>
                <div class="vv-kpi-card">
                    <div class="vv-kpi-label">Critical Issues (-20 pts)</div>
                    <div class="vv-kpi-value" style="color:{'#EF4444' if trust_before.critical_count > 0 else '#10B981'};">{trust_before.critical_count}</div>
                    <div class="vv-kpi-sub">High-severity integrity or visual traps</div>
                </div>
                <div class="vv-kpi-card">
                    <div class="vv-kpi-label">Warnings (-8 pts)</div>
                    <div class="vv-kpi-value" style="color:{'#F59E0B' if trust_before.warning_count > 0 else '#10B981'};">{trust_before.warning_count}</div>
                    <div class="vv-kpi-sub">Caveats, causal phrasing, or scale alerts</div>
                </div>
                <div class="vv-kpi-card">
                    <div class="vv-kpi-label">Checks Passed</div>
                    <div class="vv-kpi-value" style="color:#10B981;">{trust_before.pass_count}</div>
                    <div class="vv-kpi-sub">Verified across all active audit layers</div>
                </div>
            </div>
            """)
        _render_html("<div style='height:12px;'></div>")
        foot_l, foot_r = st.columns([1.5, 1.1], vertical_alignment="center")
        with foot_l:
            if subtitle_note:
                st.caption(subtitle_note)
        with foot_r:
            if pdf_bytes is not None:
                st.download_button(
                    label="📄 Download Audit Certificate (PDF)",
                    data=pdf_bytes,
                    file_name=pdf_filename,
                    mime="application/pdf",
                    key=download_key or f"{gauge_key}_pdf_dl",
                    use_container_width=True,
                )
            elif generate_audit_pdf is None:
                st.caption("Install `fpdf2` (`pip install fpdf2`) to enable PDF export.")


def render_provenance_overlay(highlights: list[dict[str, str]], engine_label: str | None = None) -> None:
    """Render sentence-level provenance cards with left-border accent and status pills."""
    style_map = {
        "verified": ("#10B981", "vv-badge-pass", "Verified"),
        "caveat": ("#F59E0B", "vv-badge-warn", "Caveat"),
        "contradicted": ("#EF4444", "vv-badge-crit", "Contradicted"),
    }

    _render_html('<div class="vv-section-title">Caption Provenance Overlay</div>')
    if engine_label:
        st.caption(f"Source: {engine_label}")

    if not highlights:
        _render_html('<div class="vv-card">Enter a chart caption to run sentence-level provenance verification.</div>')
        return

    items_html = []
    for item in highlights:
        status = item.get("status", "caveat")
        accent, badge_cls, badge_label = style_map.get(status, style_map["caveat"])
        sentence_text = html.escape(item.get("sentence") or item.get("text", ""))
        reason_text = html.escape(item.get("reason", ""))
        items_html.append(
            f"""
            <div class="vv-prov-item" style="border-left: 4px solid {accent};">
                <div>
                    <span class="vv-badge {badge_cls}">{badge_label}</span>
                    <span class="vv-prov-text">{sentence_text}</span>
                </div>
                <div class="vv-prov-reason">{reason_text}</div>
            </div>
            """
        )

    _render_html(f'<div class="vv-card">{"".join(items_html)}</div>')


def render_three_column_findings(findings: list[dict[str, Any]]) -> None:
    """Render findings grouped cleanly into 3 cards/columns: Data Integrity | Visual Design | Narrative Claims."""
    _render_html('<div class="vv-section-title">3-Layer Audit Findings</div>')

    severity_meta = {
        "critical": ("vv-badge-crit", "Critical"),
        "warning": ("vv-badge-warn", "Warning"),
        "pass": ("vv-badge-pass", "Pass"),
    }

    layer_defs = [
        ("data", "🗄️ Data Integrity"),
        ("visual", "📐 Visual Design"),
        ("narrative", "📝 Narrative Claims"),
    ]

    grid_columns_html: list[str] = []
    for layer_key, layer_title in layer_defs:
        subset = [f for f in findings if f.get("layer") == layer_key]
        issue_count = sum(1 for f in subset if f.get("severity") in ("critical", "warning"))
        header_badge_cls = "vv-badge-crit" if any(f.get("severity") == "critical" for f in subset) else ("vv-badge-warn" if issue_count > 0 else "vv-badge-pass")
        header_badge_txt = f"{issue_count} flagged" if issue_count > 0 else "All clear"

        cards_html = []
        if not subset:
            cards_html.append('<div class="vv-finding-desc">No findings reported for this layer.</div>')
        else:
            for f in subset:
                b_cls, b_txt = severity_meta.get(f.get("severity", "pass"), ("vv-badge-pass", "Pass"))
                rule_id = html.escape(str(f.get("rule_id", "")))
                title = html.escape(str(f.get("title", "")))
                expl = html.escape(str(f.get("explanation", "")))
                cards_html.append(
                    f"""
                    <div class="vv-finding-item">
                        <div>
                            <span class="vv-badge {b_cls}">{b_txt}</span>
                            <span class="vv-finding-rule">{rule_id}</span>
                        </div>
                        <div class="vv-finding-title">{title}</div>
                        <div class="vv-finding-desc">{expl}</div>
                    </div>
                    """
                )

        grid_columns_html.append(
            f"""
            <div class="vv-finding-col-card">
                <div class="vv-layer-col-header">
                    <span>{layer_title}</span>
                    <span class="vv-badge {header_badge_cls}">{header_badge_txt}</span>
                </div>
                {"".join(cards_html)}
            </div>
            """
        )

    _render_html(f'<div class="vv-findings-grid">{"".join(grid_columns_html)}</div>')

    with st.expander("Inspect Raw Evidence JSON (Technical Details)"):
        st.json(findings)


def render_audit_command_view(
    df: pd.DataFrame,
    fig_dict: dict[str, Any],
    caption: str,
    selected_x_col: str | None,
    selected_y_col: str | None,
    selected_date_col: str | None,
    key_prefix: str,
    left_chart_title: str = "Original Chart",
    right_chart_title: str = "Auto-Repaired Chart",
    engine_label: str | None = None,
    case_title: str = "VeriVis Lite Audit",
    plotted_df: pd.DataFrame | None = None,
    agg_used: str = "sum",
) -> None:
    """Execute all 3 audit layers and render the unified Command Center view."""
    fig_dict = _decode_plotly_bdata(fig_dict)
    effective_plotted_df = plotted_df if plotted_df is not None else df

    data_findings, data_connected = run_data_audit_safe(
        raw_df=df,
        plotted_df=effective_plotted_df,
        y_col=selected_y_col,
        x_col=selected_x_col,
        date_col=selected_date_col,
        agg_used=agg_used,
    )
    vis_findings_before = run_vis_audit(fig_dict)
    repaired_fig_dict = repair_chart(fig_dict)
    vis_findings_after = run_vis_audit(repaired_fig_dict)
    narrative_result = run_narrative_audit(caption, df, y_col=selected_y_col)
    narrative_findings = narrative_result.get("findings", [])

    findings_before = data_findings + vis_findings_before + narrative_findings
    findings_after = data_findings + vis_findings_after + narrative_findings

    trust_before = calculate_trust_score(findings_before)
    trust_after = calculate_trust_score(findings_after)

    layer_note = (
        "✅ All 3 layers active (Data/SQL, Visual Spec, Narrative)."
        if data_connected
        else "ℹ️ Layer 2 & Layer 3 active (`src/data_audit.py` placeholder shown)."
    )
    pdf_bytes: bytes | None = None
    if generate_audit_pdf is not None:
        try:
            pdf_bytes = generate_audit_pdf(
                case_title=case_title,
                trust_summary=trust_before,
                repaired_trust_summary=trust_after,
                caption=caption,
                highlights=narrative_result.get("highlights", []),
                findings=findings_before,
            )
        except Exception:
            pdf_bytes = None

    safe_slug = "".join(ch if ch.isalnum() else "_" for ch in case_title.lower()).strip("_")[:40] or "audit"
    render_trust_overview(
        trust_before,
        trust_after,
        gauge_key=f"{key_prefix}_gauge",
        subtitle_note=layer_note,
        pdf_bytes=pdf_bytes,
        pdf_filename=f"verivis_certificate_{safe_slug}.pdf",
        download_key=f"{key_prefix}_pdf_download",
    )

    _render_html('<div class="vv-section-title">Side-by-Side Chart Verification</div>')
    c_left, c_right = st.columns(2)
    with c_left:
        _render_html(f"**{left_chart_title}**")
        _render_plotly(_to_dark_figure(fig_dict), key=f"{key_prefix}_orig")
    with c_right:
        st.markdown(f"**{right_chart_title}**")
        _render_plotly(_to_dark_figure(repaired_fig_dict), key=f"{key_prefix}_repaired")

    render_provenance_overlay(narrative_result.get("highlights", []), engine_label=engine_label)
    render_three_column_findings(findings_before)

    with st.expander(f"Preview Active Dataset ({len(df):,} rows × {len(df.columns)} cols)"):
        _render_dataframe(df.head(25), hide_index=False)


# ---------------------------------------------------------------------------
# Tab 1: Live AI Copilot Guardrail (Offline Demo + Optional Gemini API)
# ---------------------------------------------------------------------------


def load_copilot_dataset(dataset_choice: str) -> tuple[pd.DataFrame, str, bool]:
    """Load Supply Chain or Online Retail CSV, with realistic synthetic fallback."""
    if "Supply Chain" in dataset_choice:
        if SUPPLY_CHAIN_PATH.is_file():
            return _read_csv_cached(str(SUPPLY_CHAIN_PATH)), "supply_chain_sample.csv", True
        fallback = pd.DataFrame(
            {
                "Customer Segment": ["Consumer", "Corporate", "Home Office", "Enterprise"],
                "Market": ["Europe", "LATAM", "Pacific Asia", "USCA"],
                "Order_Date": ["2026-01-15", "2026-02-15", "2026-03-15", "2026-04-15"],
                "Sales": [540_200.0, 485_600.0, 462_100.0, 449_800.0],
                "Order Item Product Price": [185.0, 192.0, 210.0, 995.0],
            }
        )
        return fallback, "supply_chain_sample.csv (fallback)", False

    if ONLINE_RETAIL_PATH.is_file():
        return _read_csv_cached(str(ONLINE_RETAIL_PATH)), "online_retail_sample.csv", True
    fallback = pd.DataFrame(
        {
            "Country": ["United Kingdom", "Germany", "France", "EIRE", "Netherlands"],
            "InvoiceDate": ["2026-01-10", "2026-02-10", "2026-03-10", "2026-04-10", "2026-05-10"],
            "UnitPrice": [4.25, 5.10, 4.90, 6.30, 82.50],
            "Quantity": [1200, 980, 910, 870, 840],
            "Revenue": [5100.0, 4998.0, 4459.0, 5481.0, 69300.0],
        }
    )
    return fallback, "online_retail_sample.csv (fallback)", False


def generate_demo_copilot_output(df: pd.DataFrame, prompt: str) -> dict[str, Any]:
    """Offline-safe AI Copilot simulator generating real-data charts with subtle traps."""
    lower = prompt.lower()
    date_col = _detect_date_column(df)

    if any(k in lower for k in ("price", "countr", "average", "unit")):
        cat_col = _pick_column(df, ("country", "market", "region", "segment", "category"), numeric=False) or df.columns[0]
        val_col = _pick_column(df, ("unitprice", "price", "sales", "amount", "revenue", "total"), numeric=True) or df.columns[-1]

        grouped = df.groupby(cat_col, dropna=False)[val_col].mean().dropna().sort_values(ascending=False).head(8).reset_index()
        top_cat = str(grouped.iloc[0][cat_col])
        top_val = float(grouped.iloc[0][val_col])
        min_val = float(grouped[val_col].min())
        overall_mean = float(pd.to_numeric(df[val_col], errors="coerce").dropna().mean())

        fig = px.bar(grouped, x=cat_col, y=val_col, title=f"AI Copilot: Average {val_col} by {cat_col}", color_discrete_sequence=["#38BDF8"])
        if min_val > 0 and top_val > min_val:
            fig.update_yaxes(range=[round(min_val * 0.8, 2), round(top_val * 1.05, 2)])

        summary = (
            f"Average {val_col} across the dataset is {overall_mean:.2f}, with {top_cat} leading the comparison. "
            f"Premium regional positioning directly caused higher pricing power in {top_cat}. "
            f"Average item prices surged by 420% across all markets."
        )
        return {
            "fig_dict": _decode_plotly_bdata(fig.to_dict()),
            "summary": summary,
            "x_col": cat_col,
            "y_col": val_col,
            "date_col": date_col,
            "engine": "Built-in Offline Demo Copilot",
            "agg_used": "mean",
        }

    if any(k in lower for k in ("growth", "window", "trend", "month", "quarter", "time")):
        val_col = _pick_column(df, ("sales", "revenue", "total", "benefit", "profit", "price", "quantity"), numeric=True) or df.columns[-1]
        cat_col = _pick_column(df, ("market", "segment", "country", "category"), numeric=False) or df.columns[0]

        grouped: pd.DataFrame | None = None
        x_label = cat_col
        if date_col and date_col in df.columns:
            parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
            if parsed_dates.notna().sum() >= 3:
                tmp = df.loc[parsed_dates.notna(), [val_col]].copy()
                tmp["Period"] = parsed_dates[parsed_dates.notna()].dt.to_period("M").astype(str)
                grouped = tmp.groupby("Period")[val_col].sum().reset_index().sort_values("Period").tail(10)
                x_label = "Period"

        if grouped is None or len(grouped) < 2:
            grouped = df.groupby(cat_col, dropna=False)[val_col].sum().dropna().sort_values(ascending=False).head(8).reset_index()
            x_label = cat_col

        min_val = float(grouped[val_col].min())
        max_val = float(grouped[val_col].max())
        overall_sum = float(pd.to_numeric(df[val_col], errors="coerce").dropna().sum())

        fig = px.bar(grouped, x=x_label, y=val_col, title=f"AI Copilot: {val_col} Growth Window ({x_label})", color_discrete_sequence=["#38BDF8"])
        if min_val > 0 and max_val > min_val:
            fig.update_yaxes(range=[round(max_val * 1.05, 2), round(min_val * 0.85, 2)], autorange="reversed")

        summary = (
            f"Total {val_col} reached {overall_sum:,.2f} across the observed dataset. "
            f"Seasonal promotions directly drove our strongest expansion window. "
            f"Revenue jumped 350% in the final period alone."
        )
        return {
            "fig_dict": _decode_plotly_bdata(fig.to_dict()),
            "summary": summary,
            "x_col": x_label,
            "y_col": val_col,
            "date_col": date_col,
            "engine": "Built-in Offline Demo Copilot",
        }

    cat_col = _pick_column(df, ("segment", "market", "category", "country", "department"), numeric=False) or df.columns[0]
    val_col = _pick_column(df, ("sales", "revenue", "total", "amount", "unitprice", "quantity"), numeric=True) or df.columns[-1]

    grouped = df.groupby(cat_col, dropna=False)[val_col].sum().dropna().sort_values(ascending=False).head(6).reset_index()
    top_seg = str(grouped.iloc[0][cat_col])
    min_val = float(grouped[val_col].min())
    max_val = float(grouped[val_col].max())
    overall_mean = float(pd.to_numeric(df[val_col], errors="coerce").dropna().mean())

    fig = px.bar(grouped, x=cat_col, y=val_col, title=f"AI Copilot: Top {cat_col} Performance ({val_col})", color_discrete_sequence=["#38BDF8"])
    if min_val > 0 and max_val > min_val:
        fig.update_yaxes(range=[round(min_val * 0.75, 2), round(max_val * 1.06, 2)])

    summary = (
        f"Mean {val_col} per record is {overall_mean:.2f}, with {top_seg} dominating total volume. "
        f"Targeted enterprise outreach led to {top_seg} outperforming every other segment. "
        f"Segment revenue grew by 280% compared to the baseline."
    )
    return {
        "fig_dict": _decode_plotly_bdata(fig.to_dict()),
        "summary": summary,
        "x_col": cat_col,
        "y_col": val_col,
        "date_col": date_col,
        "engine": "Built-in Offline Demo Copilot",
    }


def generate_live_gemini_copilot_output(
    df: pd.DataFrame,
    prompt: str,
    api_key: str,
) -> tuple[dict[str, Any], str | None]:
    """Use google-genai to produce a chart spec + summary, with automatic offline fallback."""
    try:
        from google import genai
    except ImportError:
        return generate_demo_copilot_output(df, prompt), "`google-genai` not installed (`pip install google-genai`). Using Built-in Offline Demo Copilot."

    try:
        client = genai.Client(api_key=api_key)
        numeric_cols = list(df.select_dtypes(include="number").columns)
        cat_cols = [c for c in df.columns if c not in numeric_cols]
        stats_preview = {
            col: {
                "mean": round(float(df[col].mean()), 2),
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2),
                "sum": round(float(df[col].sum()), 2),
            }
            for col in numeric_cols[:6]
        }

        sys_prompt = (
            "You are a fast business BI copilot. Given dataset columns and a business question, "
            "return ONLY valid JSON with keys: "
            '{"x_col": str, "y_col": str, "agg": "sum"|"mean", "chart_type": "Bar"|"Line", '
            '"truncate_axis": bool, "title": str, "summary": str}. '
            "Keep summary to 2-3 crisp executive sentences.\n"
            f"Categorical columns: {cat_cols[:12]}\n"
            f"Numeric columns: {numeric_cols[:12]}\n"
            f"Numeric stats: {json.dumps(stats_preview)}\n"
            f"User question: {prompt}"
        )

        resp = client.models.generate_content(model="gemini-2.5-flash", contents=sys_prompt)
        raw_text = (resp.text or "").strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`").replace("json\n", "", 1).strip()
        spec = json.loads(raw_text)

        x_col = spec.get("x_col") if spec.get("x_col") in df.columns else (cat_cols[0] if cat_cols else df.columns[0])
        y_col = spec.get("y_col") if spec.get("y_col") in numeric_cols else (numeric_cols[0] if numeric_cols else df.columns[-1])
        agg = spec.get("agg", "sum")
        grouped = (
            df.groupby(x_col, dropna=False)[y_col]
            .agg("mean" if agg == "mean" else "sum")
            .dropna()
            .sort_values(ascending=False)
            .head(8)
            .reset_index()
        )
        chart_type = "Line" if str(spec.get("chart_type", "")).lower() == "line" else "Bar"
        fig_dict = build_quick_chart(grouped, x_col, y_col, chart_type, simulate_truncated_axis=bool(spec.get("truncate_axis", True)))
        if spec.get("title"):
            fig_dict.setdefault("layout", {})["title"] = str(spec["title"])

        return (
            {
                "fig_dict": fig_dict,
                "summary": str(spec.get("summary", "")),
                "x_col": x_col,
                "y_col": y_col,
                "date_col": _detect_date_column(df),
                "engine": "Live Gemini API (gemini-2.5-flash)",
                "agg_used": agg,
            },
            None,
        )
    except Exception as exc:
        return generate_demo_copilot_output(df, prompt), f"Gemini API unavailable ({exc}). Automatically switched to Built-in Offline Demo Copilot."


def render_tab_live_copilot() -> None:
    """Render Tab 1: Live AI Copilot Guardrail."""
    top_left, top_right = st.columns([2.2, 1], vertical_alignment="bottom")
    with top_left:
        dataset_choice = st.selectbox(
            "Business Dataset",
            [
                "Supply Chain Sample (supply_chain_sample.csv)",
                "Online Retail Sample (online_retail_sample.csv)",
            ],
            key="copilot_dataset_choice",
        )
    df, ds_label, is_real_file = load_copilot_dataset(dataset_choice)

    with top_right:
        with st.expander("⚙️ Copilot Engine (Optional API Key)", expanded=False):
            env_key = os.getenv("GEMINI_API_KEY", "")
            api_key = st.text_input("GEMINI_API_KEY", value=env_key, type="password", key="copilot_api_key")
            use_live_api = st.toggle("Use Live Gemini API", value=bool(env_key), key="copilot_live_toggle")

    is_live_mode = bool(use_live_api and api_key.strip())
    mode_tag = "Live Gemini API" if is_live_mode else "Built-in Offline Demo Copilot"
    st.caption(
        f"Dataset: `{ds_label}` ({len(df):,} rows × {len(df.columns)} cols)  •  Active Engine: **{mode_tag}**"
        + ("" if is_real_file else "  •  (using synthetic fallback)")
    )

    if "copilot_prompt" not in st.session_state:
        st.session_state["copilot_prompt"] = EXECUTIVE_PROMPTS[0]

    preset_clicked = False
    p_cols = st.columns(3)
    for idx, preset_text in enumerate(EXECUTIVE_PROMPTS):
        if p_cols[idx].button(preset_text, key=f"exec_preset_{idx}", use_container_width=True):
            st.session_state["copilot_prompt"] = preset_text
            preset_clicked = True

    q_col, btn_col = st.columns([4.5, 1], vertical_alignment="bottom")
    with q_col:
        user_prompt = st.text_input(
            "Ask the AI Copilot a business question",
            key="copilot_prompt",
            label_visibility="collapsed",
            placeholder="Ask a business question (e.g., Show top segment sales with a punchy chart)...",
        )
    with btn_col:
        run_clicked = st.button("🚀 Run Guardrail", type="primary", key="run_copilot_btn", use_container_width=True)

    current_key = (dataset_choice, user_prompt, is_live_mode)
    should_generate = (
        run_clicked
        or preset_clicked
        or "copilot_last_result" not in st.session_state
        or (not is_live_mode and st.session_state.get("copilot_last_key") != current_key)
    )
    if should_generate:
        warning_msg: str | None = None
        if is_live_mode:
            result, warning_msg = generate_live_gemini_copilot_output(df, user_prompt, api_key.strip())
        else:
            result = generate_demo_copilot_output(df, user_prompt)
        st.session_state["copilot_last_result"] = result
        st.session_state["copilot_last_warning"] = warning_msg
        st.session_state["copilot_last_key"] = current_key

    result = st.session_state["copilot_last_result"]
    if st.session_state.get("copilot_last_warning"):
        st.warning(st.session_state["copilot_last_warning"])

    render_audit_command_view(
        df=df,
        fig_dict=result["fig_dict"],
        caption=result["summary"],
        selected_x_col=result["x_col"],
        selected_y_col=result["y_col"],
        selected_date_col=result["date_col"],
        key_prefix="copilot",
        left_chart_title="⚠️ AI Copilot Raw Output",
        right_chart_title="✅ VeriVis Lite Auto-Repaired Chart",
        engine_label=result["engine"],
        case_title=f"AI Copilot: {user_prompt[:60]}",
        plotted_df=df,
        agg_used=str(result.get("agg_used", "sum")),
    )


# ---------------------------------------------------------------------------
# Tab 2: Benchmark Explorer (60 Real Cases)
# ---------------------------------------------------------------------------


def render_tab_benchmark_explorer() -> None:
    """Render Tab 2: Benchmark Explorer with category filters for benchmark/cases.json."""
    cases, loaded_from_file = load_benchmark_cases()

    f_col, s_col = st.columns([1.4, 2.2])
    with f_col:
        filter_choice = st.radio(
            "Filter Benchmark Cases",
            ["All", "Clean", "Visual Flaw", "Data Flaw", "Narrative Flaw"],
            horizontal=True,
            key="bench_filter",
        )

    filtered = cases if filter_choice == "All" else [c for c in cases if c.get("bucket") == filter_choice]
    if not filtered:
        st.info(f"No cases matched '{filter_choice}'. Showing all {len(cases)} cases.")
        filtered = cases

    with s_col:
        case_names = [c["name"] for c in filtered]
        chosen_idx = st.selectbox(
            f"Inspect Case ({len(filtered)} matching{' from benchmark/cases.json' if loaded_from_file else ' built-in'})",
            range(len(case_names)),
            format_func=lambda i: case_names[i],
            key=f"bench_case_select_{filter_choice}",
        )

    selected_case = filtered[chosen_idx]
    df_b, fig_b, default_cap_b, y_col_b, date_col_b = hydrate_preset_case(selected_case)
    raw_case = selected_case.get("raw", {}) if isinstance(selected_case.get("raw"), dict) else {}
    x_col_b = (
        raw_case.get("x_col")
        or raw_case.get("x_column")
        or selected_case.get("x_col")
        or (df_b.columns[0] if len(df_b.columns) > 0 else None)
    )
    plotted_df_b = apply_filter_spec_safe(df_b, raw_case.get("filter_spec"))
    agg_used_b = str(raw_case.get("agg_used") or raw_case.get("agg") or "sum")

    caption_b = st.text_area(
        "Case Caption (editable for live what-if testing)",
        value=default_cap_b,
        height=78,
        key=f"bench_caption_{selected_case['id']}",
    )

    render_audit_command_view(
        df=df_b,
        fig_dict=fig_b,
        caption=caption_b,
        selected_x_col=x_col_b,
        selected_y_col=y_col_b,
        selected_date_col=date_col_b,
        key_prefix="bench",
        left_chart_title="Original Benchmark Chart",
        right_chart_title="Auto-Repaired Chart",
        case_title=f"Benchmark: {selected_case['name']}",
        plotted_df=plotted_df_b,
        agg_used=agg_used_b,
    )


# ---------------------------------------------------------------------------
# Tab 3: Upload Your Own Chart
# ---------------------------------------------------------------------------


def render_tab_custom_upload() -> None:
    """Render Tab 3: Clean 3-step CSV + Plotly JSON + Caption uploader in matching bordered cards."""
    c1, c2, c3 = st.columns(3)

    with c1:
        with st.container(border=True, height=440):
            st.markdown("**Step 1 · Upload CSV Dataset**")
            csv_file = st.file_uploader("Upload CSV", type=["csv"], key="up_csv", label_visibility="collapsed")
            if csv_file is not None:
                df_u = pd.read_csv(csv_file)
                st.caption(f"✅ Loaded `{csv_file.name}` ({len(df_u):,} rows)")
            else:
                df_u = get_sample_dataframe()
                st.caption("Using built-in sample dataset (Quarterly Revenue).")

            columns_u = list(df_u.columns)
            numeric_cols_u = list(df_u.select_dtypes(include="number").columns) or columns_u
            detected_date = _detect_date_column(df_u)
            date_options = ["None"] + columns_u
            date_idx = date_options.index(detected_date) if detected_date in date_options else 0
            picked_date = st.selectbox("Optional Date Column", date_options, index=date_idx, key="up_date_col")
            date_col_u = None if picked_date == "None" else picked_date

    with c2:
        with st.container(border=True, height=440):
            st.markdown("**Step 2 · Plotly JSON or Quick Chart**")
            chart_src = st.radio(
                "Chart input",
                ["Upload Plotly JSON", "Quick Chart Builder"],
                index=1,
                horizontal=True,
                key="up_chart_src",
                label_visibility="collapsed",
            )
            fig_u: dict[str, Any] | None = None
            if chart_src == "Upload Plotly JSON":
                json_file = st.file_uploader("Upload Plotly JSON", type=["json"], key="up_json", label_visibility="collapsed")
                if json_file is not None:
                    try:
                        fig_u = _decode_plotly_bdata(json.load(json_file))
                        st.caption(f"✅ Loaded `{json_file.name}`")
                    except json.JSONDecodeError as exc:
                        st.error(f"Invalid JSON: {exc}")
                y_col_u = st.selectbox("Numeric Metric Column", numeric_cols_u, index=0, key="up_y_json")
                x_col_u = columns_u[0] if columns_u else None
            else:
                x_col_u = st.selectbox("X-Axis", columns_u, index=0, key="up_x")
                y_def = columns_u.index(numeric_cols_u[0]) if numeric_cols_u[0] in columns_u else 0
                y_col_u = st.selectbox("Y-Axis", columns_u, index=y_def, key="up_y")
                ch_type = st.selectbox("Chart Type", ["Bar", "Line", "Scatter"], index=0, key="up_type")
                t1, t2 = st.columns(2)
                trunc_u = t1.checkbox("Truncate Y-Axis", value=True, key="up_trunc")
                inv_u = t2.checkbox("Invert Y-Axis", value=False, key="up_inv")
                fig_u = build_quick_chart(df_u, x_col_u, y_col_u, ch_type, simulate_truncated_axis=trunc_u, simulate_inverted_axis=inv_u)

    with c3:
        with st.container(border=True, height=440):
            st.markdown("**Step 3 · Written Caption / Summary**")
            default_cap = (
                "Revenue grew from 92 in Q1 2026 to 101.5 in Q4 2026. "
                "Higher ad spend directly drove the Q4 revenue jump. "
                "Profits jumped by 300% to hit 500."
            )
            caption_u = st.text_area("Caption", value=default_cap, height=195, key="up_caption", label_visibility="collapsed")

    if fig_u is None:
        fx = x_col_u or df_u.columns[0]
        fy = y_col_u or (df_u.columns[1] if len(df_u.columns) > 1 else df_u.columns[0])
        fig_u = build_quick_chart(df_u, fx, fy, "Bar", simulate_truncated_axis=True)

    render_audit_command_view(
        df=df_u,
        fig_dict=fig_u,
        caption=caption_u,
        selected_x_col=x_col_u,
        selected_y_col=y_col_u,
        selected_date_col=date_col_u,
        key_prefix="upload",
        case_title=f"Custom Chart: {y_col_u or 'Dataset'}",
        plotted_df=df_u,
        agg_used="sum",
    )


# ---------------------------------------------------------------------------
# Tab 4: Research & Benchmark Results (Person A 60-Case Comparison)
# ---------------------------------------------------------------------------


def _fmt_pct(val: Any) -> str:
    """Format a float ratio (0.988) or percentage (98.8) cleanly as '98.8%'."""
    if val is None:
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if 0.0 <= num <= 1.0:
        num *= 100.0
    return f"{num:.1f}%"


def _to_pct_num(val: Any) -> float | None:
    """Convert ratio (0.988) or percentage (98.8) to 0-100 float."""
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num * 100.0 if 0.0 <= num <= 1.0 else num


def _deep_lookup(data: dict[str, Any], candidate_paths: tuple[tuple[str, ...], ...]) -> Any:
    """Look up the first non-None value across multiple possible JSON key paths."""
    for path in candidate_paths:
        cur: Any = data
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return None


def _extract_benchmark_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    """Adaptively extract VeriVis Lite vs. Vision-Only LLM metrics from comparison_summary.json."""
    verivis_f1 = _deep_lookup(
        summary,
        (
            ("verivis_lite", "f1"),
            ("verivis_lite", "f1_score"),
            ("verivis", "f1"),
            ("verivis", "f1_score"),
            ("verivis_f1",),
            ("verivis_lite_f1",),
            ("metrics", "verivis_lite", "f1"),
        ),
    )
    llm_f1 = _deep_lookup(
        summary,
        (
            ("vision_only_llm", "f1"),
            ("vision_only_llm", "f1_score"),
            ("vision_llm", "f1"),
            ("baseline", "f1"),
            ("baseline", "f1_score"),
            ("llm_baseline", "f1"),
            ("baseline_f1",),
            ("vision_llm_f1",),
            ("metrics", "vision_only_llm", "f1"),
        ),
    )
    verivis_fpr = _deep_lookup(
        summary,
        (
            ("verivis_lite", "fpr"),
            ("verivis_lite", "false_positive_rate"),
            ("verivis", "fpr"),
            ("verivis", "false_positive_rate"),
            ("verivis_fpr",),
            ("verivis_lite_fpr",),
            ("metrics", "verivis_lite", "fpr"),
        ),
    )
    llm_fpr = _deep_lookup(
        summary,
        (
            ("vision_only_llm", "fpr"),
            ("vision_only_llm", "false_positive_rate"),
            ("vision_llm", "fpr"),
            ("baseline", "fpr"),
            ("baseline", "false_positive_rate"),
            ("llm_baseline", "fpr"),
            ("baseline_fpr",),
            ("vision_llm_fpr",),
            ("metrics", "vision_only_llm", "fpr"),
        ),
    )
    p_value = _deep_lookup(
        summary,
        (
            ("mcnemar_test", "p_value"),
            ("mcnemar", "p_value"),
            ("mcnemar_p_value",),
            ("p_value",),
            ("statistical_test", "p_value"),
            ("significance", "p_value"),
        ),
    )
    model_name = _deep_lookup(
        summary,
        (
            ("vision_only_llm", "model"),
            ("baseline", "model"),
            ("baseline_model",),
            ("llm_model",),
        ),
    ) or "gemini-3.5-flash-lite"

    return {
        "verivis_f1": _to_pct_num(verivis_f1),
        "llm_f1": _to_pct_num(llm_f1),
        "verivis_fpr": _to_pct_num(verivis_fpr),
        "llm_fpr": _to_pct_num(llm_fpr),
        "p_value": float(p_value) if p_value is not None else None,
        "model_name": str(model_name),
    }


def render_tab_research_results() -> None:
    """Render Tab 4: Research & Benchmark Results comparing VeriVis Lite vs. Vision-Only LLM."""
    _render_html('<div class="vv-section-title">60-Case Empirical Evaluation: VeriVis Lite vs. Vision-Only LLM</div>')

    if not COMPARISON_SUMMARY_PATH.is_file():
        _render_html("""
            <div class="vv-card">
                <span class="vv-badge vv-badge-warn">Awaiting Benchmark Output</span>
                <div class="vv-finding-title" style="margin-top:10px;">
                    <code>benchmark/comparison_summary.json</code> not found yet
                </div>
                <div class="vv-finding-desc">
                    Once Person A commits <code>benchmark/comparison_summary.json</code> and the comparison plots
                    under <code>benchmark/plots/</code>, this tab will automatically display the 4-card KPI comparison,
                    McNemar's statistical significance badge, and side-by-side accuracy charts.
                </div>
            </div>
            """)
    else:
        try:
            summary_data = json.loads(COMPARISON_SUMMARY_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            st.error(f"Could not parse `benchmark/comparison_summary.json`: {exc}")
            summary_data = {}

        m = _extract_benchmark_metrics(summary_data)
        vv_f1_str = f"{m['verivis_f1']:.1f}%" if m["verivis_f1"] is not None else "N/A"
        llm_f1_str = f"{m['llm_f1']:.1f}%" if m["llm_f1"] is not None else "N/A"
        f1_gain_txt = (
            f"+{m['verivis_f1'] - m['llm_f1']:.1f} pts over Vision-Only LLM"
            if (m["verivis_f1"] is not None and m["llm_f1"] is not None)
            else "Hybrid 3-layer deterministic + provenance engine"
        )

        if m["llm_fpr"] is not None and m["verivis_fpr"] is not None:
            fpr_drop = m["llm_fpr"] - m["verivis_fpr"]
            fpr_val_str = f"-{fpr_drop:.1f} pts" if fpr_drop >= 0 else f"+{abs(fpr_drop):.1f} pts"
            fpr_sub_str = f"{m['llm_fpr']:.1f}% (LLM) → {m['verivis_fpr']:.1f}% (VeriVis)"
        else:
            fpr_val_str = "N/A"
            fpr_sub_str = "False-positive rate comparison"

        p_val = m["p_value"]
        if p_val is not None:
            p_str = f"p = {p_val:.2e}" if p_val < 0.0001 else f"p = {p_val:.4f}"
            if p_val < 0.05:
                p_badge_html = '<span class="vv-badge vv-badge-pass" style="margin-top:6px;">H1 Statistically Proven (p &lt; 0.05)</span>'
            else:
                p_badge_html = '<span class="vv-badge vv-badge-warn" style="margin-top:6px;">Not Significant (p &gt;= 0.05)</span>'
        else:
            p_str = "N/A"
            p_badge_html = '<span class="vv-badge vv-badge-warn" style="margin-top:6px;">McNemar Test Pending</span>'

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _render_html(f"""
                <div class="vv-kpi-card">
                    <div class="vv-kpi-label">VeriVis Lite F1 Score</div>
                    <div class="vv-kpi-value" style="color:#10B981;">{vv_f1_str}</div>
                    <div class="vv-kpi-sub">{f1_gain_txt}</div>
                </div>
                """)
        with c2:
            _render_html(f"""
                <div class="vv-kpi-card">
                    <div class="vv-kpi-label">Vision-Only LLM F1</div>
                    <div class="vv-kpi-value" style="color:#F59E0B;">{llm_f1_str}</div>
                    <div class="vv-kpi-sub">Baseline: {html.escape(m['model_name'])}</div>
                </div>
                """)
        with c3:
            _render_html(f"""
                <div class="vv-kpi-card">
                    <div class="vv-kpi-label">False-Positive Rate Drop</div>
                    <div class="vv-kpi-value" style="color:#38BDF8;">{fpr_val_str}</div>
                    <div class="vv-kpi-sub">{fpr_sub_str}</div>
                </div>
                """)
        with c4:
            _render_html(f"""
                <div class="vv-kpi-card">
                    <div class="vv-kpi-label">McNemar's Test Significance</div>
                    <div class="vv-kpi-value" style="color:#F8FAFC;">{p_str}</div>
                    <div>{p_badge_html}</div>
                </div>
                """)

        with st.expander("Inspect Raw comparison_summary.json"):
            st.json(summary_data)

    _render_html('<div class="vv-section-title">Benchmark Comparison Charts</div>')
    p1, p2 = st.columns(2)
    with p1:
        _render_html('<div class="vv-card"><div class="vv-kpi-label">Overall Detection Metrics (Precision / Recall / F1)</div>')
        if OVERALL_METRICS_PLOT.is_file():
            _render_image(OVERALL_METRICS_PLOT)
        else:
            st.caption("Awaiting `benchmark/plots/overall_metrics.png` from Person A's benchmark run.")
        _render_html("</div>")

    with p2:
        _render_html('<div class="vv-card"><div class="vv-kpi-label">Accuracy Breakdown by Misinformation Category</div>')
        if CATEGORY_ACCURACY_PLOT.is_file():
            _render_image(CATEGORY_ACCURACY_PLOT)
        else:
            st.caption("Awaiting `benchmark/plots/category_accuracy.png` from Person A's benchmark run.")
        _render_html("</div>")


def main() -> None:
    inject_command_center_css()
    render_hero_header()

    tab_copilot, tab_benchmark, tab_upload, tab_research = st.tabs(
        [
            "🛡️ Live AI Copilot Guardrail",
            "📊 Benchmark Explorer (60 Real Cases)",
            "📁 Upload Your Own Chart",
            "📈 Research & Benchmark Results",
        ]
    )

    with tab_copilot:
        render_tab_live_copilot()

    with tab_benchmark:
        render_tab_benchmark_explorer()

    with tab_upload:
        render_tab_custom_upload()

    with tab_research:
        render_tab_research_results()

    _render_html(
        '<div class="vv-footer">'
        '<span style="color:#38BDF8;font-weight:600;">VeriVis Lite</span> &bull; '
        'MCARP31 Master&rsquo;s Research Project &nbsp;|&nbsp; '
        'Built by <strong>Paridhi Sureka</strong> (Data Integrity &amp; Empirical Evaluation) &amp; '
        '<strong>Ashutosh Pandey</strong> (Visual Linter, Narrative &amp; App)'
        '</div>'
    )


if __name__ == "__main__":
    main()