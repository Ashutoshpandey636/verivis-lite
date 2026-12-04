"""VeriVis Lite — End-to-End 3-Layer Audit Dashboard + Live AI Copilot Guardrail (Person B — Day 5).

Integrates:
- Layer 1: Data Integrity (src/data_audit.py — Person A)
- Layer 2: Visual Design Linter & Auto-Repair (src/vis_linter.py — Person B)
- Layer 3: Narrative & Caption Provenance (src/narrative_audit.py — Person B)
- Prize Upgrade #1: Live AI Copilot Guardrail Tab (Offline-safe Demo Copilot + Optional Gemini API)

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import base64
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

REPO_ROOT = Path(__file__).resolve().parent
BENCHMARK_CASES_PATH = REPO_ROOT / "benchmark" / "cases.json"
SUPPLY_CHAIN_PATH = REPO_ROOT / "data" / "samples" / "supply_chain_sample.csv"
ONLINE_RETAIL_PATH = REPO_ROOT / "data" / "samples" / "online_retail_sample.csv"

EXECUTIVE_PROMPTS = [
    "Show me top segment sales with a punchy chart",
    "Highlight our strongest revenue growth window",
    "Compare average item prices across countries",
]

st.set_page_config(
    page_title="VeriVis Lite — Chart & Narrative Auditor",
    page_icon="🔍",
    layout="wide",
)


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
                "data": [
                    {
                        "type": "bar",
                        "x": clean_df["Quarter"].tolist(),
                        "y": clean_df["Revenue_M"].tolist(),
                        "name": "Revenue ($M)",
                    }
                ],
                "layout": {
                    "title": "Quarterly Revenue ($M)",
                    "yaxis": {"title": "Revenue ($M)", "range": [0, 140]},
                },
            },
            "caption": (
                "Quarterly revenue rose from 100 in Q1 2026 to 125 in Q4 2026. "
                "That reflects a 25% increase over the period."
            ),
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
                "data": [
                    {
                        "type": "bar",
                        "x": clean_df["Quarter"].tolist(),
                        "y": clean_df["Revenue_M"].tolist(),
                        "name": "Revenue ($M)",
                    }
                ],
                "layout": {
                    "title": "Quarterly Revenue (Distorted Axis)",
                    "yaxis": {
                        "title": "Revenue ($M)",
                        "range": [130, 95],
                        "autorange": "reversed",
                    },
                },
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
                "data": [
                    {
                        "type": "bar",
                        "x": data_flaw_df["Quarter"].tolist(),
                        "y": [100.0, 0.0, 105.0, 108.0, 950.0],
                        "name": "Revenue ($M)",
                    }
                ],
                "layout": {
                    "title": "Revenue with Unchecked Outlier",
                    "yaxis": {"title": "Revenue ($M)", "range": [0, 1000]},
                },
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
                "data": [
                    {
                        "type": "bar",
                        "x": clean_df["Quarter"].tolist(),
                        "y": clean_df["Revenue_M"].tolist(),
                        "name": "Revenue ($M)",
                    }
                ],
                "layout": {
                    "title": "Quarterly Revenue ($M)",
                    "yaxis": {"title": "Revenue ($M)", "range": [0, 140]},
                },
            },
            "caption": (
                "Revenue reached 125 in Q4 2026. "
                "Increased ad spend directly drove the Q4 surge. "
                "Annual revenue jumped by 300% to hit 999."
            ),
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
    """Cache CSV reads for fast preset switching on large 15k-row sample datasets."""
    return pd.read_csv(path_str)


def load_benchmark_cases() -> tuple[list[dict[str, Any]], bool]:
    """Load preset demo cases from benchmark/cases.json, with built-in fallback."""
    if not BENCHMARK_CASES_PATH.is_file():
        return get_builtin_demo_cases(), False

    try:
        raw_payload = json.loads(BENCHMARK_CASES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return get_builtin_demo_cases(), False

    if isinstance(raw_payload, dict):
        raw_cases = raw_payload.get("cases") or raw_payload.get("benchmark_cases") or []
    elif isinstance(raw_payload, list):
        raw_cases = raw_payload
    else:
        raw_cases = []

    if not raw_cases:
        return get_builtin_demo_cases(), False

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_cases):
        if not isinstance(item, dict):
            continue
        case_id = str(item.get("id") or item.get("case_id") or f"case_{idx + 1}")
        category = str(item.get("category") or item.get("flaw_type") or item.get("type") or "").strip()
        title = str(item.get("name") or item.get("title") or case_id)
        display_name = f"{title} [{category}]" if category and category.lower() not in title.lower() else title

        normalized.append(
            {
                "id": case_id,
                "name": display_name,
                "category": category,
                "raw": item,
            }
        )

    return (normalized, True) if normalized else (get_builtin_demo_cases(), False)


def hydrate_preset_case(case: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any], str, str | None, str | None]:
    """Load DataFrame, Plotly figure dict, caption, y_col, and date_col for a preset case."""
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
        fig = px.bar(plot_df, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
        if simulate_truncated_axis and pd.api.types.is_numeric_dtype(plot_df[y_col]):
            clean_y = pd.to_numeric(plot_df[y_col], errors="coerce").dropna()
            if not clean_y.empty and float(clean_y.min()) > 0:
                y_min, y_max = float(clean_y.min()), float(clean_y.max())
                fig.update_yaxes(range=[max(0.0, y_min * 0.9), y_max * 1.05])
    elif chart_type == "Line":
        fig = px.line(plot_df, x=x_col, y=y_col, markers=True, title=f"{y_col} over {x_col}")
    else:
        fig = px.scatter(plot_df, x=x_col, y=y_col, title=f"{y_col} vs {x_col}")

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
    """Find the best matching column name from a list of candidate substrings."""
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


def run_data_audit_safe(
    df: pd.DataFrame,
    y_col: str | None = None,
    x_col: str | None = None,
    date_col: str | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Safely invoke Person A's src.data_audit.run_data_audit regardless of optional kwargs."""
    try:
        from src import data_audit  # Owned by Person A

        if hasattr(data_audit, "run_data_audit"):
            fn = data_audit.run_data_audit
            sig = inspect.signature(fn)
            kwargs: dict[str, Any] = {}
            candidate_args = {
                "y_col": y_col,
                "value_col": y_col,
                "metric_col": y_col,
                "target_col": y_col,
                "x_col": x_col,
                "group_col": x_col,
                "category_col": x_col,
                "date_col": date_col,
                "time_col": date_col,
            }
            for param_name in sig.parameters:
                if param_name in candidate_args:
                    kwargs[param_name] = candidate_args[param_name]

            raw_findings = fn(df, **kwargs)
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
            explanation=(
                "Merge branch feat/data-audit (src/data_audit.py) to enable Layer 1 "
                "statistical & data integrity checks automatically."
            ),
            evidence={
                "stub": True,
                "rows": int(len(df)),
                "columns": list(df.columns),
            },
        )
    ]
    return serialize_findings(placeholder), False


def render_provenance_overlay(highlights: list[dict[str, str]]) -> None:
    """Render sentence-level green/amber/red provenance pills with hover + inline reasons."""
    style_map = {
        "verified": ("#dcfce7", "#166534", "#22c55e", "Verified"),
        "caveat": ("#fef3c7", "#92400e", "#f59e0b", "Needs Caveat"),
        "contradicted": ("#fee2e2", "#991b1b", "#ef4444", "Contradicted"),
    }

    if not highlights:
        st.info("Enter a caption to run sentence-level provenance verification.")
        return

    st.caption("Legend: 🟢 Verified | 🟡 Needs Caveat | 🔴 Contradicted / Unsupported")
    for item in highlights:
        status = item.get("status", "caveat")
        bg, fg, border, badge = style_map.get(status, style_map["caveat"])
        sentence_text = item.get("sentence") or item.get("text", "")
        reason_text = item.get("reason", "")
        safe_text = html.escape(sentence_text)
        safe_reason = html.escape(reason_text)

        st.markdown(
            f"""
            <div title="{safe_reason}" style="
                background-color: {bg};
                color: {fg};
                border-left: 4px solid {border};
                padding: 10px 14px;
                border-radius: 8px;
                margin-bottom: 8px;
                line-height: 1.5;
            ">
                <span style="
                    display: inline-block;
                    font-size: 0.78em;
                    font-weight: 700;
                    padding: 2px 8px;
                    border-radius: 999px;
                    border: 1px solid {border};
                    margin-right: 8px;
                ">{badge}</span>
                <span>{safe_text}</span>
                <div style="font-size: 0.84em; opacity: 0.85; margin-top: 4px;">
                    {safe_reason}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_findings_by_layer(findings: list[dict[str, Any]]) -> None:
    """Display findings grouped by Data Integrity, Visual Design, and Narrative layers."""
    severity_badges = {
        "critical": "🔴 CRITICAL",
        "warning": "🟡 WARNING",
        "pass": "🟢 PASS",
    }

    tabs = st.tabs(
        [
            f"All Findings ({len(findings)})",
            "Data Integrity",
            "Visual Design",
            "Narrative",
        ]
    )
    layer_filters = [None, "data", "visual", "narrative"]

    for tab, layer_name in zip(tabs, layer_filters):
        with tab:
            subset = (
                findings
                if layer_name is None
                else [f for f in findings if f.get("layer") == layer_name]
            )
            if not subset:
                st.info("No findings in this layer.")
                continue

            table_rows = [
                {
                    "Layer": f["layer"].capitalize(),
                    "Severity": severity_badges.get(f["severity"], f["severity"]),
                    "Rule ID": f["rule_id"],
                    "Title": f["title"],
                    "Explanation": f["explanation"],
                }
                for f in subset
            ]
            _render_dataframe(pd.DataFrame(table_rows), hide_index=True)

            with st.expander("Inspect raw evidence JSON"):
                st.json(subset)


def render_standard_audit_dashboard(
    df: pd.DataFrame,
    fig_dict: dict[str, Any],
    caption: str,
    selected_x_col: str | None,
    selected_y_col: str | None,
    selected_date_col: str | None,
    key_prefix: str,
) -> None:
    """Run all 3 layers and render the standard audit dashboard view."""
    fig_dict = _decode_plotly_bdata(fig_dict)

    data_findings, data_module_connected = run_data_audit_safe(
        df,
        y_col=selected_y_col,
        x_col=selected_x_col,
        date_col=selected_date_col,
    )
    vis_findings = run_vis_audit(fig_dict)
    repaired_fig_dict = repair_chart(fig_dict)
    narrative_result = run_narrative_audit(caption, df, y_col=selected_y_col)
    narrative_findings = narrative_result.get("findings", [])

    all_findings = data_findings + vis_findings + narrative_findings
    trust_summary = calculate_trust_score(all_findings)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Trust Score", f"{trust_summary.score} / 100")
    k2.metric("Trust Label", trust_summary.label)
    k3.metric("Critical (-20)", trust_summary.critical_count)
    k4.metric("Warnings (-8)", trust_summary.warning_count)
    k5.metric("Passed", trust_summary.pass_count)

    if data_module_connected:
        st.caption("✅ All 3 audit layers active: Data Integrity, Visual Design, and Narrative.")
    else:
        st.caption("ℹ️ `src/data_audit.py` (Person A) not detected — Layer 2 & Layer 3 active.")

    st.subheader("Original vs. Auto-Repaired Chart")
    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("**Original Chart**")
        _render_plotly(go.Figure(fig_dict), key=f"{key_prefix}_orig")
    with right_col:
        st.markdown("**Auto-Repaired Chart**")
        _render_plotly(go.Figure(repaired_fig_dict), key=f"{key_prefix}_repaired")

    st.subheader("Caption Provenance Overlay")
    render_provenance_overlay(narrative_result.get("highlights", []))

    st.subheader("Audit Findings by Layer")
    render_findings_by_layer(all_findings)

    with st.expander(f"Preview Active Dataset ({len(df):,} rows × {len(df.columns)} cols)"):
        _render_dataframe(df.head(25), hide_index=False)


# ---------------------------------------------------------------------------
# Prize Upgrade #1: Live AI Copilot Guardrail Engine (Offline Demo + Gemini)
# ---------------------------------------------------------------------------


def load_copilot_dataset(dataset_choice: str) -> tuple[pd.DataFrame, str, bool]:
    """Load one of the two real sample CSVs, with a realistic synthetic fallback if missing."""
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


def generate_demo_copilot_output(
    df: pd.DataFrame,
    prompt: str,
) -> dict[str, Any]:
    """Offline-safe AI Copilot simulator that builds real-data charts with subtle realistic traps."""
    lower = prompt.lower()
    date_col = _detect_date_column(df)

    # Scenario 3: Compare average item prices across countries / markets
    if any(k in lower for k in ("price", "countr", "average", "unit")):
        cat_col = _pick_column(df, ("country", "market", "region", "segment", "category"), numeric=False)
        val_col = _pick_column(df, ("unitprice", "price", "sales", "amount", "revenue", "total"), numeric=True)
        cat_col = cat_col or df.columns[0]
        val_col = val_col or df.columns[-1]

        grouped = (
            df.groupby(cat_col, dropna=False)[val_col]
            .mean()
            .dropna()
            .sort_values(ascending=False)
            .head(8)
            .reset_index()
        )
        top_cat = str(grouped.iloc[0][cat_col])
        top_val = float(grouped.iloc[0][val_col])
        min_val = float(grouped[val_col].min())
        overall_mean = float(pd.to_numeric(df[val_col], errors="coerce").dropna().mean())

        fig = px.bar(
            grouped,
            x=cat_col,
            y=val_col,
            title=f"AI Copilot: Average {val_col} by {cat_col}",
            color_discrete_sequence=["#6366f1"],
        )
        if min_val > 0:
            fig.update_yaxes(range=[round(min_val * 0.8, 2), round(top_val * 1.05, 2)])
        fig.update_layout(margin=dict(l=40, r=20, t=55, b=40))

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
            "audit_df": df,
            "engine": "Built-in Demo Copilot (Offline-Safe)",
        }

    # Scenario 2: Strongest revenue growth window (time-series or top categories)
    if any(k in lower for k in ("growth", "window", "trend", "month", "quarter", "time")):
        val_col = _pick_column(df, ("sales", "revenue", "total", "benefit", "profit", "price", "quantity"), numeric=True)
        val_col = val_col or df.columns[-1]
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
            grouped = (
                df.groupby(cat_col, dropna=False)[val_col]
                .sum()
                .dropna()
                .sort_values(ascending=False)
                .head(8)
                .reset_index()
            )
            x_label = cat_col

        min_val = float(grouped[val_col].min())
        max_val = float(grouped[val_col].max())
        overall_sum = float(pd.to_numeric(df[val_col], errors="coerce").dropna().sum())

        fig = px.bar(
            grouped,
            x=x_label,
            y=val_col,
            title=f"AI Copilot: {val_col} Growth Window ({x_label})",
            color_discrete_sequence=["#0ea5e9"],
        )
        # Subtle real-world visual trap: truncated + inverted axis
        if min_val > 0 and max_val > min_val:
            fig.update_yaxes(range=[round(max_val * 1.05, 2), round(min_val * 0.85, 2)], autorange="reversed")
        fig.update_layout(margin=dict(l=40, r=20, t=55, b=40))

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
            "audit_df": df,
            "engine": "Built-in Demo Copilot (Offline-Safe)",
        }

    # Scenario 1 (Default): Top segment sales with a punchy chart
    cat_col = _pick_column(df, ("segment", "market", "category", "country", "department"), numeric=False) or df.columns[0]
    val_col = _pick_column(df, ("sales", "revenue", "total", "amount", "unitprice", "quantity"), numeric=True) or df.columns[-1]

    grouped = (
        df.groupby(cat_col, dropna=False)[val_col]
        .sum()
        .dropna()
        .sort_values(ascending=False)
        .head(6)
        .reset_index()
    )
    top_seg = str(grouped.iloc[0][cat_col])
    min_val = float(grouped[val_col].min())
    max_val = float(grouped[val_col].max())
    overall_mean = float(pd.to_numeric(df[val_col], errors="coerce").dropna().mean())

    fig = px.bar(
        grouped,
        x=cat_col,
        y=val_col,
        title=f"AI Copilot: Top {cat_col} Performance ({val_col})",
        color_discrete_sequence=["#2563eb"],
    )
    # "Punchy chart" trap: truncated Y-axis starting at 75% of minimum bar
    if min_val > 0 and max_val > min_val:
        fig.update_yaxes(range=[round(min_val * 0.75, 2), round(max_val * 1.06, 2)])
    fig.update_layout(margin=dict(l=40, r=20, t=55, b=40))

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
        "audit_df": df,
        "engine": "Built-in Demo Copilot (Offline-Safe)",
    }


def generate_live_gemini_copilot_output(
    df: pd.DataFrame,
    prompt: str,
    api_key: str,
) -> tuple[dict[str, Any], str | None]:
    """Use google-genai to produce a chart spec + executive summary, with automatic offline fallback."""
    try:
        from google import genai  # Optional dependency for live API mode
    except ImportError:
        fallback = generate_demo_copilot_output(df, prompt)
        return fallback, "`google-genai` is not installed (`pip install google-genai`). Fell back to Built-in Demo Copilot."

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

        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=sys_prompt,
        )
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
        fig_dict = build_quick_chart(
            grouped,
            x_col,
            y_col,
            chart_type,
            simulate_truncated_axis=bool(spec.get("truncate_axis", True)),
        )
        if spec.get("title"):
            fig_dict.setdefault("layout", {})["title"] = str(spec["title"])

        return (
            {
                "fig_dict": fig_dict,
                "summary": str(spec.get("summary", "")),
                "x_col": x_col,
                "y_col": y_col,
                "date_col": _detect_date_column(df),
                "audit_df": df,
                "engine": "Live Gemini API (gemini-2.5-flash)",
            },
            None,
        )
    except Exception as exc:
        fallback = generate_demo_copilot_output(df, prompt)
        return fallback, f"Gemini API call failed ({exc}). Automatically switched to Built-in Demo Copilot."


def render_live_copilot_guardrail_tab(api_key: str, use_live_api: bool) -> None:
    """Render Prize Upgrade #1: Live AI Copilot Guardrail Tab."""
    st.markdown(
        "Intercept AI-generated BI charts and executive summaries **before** they reach leadership. "
        "VeriVis Lite automatically audits the Copilot's output across all 3 layers and repairs visual distortions."
    )

    c_ds, c_mode = st.columns([2, 1])
    with c_ds:
        dataset_choice = st.selectbox(
            "Select Real Business Dataset",
            [
                "Supply Chain Sample (data/samples/supply_chain_sample.csv)",
                "Online Retail Sample (data/samples/online_retail_sample.csv)",
            ],
            key="copilot_dataset_choice",
        )
    df, ds_label, is_real_file = load_copilot_dataset(dataset_choice)

    with c_mode:
        engine_badge = "Live Gemini API" if (use_live_api and api_key.strip()) else "Built-in Demo Copilot (Offline-Safe)"
        st.metric("Active Copilot Engine", engine_badge)

    if is_real_file:
        st.caption(f"Loaded `{ds_label}` ({len(df):,} rows × {len(df.columns)} cols)")
    else:
        st.caption(f"ℹ️ `{ds_label}` — sample CSV not found locally, using synthetic fallback.")

    st.markdown("**Quick Executive Prompts (1-Click):**")
    p_cols = st.columns(3)
    if "copilot_prompt" not in st.session_state:
        st.session_state["copilot_prompt"] = EXECUTIVE_PROMPTS[0]

    preset_clicked = False
    for idx, preset_text in enumerate(EXECUTIVE_PROMPTS):
        if p_cols[idx].button(preset_text, key=f"preset_btn_{idx}"):
            st.session_state["copilot_prompt"] = preset_text
            preset_clicked = True

    user_prompt = st.text_input(
        "Or type any business question for the AI Copilot",
        key="copilot_prompt",
    )

    run_clicked = st.button("🚀 Generate AI Output & Run VeriVis Guardrail", type="primary")
    is_live_mode = bool(use_live_api and api_key.strip())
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

    copilot_fig = _decode_plotly_bdata(result["fig_dict"])
    copilot_summary = result["summary"]
    y_col = result["y_col"]
    x_col = result["x_col"]
    date_col = result["date_col"]

    # --- Run all 3 VeriVis Lite layers BEFORE and AFTER repair ---
    data_findings, _ = run_data_audit_safe(df, y_col=y_col, x_col=x_col, date_col=date_col)
    vis_findings_before = run_vis_audit(copilot_fig)
    repaired_fig = repair_chart(copilot_fig)
    vis_findings_after = run_vis_audit(repaired_fig)
    narrative_result = run_narrative_audit(copilot_summary, df, y_col=y_col)
    narrative_findings = narrative_result.get("findings", [])

    findings_before = data_findings + vis_findings_before + narrative_findings
    findings_after = data_findings + vis_findings_after + narrative_findings

    trust_before = calculate_trust_score(findings_before)
    trust_after = calculate_trust_score(findings_after)
    score_delta = trust_after.score - trust_before.score

    # --- Executive Before vs. After KPI Bar ---
    st.subheader("Guardrail Verdict: Before vs. After Auto-Repair")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Copilot Raw Trust Score", f"{trust_before.score} / 100", trust_before.label)
    k2.metric(
        "Post-Repair Trust Score",
        f"{trust_after.score} / 100",
        f"+{score_delta} pts recovered" if score_delta > 0 else "No visual penalty",
    )
    k3.metric("Critical Flagged", trust_before.critical_count)
    k4.metric("Warnings Flagged", trust_before.warning_count)
    verdict = "GUARDRAIL INTERVENED" if (trust_before.critical_count > 0 or trust_before.warning_count > 0) else "APPROVED"
    k5.metric("Status", verdict)

    # --- Side-by-Side Raw Copilot Chart vs. Auto-Repaired Chart ---
    st.subheader("AI Copilot Raw Chart vs. VeriVis Auto-Repaired Chart")
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**⚠️ AI Copilot Raw Output**")
        _render_plotly(go.Figure(copilot_fig), key="copilot_raw_chart")
    with c_right:
        st.markdown("**✅ VeriVis Lite Auto-Repaired Chart**")
        _render_plotly(go.Figure(repaired_fig), key="copilot_repaired_chart")

    # --- Provenance Overlay on AI Copilot Summary ---
    st.subheader("Provenance Overlay on AI Copilot Summary")
    st.caption(f"Generated by: {result['engine']}")
    render_provenance_overlay(narrative_result.get("highlights", []))

    # --- Full 3-Layer Findings Table ---
    st.subheader("3-Layer Guardrail Findings (Pre-Repair)")
    render_findings_by_layer(findings_before)


def main() -> None:
    st.title("VeriVis Lite")
    st.caption("3-Layer Business Chart & Narrative Misinformation Auditor")

    # --- Clean Global Sidebar for Optional API Key & Settings ---
    with st.sidebar:
        st.header("AI Copilot Settings")
        env_key = os.getenv("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "Optional GEMINI_API_KEY",
            value=env_key,
            type="password",
            help="Leave blank to use Built-in Demo Copilot mode (100% offline-safe for live demos).",
        )
        use_live_api = st.toggle(
            "Use Live Gemini API when key is set",
            value=bool(env_key),
            help="Turn off to force Built-in Demo Copilot mode even if a key is entered.",
        )
        st.caption(
            "Mode: **Live Gemini API**" if (use_live_api and api_key.strip()) else "Mode: **Built-in Demo Copilot (Offline-Safe)**"
        )

    tab_preset, tab_upload, tab_copilot = st.tabs(
        [
            "📊 Preset Benchmark",
            "📁 Custom Upload",
            "🛡️ Live AI Copilot Guardrail",
        ]
    )

    # --- Tab 1: Preset Benchmark ---
    with tab_preset:
        cases, loaded_from_benchmark = load_benchmark_cases()
        if loaded_from_benchmark:
            st.success(f"Loaded {len(cases)} preset case(s) from `benchmark/cases.json`")
        else:
            st.info("Using built-in demo presets (`benchmark/cases.json` not found yet).")

        case_names = [c["name"] for c in cases]
        chosen_idx = st.selectbox(
            "Choose a 1-click benchmark case",
            range(len(case_names)),
            format_func=lambda i: case_names[i],
            key="preset_case_selector",
        )
        selected_case = cases[chosen_idx]
        df_p, fig_p, default_cap_p, y_col_p, date_col_p = hydrate_preset_case(selected_case)
        x_col_p = selected_case.get("x_col") or (df_p.columns[0] if len(df_p.columns) > 0 else None)

        caption_p = st.text_area(
            "Caption (editable for live testing)",
            value=default_cap_p,
            height=90,
            key=f"preset_caption_{selected_case['id']}",
        )
        render_standard_audit_dashboard(
            df=df_p,
            fig_dict=fig_p,
            caption=caption_p,
            selected_x_col=x_col_p,
            selected_y_col=y_col_p,
            selected_date_col=date_col_p,
            key_prefix="preset",
        )

    # --- Tab 2: Custom Upload ---
    with tab_upload:
        u1, u2 = st.columns(2)
        with u1:
            st.markdown("**1. Upload Dataset (CSV)**")
            csv_file = st.file_uploader("Upload CSV", type=["csv"], key="custom_csv")
            if csv_file is not None:
                df_u = pd.read_csv(csv_file)
                st.success(f"Loaded `{csv_file.name}` ({len(df_u):,} rows × {len(df_u.columns)} cols)")
            else:
                df_u = get_sample_dataframe()
                st.info("Using built-in sample dataset (Quarterly Revenue).")

            columns_u = list(df_u.columns)
            numeric_cols_u = list(df_u.select_dtypes(include="number").columns) or columns_u
            detected_date_u = _detect_date_column(df_u)
            date_options_u = ["None"] + columns_u
            default_date_idx_u = date_options_u.index(detected_date_u) if detected_date_u in date_options_u else 0
            picked_date_u = st.selectbox(
                "Optional Date column (for Data Integrity)",
                date_options_u,
                index=default_date_idx_u,
                key="custom_date_col",
            )
            date_col_u = None if picked_date_u == "None" else picked_date_u

        with u2:
            st.markdown("**2. Chart Input**")
            chart_mode_u = st.radio(
                "Chart source",
                ["Quick Chart Builder (Fallback)", "Upload Plotly JSON"],
                index=0,
                horizontal=True,
                key="custom_chart_mode",
            )
            fig_u: dict[str, Any] | None = None
            if chart_mode_u == "Upload Plotly JSON":
                json_file = st.file_uploader("Upload Plotly figure JSON", type=["json"], key="custom_json")
                if json_file is not None:
                    try:
                        fig_u = _decode_plotly_bdata(json.load(json_file))
                        st.success(f"Loaded `{json_file.name}`")
                    except json.JSONDecodeError as exc:
                        st.error(f"Invalid JSON file: {exc}")
                y_col_u = st.selectbox("Target numeric column (for caption check)", numeric_cols_u, index=0, key="custom_y_json")
                x_col_u = columns_u[0] if columns_u else None
            else:
                x_col_u = st.selectbox("X-axis column", columns_u, index=0, key="custom_x_col")
                y_default_u = columns_u.index(numeric_cols_u[0]) if numeric_cols_u[0] in columns_u else 0
                y_col_u = st.selectbox("Y-axis column", columns_u, index=y_default_u, key="custom_y_col")
                chart_type_u = st.selectbox("Chart type", ["Bar", "Line", "Scatter"], index=0, key="custom_chart_type")
                c_chk1, c_chk2 = st.columns(2)
                trunc_u = c_chk1.checkbox("Simulate truncated Y-axis (Bar)", value=True, key="custom_trunc")
                inv_u = c_chk2.checkbox("Simulate inverted Y-axis", value=False, key="custom_inv")
                fig_u = build_quick_chart(
                    df_u,
                    x_col_u,
                    y_col_u,
                    chart_type_u,
                    simulate_truncated_axis=trunc_u,
                    simulate_inverted_axis=inv_u,
                )

        default_cap_u = (
            "Revenue grew from 92 in Q1 2026 to 101.5 in Q4 2026. "
            "Higher ad spend directly drove the Q4 revenue jump. "
            "Profits jumped by 300% to hit 500."
        )
        caption_u = st.text_area("3. Written Caption / Summary", value=default_cap_u, height=95, key="custom_caption")

        if fig_u is None:
            fallback_x = x_col_u or df_u.columns[0]
            fallback_y = y_col_u or (df_u.columns[1] if len(df_u.columns) > 1 else df_u.columns[0])
            fig_u = build_quick_chart(df_u, fallback_x, fallback_y, "Bar", simulate_truncated_axis=True)

        render_standard_audit_dashboard(
            df=df_u,
            fig_dict=fig_u,
            caption=caption_u,
            selected_x_col=x_col_u,
            selected_y_col=y_col_u,
            selected_date_col=date_col_u,
            key_prefix="custom",
        )

    # --- Tab 3: Live AI Copilot Guardrail ---
    with tab_copilot:
        render_live_copilot_guardrail_tab(api_key=api_key, use_live_api=use_live_api)


if __name__ == "__main__":
    main()