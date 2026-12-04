"""VeriVis Lite — End-to-End 3-Layer Audit Dashboard (Person B — Day 4).

Integrates:
- Layer 1: Data Integrity (src/data_audit.py — Person A)
- Layer 2: Visual Design Linter & Auto-Repair (src/vis_linter.py — Person B)
- Layer 3: Narrative & Caption Provenance (src/narrative_audit.py — Person B)

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import inspect
import json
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

st.set_page_config(
    page_title="VeriVis Lite — Chart & Narrative Auditor",
    page_icon="🔍",
    layout="wide",
)


def _render_plotly(fig: go.Figure) -> None:
    """Render a Plotly figure cleanly across Streamlit versions without deprecation warnings."""
    params = inspect.signature(st.plotly_chart).parameters
    if "width" in params:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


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
    # Built-in fallback case already has df + fig_dict
    if "df" in case and "fig_dict" in case:
        return (
            case["df"],
            case["fig_dict"],
            str(case.get("caption", "")),
            case.get("y_col"),
            case.get("date_col"),
        )

    raw = case.get("raw", {})

    # 1. Load CSV dataset
    csv_ref = raw.get("csv_path") or raw.get("data_path") or raw.get("dataset") or raw.get("csv_file")
    csv_path = _resolve_repo_path(str(csv_ref)) if csv_ref else None
    if csv_path is not None:
        df = _read_csv_cached(str(csv_path))
    else:
        df = get_sample_dataframe()

    # 2. Resolve columns
    numeric_cols = list(df.select_dtypes(include="number").columns)
    x_col = raw.get("x_col") or raw.get("x_column") or (df.columns[0] if len(df.columns) > 0 else None)
    y_col = raw.get("y_col") or raw.get("y_column") or raw.get("value_col") or (numeric_cols[0] if numeric_cols else None)
    if y_col not in df.columns:
        y_col = numeric_cols[0] if numeric_cols else (df.columns[-1] if len(df.columns) > 0 else None)
    date_col = raw.get("date_col") or raw.get("date_column") or raw.get("time_col")
    if date_col not in df.columns:
        date_col = None

    # 3. Load or build Plotly figure dict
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
        # Aggregate large datasets cleanly for quick preview charts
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
    return fig.to_dict()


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


def main() -> None:
    st.title("VeriVis Lite")
    st.caption("3-Layer Business Chart & Narrative Misinformation Auditor")

    cases, loaded_from_benchmark = load_benchmark_cases()

    with st.sidebar:
        st.header("Input Mode")
        input_mode = st.radio(
            "Select workflow",
            ["Preset Demo Cases", "Custom Upload"],
            index=0,
        )

        df: pd.DataFrame
        fig_dict: dict[str, Any] | None = None
        caption: str = ""
        selected_x_col: str | None = None
        selected_y_col: str | None = None
        selected_date_col: str | None = None

        if input_mode == "Preset Demo Cases":
            if loaded_from_benchmark:
                st.success(f"Loaded {len(cases)} preset(s) from `benchmark/cases.json`")
            else:
                st.info("Using built-in demo presets (`benchmark/cases.json` not found yet).")

            case_names = [c["name"] for c in cases]
            chosen_idx = st.selectbox(
                "Choose a 1-click demo case",
                range(len(case_names)),
                format_func=lambda i: case_names[i],
            )
            selected_case = cases[chosen_idx]
            df, fig_dict, default_caption, selected_y_col, selected_date_col = hydrate_preset_case(
                selected_case
            )
            selected_x_col = selected_case.get("x_col") or (df.columns[0] if len(df.columns) > 0 else None)

            st.caption(f"Dataset: {len(df):,} rows × {len(df.columns)} cols")
            caption = st.text_area("Caption (editable for live testing)", value=default_caption, height=130)

        else:
            st.header("1. Upload Dataset (CSV)")
            csv_file = st.file_uploader("Upload CSV", type=["csv"])
            if csv_file is not None:
                df = pd.read_csv(csv_file)
                st.success(f"Loaded `{csv_file.name}` ({len(df):,} rows × {len(df.columns)} cols)")
            else:
                df = get_sample_dataframe()
                st.info("Using built-in sample dataset (Quarterly Revenue).")

            columns = list(df.columns)
            numeric_cols = list(df.select_dtypes(include="number").columns) or columns
            detected_date = _detect_date_column(df)
            date_options = ["None"] + columns
            default_date_idx = date_options.index(detected_date) if detected_date in date_options else 0
            picked_date = st.selectbox("Optional Date column (for Data Integrity)", date_options, index=default_date_idx)
            selected_date_col = None if picked_date == "None" else picked_date

            st.header("2. Chart Input")
            chart_mode = st.radio(
                "Chart source",
                ["Upload Plotly JSON", "Quick Chart Builder (Fallback)"],
                index=1,
            )

            if chart_mode == "Upload Plotly JSON":
                json_file = st.file_uploader("Upload Plotly figure JSON", type=["json"])
                if json_file is not None:
                    try:
                        fig_dict = _decode_plotly_bdata(json.load(json_file))
                        st.success(f"Loaded `{json_file.name}`")
                    except json.JSONDecodeError as exc:
                        st.error(f"Invalid JSON file: {exc}")
                else:
                    st.info("Upload a `.json` file or switch to Quick Chart Builder.")
                selected_y_col = st.selectbox("Target numeric column (for caption check)", numeric_cols, index=0)
                selected_x_col = columns[0] if columns else None
            else:
                selected_x_col = st.selectbox("X-axis column", columns, index=0)
                y_default = columns.index(numeric_cols[0]) if numeric_cols[0] in columns else 0
                selected_y_col = st.selectbox("Y-axis column", columns, index=y_default)
                chart_type = st.selectbox("Chart type", ["Bar", "Line", "Scatter"], index=0)
                truncate_demo = st.checkbox("Simulate truncated Y-axis (Bar)", value=True)
                invert_demo = st.checkbox("Simulate inverted Y-axis", value=False)
                fig_dict = build_quick_chart(
                    df,
                    selected_x_col,
                    selected_y_col,
                    chart_type,
                    simulate_truncated_axis=truncate_demo,
                    simulate_inverted_axis=invert_demo,
                )

            st.header("3. Written Caption")
            default_caption = (
                "Revenue grew from 92 in Q1 2026 to 101.5 in Q4 2026. "
                "Higher ad spend directly drove the Q4 revenue jump. "
                "Profits jumped by 300% to hit 500."
            )
            caption = st.text_area("Chart caption / summary", value=default_caption, height=130)

    # Guarantee a valid figure dict even if user hasn't uploaded JSON yet
    if fig_dict is None:
        fallback_x = selected_x_col or df.columns[0]
        fallback_y = selected_y_col or (df.columns[1] if len(df.columns) > 1 else df.columns[0])
        fig_dict = build_quick_chart(df, fallback_x, fallback_y, "Bar", simulate_truncated_axis=True)

    fig_dict = _decode_plotly_bdata(fig_dict)

    # --- Execute All 3 Audit Layers ---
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

    # --- Top KPI Bar ---
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Trust Score", f"{trust_summary.score} / 100")
    k2.metric("Trust Label", trust_summary.label)
    k3.metric("Critical (-20)", trust_summary.critical_count)
    k4.metric("Warnings (-8)", trust_summary.warning_count)
    k5.metric("Passed", trust_summary.pass_count)

    if data_module_connected:
        st.caption("✅ All 3 audit layers active: Layer 1 (Data Integrity), Layer 2 (Visual Design), Layer 3 (Narrative).")
    else:
        st.caption("ℹ️ `src/data_audit.py` (Person A) not merged yet — Layer 2 & Layer 3 active, Data layer showing placeholder.")

    # --- Side-by-Side Original vs. Auto-Repaired Chart ---
    st.subheader("Original vs. Auto-Repaired Chart")
    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("**Original Chart**")
        _render_plotly(go.Figure(fig_dict))
    with right_col:
        st.markdown("**Auto-Repaired Chart**")
        _render_plotly(go.Figure(repaired_fig_dict))

    # --- Color-Coded Provenance Overlay ---
    st.subheader("Caption Provenance Overlay")
    render_provenance_overlay(narrative_result.get("highlights", []))

    # --- Grouped Findings Table ---
    st.subheader("Audit Findings by Layer")
    render_findings_by_layer(all_findings)

    with st.expander(f"Preview Active Dataset ({len(df):,} rows × {len(df.columns)} cols)"):
        _render_dataframe(df.head(25), hide_index=False)


if __name__ == "__main__":
    main()