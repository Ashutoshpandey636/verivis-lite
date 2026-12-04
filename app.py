"""VeriVis Lite — Streamlit Dashboard (Person B).

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.narrative_audit import run_narrative_audit
from src.schema import Finding, calculate_trust_score, serialize_findings
from src.vis_linter import repair_chart, run_vis_audit

st.set_page_config(
    page_title="VeriVis Lite",
    page_icon="🔍",
    layout="wide",
)


def get_sample_dataframe() -> pd.DataFrame:
    """Return a small sample business dataset for quick testing."""
    return pd.DataFrame(
        {
            "Quarter": ["Q1 2026", "Q2 2026", "Q3 2026", "Q4 2026"],
            "Revenue_M": [92.0, 95.5, 97.0, 101.5],
            "Ad_Spend_M": [12.0, 13.5, 14.0, 15.2],
        }
    )


def build_quick_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    chart_type: str,
    simulate_truncated_axis: bool = True,
) -> dict[str, Any]:
    """Build a Plotly figure dictionary directly from a DataFrame."""
    if chart_type == "Bar":
        fig = px.bar(df, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
        if simulate_truncated_axis and pd.api.types.is_numeric_dtype(df[y_col]):
            y_min = float(df[y_col].min())
            y_max = float(df[y_col].max())
            if y_min > 0:
                fig.update_yaxes(range=[max(0.0, y_min * 0.9), y_max * 1.05])
    elif chart_type == "Line":
        fig = px.line(df, x=x_col, y=y_col, markers=True, title=f"{y_col} over {x_col}")
    else:
        fig = px.scatter(df, x=x_col, y=y_col, title=f"{y_col} vs {x_col}")

    fig.update_layout(margin=dict(l=40, r=20, t=50, b=40))
    return fig.to_dict()


def run_data_audit_safe(df: pd.DataFrame) -> tuple[list[dict[str, Any]], bool]:
    """Safely call Person A's src.data_audit module if present; otherwise return a stub."""
    try:
        from src import data_audit  # Owned by Person A

        if hasattr(data_audit, "run_data_audit"):
            raw_findings = data_audit.run_data_audit(df)
            return serialize_findings(raw_findings), True
    except ImportError:
        pass
    except Exception as exc:
        fallback = [
            Finding(
                layer="data",
                rule_id="DATA_AUDIT_IMPORT_ERROR",
                severity="warning",
                title="Data audit module raised an error",
                explanation=f"Could not execute src.data_audit.run_data_audit: {exc}",
                evidence={"error": str(exc)},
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
                "src/data_audit.py is not merged yet. Once Person A adds "
                "run_data_audit(df), data-layer checks will appear here automatically."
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
    """Render sentence-level green/amber/red provenance highlights for the caption."""
    style_map = {
        "verified": ("#dcfce7", "#166534", "#86efac", "Verified"),
        "caveat": ("#fef3c7", "#92400e", "#fcd34d", "Needs Caveat"),
        "contradicted": ("#fee2e2", "#991b1b", "#fca5a5", "Contradicted / Unsupported"),
    }

    if not highlights:
        st.info("No caption text to highlight.")
        return

    st.caption("Legend: 🟢 Verified | 🟡 Needs Caveat | 🔴 Contradicted / Unsupported")
    for item in highlights:
        status = item.get("status", "caveat")
        bg, fg, border, badge = style_map.get(status, style_map["caveat"])
        sentence_text = item.get("sentence") or item.get("text", "")
        safe_text = html.escape(sentence_text)
        safe_reason = html.escape(item.get("reason", ""))
        st.markdown(
            f"""
            <div style="
                background-color: {bg};
                color: {fg};
                border-left: 4px solid {border};
                padding: 10px 14px;
                border-radius: 6px;
                margin-bottom: 8px;
                line-height: 1.5;
            ">
                <strong>[{badge}]</strong> {safe_text}
                <div style="font-size: 0.85em; opacity: 0.85; margin-top: 4px;">
                    {safe_reason}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_findings_by_layer(findings: list[dict[str, Any]]) -> None:
    """Display findings grouped by audit layer (data, visual, narrative)."""
    severity_badges = {
        "critical": "🔴 CRITICAL",
        "warning": "🟡 WARNING",
        "pass": "🟢 PASS",
    }

    tabs = st.tabs(["All Findings", "Data Layer", "Visual Layer", "Narrative Layer"])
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
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            with st.expander("Inspect raw evidence JSON"):
                st.json(subset)


def main() -> None:
    st.title("VeriVis Lite")
    st.caption("Visual, statistical, and narrative chart misinformation auditor")

    # --- Sidebar Inputs ---
    with st.sidebar:
        st.header("1. Upload Dataset (CSV)")
        csv_file = st.file_uploader("Upload CSV", type=["csv"])
        if csv_file is not None:
            df = pd.read_csv(csv_file)
            st.success(f"Loaded `{csv_file.name}` ({len(df)} rows × {len(df.columns)} cols)")
        else:
            df = get_sample_dataframe()
            st.info("Using built-in sample dataset (Quarterly Revenue).")

        st.header("2. Chart Input")
        chart_mode = st.radio(
            "Choose chart source",
            ["Quick Chart Builder (Fallback)", "Upload Plotly JSON"],
            index=0,
        )

        columns = list(df.columns)
        numeric_cols = list(df.select_dtypes(include="number").columns) or columns
        selected_y_col: str | None = numeric_cols[0] if numeric_cols else None

        fig_dict: dict[str, Any] | None = None
        if chart_mode == "Upload Plotly JSON":
            json_file = st.file_uploader("Upload Plotly figure JSON", type=["json"])
            if json_file is not None:
                try:
                    fig_dict = json.load(json_file)
                    st.success(f"Loaded `{json_file.name}`")
                except json.JSONDecodeError as exc:
                    st.error(f"Invalid JSON file: {exc}")
            else:
                st.info("Upload a `.json` file or switch to Quick Chart Builder.")
            if numeric_cols:
                selected_y_col = st.selectbox("Target numeric column (for caption check)", numeric_cols, index=0)
        else:
            x_col = st.selectbox("X-axis column", columns, index=0)
            y_default = columns.index(numeric_cols[0]) if numeric_cols[0] in columns else 0
            selected_y_col = st.selectbox("Y-axis column", columns, index=y_default)
            chart_type = st.selectbox("Chart type", ["Bar", "Line", "Scatter"], index=0)
            truncate_demo = st.checkbox(
                "Simulate truncated Y-axis (Bar chart)",
                value=True,
                help="Useful for testing the Original vs. Repaired view.",
            )
            fig_dict = build_quick_chart(df, x_col, selected_y_col, chart_type, truncate_demo)

        st.header("3. Written Caption")
        default_caption = (
            "Revenue grew from 92 in Q1 2026 to 101.5 in Q4 2026. "
            "Higher ad spend directly drove the Q4 revenue jump. "
            "Profits jumped by 300% to hit 500."
        )
        caption = st.text_area("Chart caption / summary", value=default_caption, height=130)

    # Fallback chart if user selected JSON mode without uploading a file yet
    if fig_dict is None:
        fig_dict = build_quick_chart(
            df,
            df.columns[0],
            df.columns[1] if len(df.columns) > 1 else df.columns[0],
            "Bar",
            simulate_truncated_axis=True,
        )

    # --- Run 3 Audit Layers ---
    data_findings, data_module_connected = run_data_audit_safe(df)
    vis_findings = run_vis_audit(fig_dict)
    repaired_fig_dict = repair_chart(fig_dict)
    narrative_result = run_narrative_audit(caption, df, y_col=selected_y_col)
    narrative_findings = narrative_result.get("findings", [])

    all_findings = data_findings + vis_findings + narrative_findings
    trust_summary = calculate_trust_score(all_findings)

    # --- Top Metric Row ---
    col_score, col_crit, col_warn, col_pass = st.columns(4)
    col_score.metric("Trust Score", f"{trust_summary.score} / 100", trust_summary.label)
    col_crit.metric("Critical Issues (-20)", trust_summary.critical_count)
    col_warn.metric("Warnings (-8)", trust_summary.warning_count)
    col_pass.metric("Checks Passed", trust_summary.pass_count)

    if not data_module_connected:
        st.caption("ℹ️ `src/data_audit.py` (Person A) not merged yet — showing placeholder for the Data layer.")

    # --- Side-by-Side Original vs. Repaired Charts ---
    st.subheader("Original vs. Auto-Repaired Chart")
    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("**Original Chart**")
        st.plotly_chart(go.Figure(fig_dict), use_container_width=True)
    with right_col:
        st.markdown("**Auto-Repaired Chart**")
        st.plotly_chart(go.Figure(repaired_fig_dict), use_container_width=True)

    # --- Caption Provenance Overlay ---
    st.subheader("Caption Provenance Overlay")
    render_provenance_overlay(narrative_result.get("highlights", []))

    # --- Findings Table Grouped by Layer ---
    st.subheader("Audit Findings by Layer")
    render_findings_by_layer(all_findings)

    with st.expander("Preview Active Dataset"):
        st.dataframe(df.head(20), use_container_width=True)


if __name__ == "__main__":
    main()