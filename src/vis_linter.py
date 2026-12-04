"""Visual integrity linter and chart auto-repair (Person B — Day 1 stub).

Full implementation (Days 2-5) will add deterministic Plotly JSON checks for:
- VIS_TRUNCATED_BAR
- VIS_INVERTED_AXIS
- VIS_DUAL_AXIS_DISTORTION
- VIS_UNEVEN_BINS
"""

from __future__ import annotations

import copy
from typing import Any

from src.schema import Finding, serialize_findings


def run_vis_audit(fig_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Run visual integrity checks on a Plotly figure dictionary (Day 1 stub).

    Args:
        fig_dict: Plotly figure represented as a standard Python dict.

    Returns:
        List of serialized Finding dictionaries matching src/schema.py.
    """
    trace_types = [trace.get("type", "unknown") for trace in fig_dict.get("data", [])]

    dummy_findings = [
        Finding(
            layer="visual",
            rule_id="VIS_TRUNCATED_BAR",
            severity="warning",
            title="Baseline check pending (Day 1 stub)",
            explanation=(
                "Placeholder visual finding: bar chart Y-axis baseline checks will "
                "be implemented in Days 2-5."
            ),
            evidence={
                "stub": True,
                "detected_trace_types": trace_types,
            },
        ),
        Finding(
            layer="visual",
            rule_id="VIS_INVERTED_AXIS",
            severity="pass",
            title="Axis orientation check passed (Day 1 stub)",
            explanation="Placeholder pass result confirming axis orientation hook is wired.",
            evidence={"stub": True},
        ),
    ]
    return serialize_findings(dummy_findings)


def repair_chart(fig_dict: dict[str, Any]) -> dict[str, Any]:
    """Return an auto-repaired copy of a Plotly figure dictionary (Day 1 stub).

    Args:
        fig_dict: Original Plotly figure dictionary.

    Returns:
        A deep-copied and repaired Plotly figure dictionary.
    """
    repaired = copy.deepcopy(fig_dict)
    layout = repaired.setdefault("layout", {})

    # Day 1 placeholder repair: enforce a zero baseline on the primary Y-axis
    yaxis = layout.setdefault("yaxis", {})
    yaxis.pop("range", None)
    yaxis["rangemode"] = "tozero"

    # Annotate title so the side-by-side comparison is visually distinct
    existing_title = layout.get("title")
    if isinstance(existing_title, dict):
        base_text = existing_title.get("text", "Chart")
        existing_title["text"] = f"{base_text} (Auto-Repaired)"
    elif isinstance(existing_title, str) and existing_title.strip():
        layout["title"] = f"{existing_title} (Auto-Repaired)"
    else:
        layout["title"] = "Auto-Repaired Chart"

    return repaired
