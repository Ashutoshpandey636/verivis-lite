"""Visual integrity linter and chart auto-repair (Person B — Layer 2).

Deterministic Plotly JSON checks:
- VIS_TRUNCATED_BAR: Bar chart value axis does not start at zero.
- VIS_INVERTED_AXIS: Any x/y axis has autorange='reversed' or range[0] > range[1].
- VIS_DUAL_AXIS_DISTORTION: Dual y-axes (yaxis + yaxis2) with mismatched/arbitrary scales.
- VIS_UNEVEN_BINS: Histogram or bar chart using non-uniform bin widths or intervals.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from src.schema import Finding, serialize_findings

AXIS_KEY_PATTERN = re.compile(r"^[xy]axis\d*$")
INTERVAL_LABEL_PATTERN = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(-?\d+(?:\.\d+)?)\s*$",
    re.IGNORECASE,
)


def _as_list(value: Any) -> list[Any]:
    """Safely convert lists, tuples, or NumPy arrays into a Python list without truthiness checks."""
    if value is None or isinstance(value, (str, bytes, dict)):
        return []
    try:
        return list(value)
    except TypeError:
        return []


def _to_float(value: Any) -> float | None:
    """Safely convert a value to float, returning None if not numeric."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_numeric_range(axis_cfg: dict[str, Any]) -> tuple[float, float] | None:
    """Extract a 2-element numeric (start, end) range from an axis config."""
    raw_range = _as_list(axis_cfg.get("range"))
    if len(raw_range) != 2:
        return None
    r0 = _to_float(raw_range[0])
    r1 = _to_float(raw_range[1])
    if r0 is None or r1 is None:
        return None
    return (r0, r1)


def _axis_layout_key(axis_ref: str | None, default_prefix: str) -> str:
    """Map trace axis reference ('y', 'y2', 'x2') to layout key ('yaxis', 'yaxis2', 'xaxis2')."""
    if not axis_ref or axis_ref in ("x", "y"):
        return f"{default_prefix}axis"
    if axis_ref.startswith(("x", "y")) and axis_ref[1:].isdigit():
        return f"{axis_ref[0]}axis{axis_ref[1:]}"
    return f"{default_prefix}axis"


def _check_truncated_bar(fig_dict: dict[str, Any]) -> Finding:
    """VIS_TRUNCATED_BAR: Bar chart where value axis range does not start at 0."""
    traces = _as_list(fig_dict.get("data"))
    layout = fig_dict.get("layout") if isinstance(fig_dict.get("layout"), dict) else {}
    bar_traces = [t for t in traces if isinstance(t, dict) and str(t.get("type", "")).lower() == "bar"]

    if not bar_traces:
        return Finding(
            layer="visual",
            rule_id="VIS_TRUNCATED_BAR",
            severity="pass",
            title="No truncated bar axis detected",
            explanation="No bar chart traces with truncated baselines were found.",
            evidence={"bar_trace_count": 0},
        )

    truncated_axes: list[dict[str, Any]] = []
    checked_axes: set[str] = set()

    for trace in bar_traces:
        is_horizontal = str(trace.get("orientation", "v")).lower() == "h"
        axis_ref = trace.get("xaxis") if is_horizontal else trace.get("yaxis")
        layout_key = _axis_layout_key(axis_ref, "x" if is_horizontal else "y")

        if layout_key in checked_axes:
            continue
        checked_axes.add(layout_key)

        axis_cfg = layout.get(layout_key) if isinstance(layout.get(layout_key), dict) else {}
        parsed_range = _parse_numeric_range(axis_cfg)
        if parsed_range is None:
            continue

        r0, r1 = parsed_range
        low, high = min(r0, r1), max(r0, r1)
        if low > 0 or high < 0:
            truncated_axes.append(
                {
                    "axis": layout_key,
                    "range": [r0, r1],
                    "orientation": "horizontal" if is_horizontal else "vertical",
                }
            )

    if truncated_axes:
        first = truncated_axes[0]
        return Finding(
            layer="visual",
            rule_id="VIS_TRUNCATED_BAR",
            severity="critical",
            title="Truncated bar chart axis",
            explanation=(
                f"Bar chart {first['axis']} range {first['range']} does not start at 0, "
                "which visually exaggerates differences between bar heights."
            ),
            evidence={"truncated_axes": truncated_axes},
        )

    return Finding(
        layer="visual",
        rule_id="VIS_TRUNCATED_BAR",
        severity="pass",
        title="Bar chart baseline starts at zero",
        explanation="All bar chart value axes include zero as their baseline.",
        evidence={"checked_axes": sorted(checked_axes)},
    )


def _check_inverted_axis(fig_dict: dict[str, Any]) -> Finding:
    """VIS_INVERTED_AXIS: Any xaxis/yaxis with autorange='reversed' or range[0] > range[1]."""
    layout = fig_dict.get("layout") if isinstance(fig_dict.get("layout"), dict) else {}
    inverted_axes: list[dict[str, Any]] = []

    for key, cfg in layout.items():
        if not AXIS_KEY_PATTERN.match(str(key)) or not isinstance(cfg, dict):
            continue

        autorange = cfg.get("autorange")
        is_reversed_auto = isinstance(autorange, str) and autorange.lower() == "reversed"

        parsed_range = _parse_numeric_range(cfg)
        is_reversed_range = parsed_range is not None and parsed_range[0] > parsed_range[1]

        if is_reversed_auto or is_reversed_range:
            inverted_axes.append(
                {
                    "axis": key,
                    "autorange": autorange,
                    "range": list(parsed_range) if parsed_range else _as_list(cfg.get("range")),
                }
            )

    if inverted_axes:
        axis_names = ", ".join(item["axis"] for item in inverted_axes)
        return Finding(
            layer="visual",
            rule_id="VIS_INVERTED_AXIS",
            severity="critical",
            title="Inverted chart axis detected",
            explanation=(
                f"Axis ({axis_names}) is reversed (autorange='reversed' or range[0] > range[1]), "
                "which flips upward and downward trends visually."
            ),
            evidence={"inverted_axes": inverted_axes},
        )

    return Finding(
        layer="visual",
        rule_id="VIS_INVERTED_AXIS",
        severity="pass",
        title="Axis orientation is standard",
        explanation="All x and y axes follow standard ascending orientation.",
        evidence={},
    )


def _trace_numeric_bounds(traces: list[dict[str, Any]], axis_ref: str) -> tuple[float, float] | None:
    """Compute min/max numeric y-values for traces assigned to a given y-axis."""
    vals: list[float] = []
    for trace in traces:
        if not isinstance(trace, dict):
            continue
        t_axis = trace.get("yaxis") or "y"
        if t_axis != axis_ref:
            continue
        for raw_val in _as_list(trace.get("y")):
            num = _to_float(raw_val)
            if num is not None:
                vals.append(num)
    if not vals:
        return None
    return (min(vals), max(vals))


def _check_dual_axis_distortion(fig_dict: dict[str, Any]) -> Finding:
    """VIS_DUAL_AXIS_DISTORTION: Dual y-axes with mismatched or arbitrary scales."""
    traces = _as_list(fig_dict.get("data"))
    layout = fig_dict.get("layout") if isinstance(fig_dict.get("layout"), dict) else {}

    has_y2_layout = isinstance(layout.get("yaxis2"), dict)
    has_y2_trace = any(isinstance(trace, dict) and trace.get("yaxis") == "y2" for trace in traces)

    if not (has_y2_layout or has_y2_trace):
        return Finding(
            layer="visual",
            rule_id="VIS_DUAL_AXIS_DISTORTION",
            severity="pass",
            title="Single y-axis layout",
            explanation="Chart uses a single y-axis without dual-axis scaling ambiguity.",
            evidence={"dual_axis": False},
        )

    y1_cfg = layout.get("yaxis") if isinstance(layout.get("yaxis"), dict) else {}
    y2_cfg = layout.get("yaxis2") if isinstance(layout.get("yaxis2"), dict) else {}

    if y2_cfg.get("matches") == "y" or y2_cfg.get("scaleanchor") == "y":
        return Finding(
            layer="visual",
            rule_id="VIS_DUAL_AXIS_DISTORTION",
            severity="pass",
            title="Synchronized dual y-axes",
            explanation="Secondary y-axis is explicitly locked to the primary y-axis scale.",
            evidence={"dual_axis": True, "synchronized": True},
        )

    y1_range = _parse_numeric_range(y1_cfg) or _trace_numeric_bounds(traces, "y")
    y2_range = _parse_numeric_range(y2_cfg) or _trace_numeric_bounds(traces, "y2")

    explicit_y1 = _parse_numeric_range(y1_cfg) is not None
    explicit_y2 = _parse_numeric_range(y2_cfg) is not None

    if y1_range and y2_range:
        span1 = abs(y1_range[1] - y1_range[0])
        span2 = abs(y2_range[1] - y2_range[0])
        ratio = max(span1, span2) / max(min(span1, span2), 1e-9)
        baseline_mismatch = (min(y1_range) == 0) != (min(y2_range) == 0)

        severity = "critical" if (explicit_y1 or explicit_y2) and (ratio >= 2.0 or baseline_mismatch) else "warning"
        return Finding(
            layer="visual",
            rule_id="VIS_DUAL_AXIS_DISTORTION",
            severity=severity,
            title="Dual y-axis scale mismatch",
            explanation=(
                f"Dual y-axes compare yaxis {list(y1_range)} against yaxis2 {list(y2_range)} "
                f"(scale span ratio {ratio:.2f}x), which can fabricate false crossovers or correlations."
            ),
            evidence={
                "yaxis_range": list(y1_range),
                "yaxis2_range": list(y2_range),
                "span_ratio": round(ratio, 3),
                "baseline_mismatch": baseline_mismatch,
            },
        )

    return Finding(
        layer="visual",
        rule_id="VIS_DUAL_AXIS_DISTORTION",
        severity="warning",
        title="Dual y-axis chart requires scale caution",
        explanation=(
            "Chart uses both yaxis and yaxis2 without synchronized scales; "
            "independent axes can visually exaggerate or invert relative trends."
        ),
        evidence={"dual_axis": True, "synchronized": False},
    )


def _extract_interval_widths(labels: list[Any]) -> list[float] | None:
    """Detect interval labels such as ['0-10', '10-20', '20-50'] and return their widths."""
    widths: list[float] = []
    for label in labels:
        if not isinstance(label, str):
            return None
        match = INTERVAL_LABEL_PATTERN.match(label)
        if not match:
            return None
        start = float(match.group(1))
        end = float(match.group(2))
        widths.append(abs(end - start))
    return widths if len(widths) >= 2 else None


def _has_unequal_values(values: list[float], tol: float = 1e-6) -> bool:
    """Return True if positive numeric values are not uniform."""
    if len(values) < 2:
        return False
    ref = values[0]
    return any(abs(v - ref) > max(tol, abs(ref) * 1e-4) for v in values[1:])


def _check_uneven_bins(fig_dict: dict[str, Any]) -> Finding:
    """VIS_UNEVEN_BINS: Histogram or bar chart using non-uniform bin widths or intervals."""
    traces = _as_list(fig_dict.get("data"))
    uneven_details: list[dict[str, Any]] = []

    for idx, trace in enumerate(traces):
        if not isinstance(trace, dict):
            continue
        t_type = str(trace.get("type", "")).lower()
        if t_type not in ("histogram", "bar"):
            continue

        # 1. Explicit unequal bar widths array (list, tuple, or NumPy array)
        widths = _as_list(trace.get("width"))
        if widths:
            num_widths = [w for w in (_to_float(x) for x in widths) if w is not None]
            if len(num_widths) >= 2 and _has_unequal_values(num_widths):
                uneven_details.append(
                    {"trace_index": idx, "reason": "unequal_bar_widths", "widths": num_widths}
                )
                continue

        # 2. Interval-style category labels (e.g., "0-10", "10-50", "50-100")
        x_vals = _as_list(trace.get("x"))
        if len(x_vals) >= 2:
            interval_widths = _extract_interval_widths(x_vals)
            if interval_widths and _has_unequal_values(interval_widths):
                uneven_details.append(
                    {
                        "trace_index": idx,
                        "reason": "unequal_interval_labels",
                        "labels": x_vals,
                        "widths": interval_widths,
                    }
                )
                continue

            # 3. Numeric x-coordinates with irregular spacing on a bar/histogram trace
            num_x = [_to_float(x) for x in x_vals]
            if all(v is not None for v in num_x) and len(num_x) >= 3:
                sorted_x = sorted(float(v) for v in num_x if v is not None)
                diffs = [sorted_x[i + 1] - sorted_x[i] for i in range(len(sorted_x) - 1)]
                positive_diffs = [d for d in diffs if d > 0]
                if len(positive_diffs) >= 2 and _has_unequal_values(positive_diffs):
                    uneven_details.append(
                        {
                            "trace_index": idx,
                            "reason": "non_uniform_numeric_spacing",
                            "spacings": [round(d, 4) for d in positive_diffs],
                        }
                    )
                    continue

        # 4. Histogram with explicit custom xbins/ybins array
        if t_type == "histogram":
            for bin_key in ("xbins", "ybins"):
                bin_cfg = trace.get(bin_key)
                if isinstance(bin_cfg, dict) and len(_as_list(bin_cfg.get("size"))) > 0:
                    uneven_details.append(
                        {"trace_index": idx, "reason": f"custom_{bin_key}_array", "bins": bin_cfg}
                    )

    if uneven_details:
        return Finding(
            layer="visual",
            rule_id="VIS_UNEVEN_BINS",
            severity="warning",
            title="Uneven bin widths or intervals",
            explanation=(
                "Bar or histogram bins span unequal widths/intervals, which can distort "
                "visual area comparisons across categories."
            ),
            evidence={"uneven_bins": uneven_details},
        )

    return Finding(
        layer="visual",
        rule_id="VIS_UNEVEN_BINS",
        severity="pass",
        title="Uniform bin widths",
        explanation="No non-uniform histogram or bar bin widths were detected.",
        evidence={},
    )


def run_vis_audit(fig_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Run all 4 deterministic Plotly JSON visual integrity checks.

    Args:
        fig_dict: Plotly figure represented as a Python dictionary.

    Returns:
        List of serialized Finding dictionaries matching src/schema.py.
    """
    findings = [
        _check_truncated_bar(fig_dict),
        _check_inverted_axis(fig_dict),
        _check_dual_axis_distortion(fig_dict),
        _check_uneven_bins(fig_dict),
    ]
    return serialize_findings(findings)


def _append_annotation(layout: dict[str, Any], text: str) -> None:
    """Append a non-intrusive banner annotation at the top of a Plotly layout."""
    annotations = layout.setdefault("annotations", [])
    if not isinstance(annotations, list):
        annotations = []
        layout["annotations"] = annotations

    annotations.append(
        {
            "text": text,
            "xref": "paper",
            "yref": "paper",
            "x": 0.5,
            "y": 1.08,
            "showarrow": False,
            "font": {"size": 12, "color": "#92400e"},
            "bgcolor": "#fef3c7",
            "bordercolor": "#fcd34d",
            "borderwidth": 1,
            "borderpad": 4,
        }
    )


def repair_chart(fig_dict: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy a Plotly figure dict and auto-repair detected visual issues.

    Repairs applied:
    - Un-reverses any inverted xaxis/yaxis (resets autorange='reversed' and sorts range).
    - Forces bar chart value axes to include 0 (range[0] = 0, rangemode='tozero').
    - Adds a clear normalization/scale caution annotation on dual-axis charts and
      sets rangemode='tozero' on both y-axes.
    - Adds a bin-width caution annotation (and resets custom uneven histogram bins)
      if uneven bins are detected.

    Args:
        fig_dict: Original Plotly figure dictionary.

    Returns:
        A deep-copied and repaired Plotly figure dictionary.
    """
    repaired = copy.deepcopy(fig_dict)
    layout = repaired.setdefault("layout", {})
    traces = _as_list(repaired.get("data"))

    audit_results = run_vis_audit(fig_dict)
    triggered_rules = {
        f["rule_id"] for f in audit_results if f.get("severity") in ("warning", "critical")
    }

    # 1. Fix VIS_INVERTED_AXIS first so ranges are ascending before baseline fixes
    if "VIS_INVERTED_AXIS" in triggered_rules:
        for key, cfg in layout.items():
            if not AXIS_KEY_PATTERN.match(str(key)) or not isinstance(cfg, dict):
                continue
            autorange = cfg.get("autorange")
            if isinstance(autorange, str) and autorange.lower() == "reversed":
                cfg["autorange"] = True
            parsed_range = _parse_numeric_range(cfg)
            if parsed_range and parsed_range[0] > parsed_range[1]:
                cfg["range"] = [parsed_range[1], parsed_range[0]]

    # 2. Fix VIS_TRUNCATED_BAR: force value axis baseline to 0
    if "VIS_TRUNCATED_BAR" in triggered_rules:
        for trace in traces:
            if not isinstance(trace, dict) or str(trace.get("type", "")).lower() != "bar":
                continue
            is_horizontal = str(trace.get("orientation", "v")).lower() == "h"
            axis_ref = trace.get("xaxis") if is_horizontal else trace.get("yaxis")
            layout_key = _axis_layout_key(axis_ref, "x" if is_horizontal else "y")
            axis_cfg = layout.setdefault(layout_key, {})
            axis_cfg["rangemode"] = "tozero"

            parsed_range = _parse_numeric_range(axis_cfg)
            if parsed_range is not None:
                low, high = min(parsed_range), max(parsed_range)
                if low > 0:
                    axis_cfg["range"] = [0.0, high]
                elif high < 0:
                    axis_cfg["range"] = [low, 0.0]

    # 3. Annotate & align baselines for VIS_DUAL_AXIS_DISTORTION
    if "VIS_DUAL_AXIS_DISTORTION" in triggered_rules:
        y1_cfg = layout.setdefault("yaxis", {})
        y2_cfg = layout.setdefault("yaxis2", {})
        y1_cfg["rangemode"] = "tozero"
        y2_cfg["rangemode"] = "tozero"
        _append_annotation(
            layout,
            "Dual-Axis Caution: Independent Y scales — compare trends, not visual intersections.",
        )

    # 4. Annotate / normalize VIS_UNEVEN_BINS
    if "VIS_UNEVEN_BINS" in triggered_rules:
        for trace in traces:
            if isinstance(trace, dict) and str(trace.get("type", "")).lower() == "histogram":
                trace.pop("xbins", None)
                trace.pop("ybins", None)
                trace["autobinx"] = True
                trace["autobiny"] = True
        _append_annotation(
            layout,
            "Bin Width Caution: Categories use unequal intervals — interpret totals carefully.",
        )

    # 5. Label repaired chart title clearly without duplicating suffix
    existing_title = layout.get("title")
    if isinstance(existing_title, dict):
        base_text = existing_title.get("text", "Chart")
        if "(Auto-Repaired)" not in base_text:
            existing_title["text"] = f"{base_text} (Auto-Repaired)"
    elif isinstance(existing_title, str) and existing_title.strip():
        if "(Auto-Repaired)" not in existing_title:
            layout["title"] = f"{existing_title} (Auto-Repaired)"
    else:
        layout["title"] = "Auto-Repaired Chart"

    return repaired


if __name__ == "__main__":
    import json

    flawed_fig = {
        "data": [
            {
                "type": "bar",
                "x": ["Q1 2026", "Q2 2026", "Q3 2026", "Q4 2026"],
                "y": [92.0, 95.5, 97.0, 101.5],
                "name": "Revenue ($M)",
            }
        ],
        "layout": {
            "title": "Quarterly Revenue",
            "yaxis": {
                "title": "Revenue ($M)",
                "range": [105.0, 88.0],  # Both truncated (>0) AND inverted (105 > 88)
                "autorange": "reversed",
            },
        },
    }

    print("=== BEFORE REPAIR ===")
    before_findings = run_vis_audit(flawed_fig)
    print(json.dumps(before_findings, indent=2))

    repaired_fig = repair_chart(flawed_fig)

    print("\n=== AFTER REPAIR ===")
    after_findings = run_vis_audit(repaired_fig)
    print(json.dumps(after_findings, indent=2))

    assert any(f["rule_id"] == "VIS_TRUNCATED_BAR" and f["severity"] == "critical" for f in before_findings)
    assert any(f["rule_id"] == "VIS_INVERTED_AXIS" and f["severity"] == "critical" for f in before_findings)
    assert all(f["severity"] == "pass" for f in after_findings), "Repaired chart should pass all checks!"
    print("\nSUCCESS: Repaired chart passed all Layer 2 checks.")