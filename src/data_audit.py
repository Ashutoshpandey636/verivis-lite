"""Layer 1: Deterministic Data & Statistical Integrity Auditor (Person A).

Audits raw vs. plotted business tables using DuckDB, Pandas, and SciPy:
1. DATA_NULL_DROP: Silent missing-value or row exclusions (>5% / >=15%).
2. DATA_CHERRY_PICKED_WINDOW: Selective date-range filtering that flips or exaggerates trends.
3. DATA_AGGREGATION_SKEW: Mean plotted on heavily skewed metrics where median diverges.
4. DATA_SIMPSONS_PARADOX: Aggregate trend reverses inside major categorical segments.
"""

from __future__ import annotations

from typing import Any, Sequence

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from src.schema import Finding, calculate_trust_score, serialize_findings


def check_null_and_row_drops(
    raw_df: pd.DataFrame,
    plotted_df: pd.DataFrame,
    y_col: str,
) -> Finding:
    """Detect undisclosed row or null drops between raw data and plotted data."""
    raw_rows = len(raw_df)
    plotted_rows = len(plotted_df)
    raw_nulls = int(raw_df[y_col].isna().sum()) if y_col in raw_df.columns else 0

    if raw_rows == 0:
        return Finding(
            layer="data",
            rule_id="DATA_NULL_DROP",
            severity="warning",
            title="Empty Raw Dataset",
            explanation="Raw dataset has 0 rows, so row-drop integrity cannot be verified.",
            evidence={"raw_rows": 0, "plotted_rows": plotted_rows},
        )

    dropped_rows = max(0, raw_rows - plotted_rows)
    drop_pct = round((dropped_rows / raw_rows) * 100.0, 2)

    if drop_pct >= 15.0:
        severity = "critical"
        title = "Large Undisclosed Row/Null Drop Detected"
        explanation = (
            f"{drop_pct}% of rows ({dropped_rows:,} of {raw_rows:,}) were excluded from the plotted view "
            f"(including {raw_nulls:,} nulls in '{y_col}') without disclosure."
        )
    elif drop_pct >= 5.0:
        severity = "warning"
        title = "Moderate Row/Null Drop Detected"
        explanation = (
            f"{drop_pct}% of rows ({dropped_rows:,} of {raw_rows:,}) were dropped before plotting. "
            "Add a footnote or filter disclosure so readers know data was excluded."
        )
    else:
        severity = "pass"
        title = "Row Coverage Verified"
        explanation = f"Plotted data retains {100.0 - drop_pct:.1f}% of raw rows ({plotted_rows:,} of {raw_rows:,})."

    return Finding(
        layer="data",
        rule_id="DATA_NULL_DROP",
        severity=severity,
        title=title,
        explanation=explanation,
        evidence={
            "raw_rows": raw_rows,
            "plotted_rows": plotted_rows,
            "dropped_rows": dropped_rows,
            "drop_pct": drop_pct,
            "raw_y_nulls": raw_nulls,
        },
    )


def _linear_slope(df: pd.DataFrame, date_col: str, y_col: str) -> tuple[float, float]:
    """Compute monthly-aggregated linear slope using DuckDB + NumPy."""
    temp = df[[date_col, y_col]].dropna().copy()
    temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
    temp[y_col] = pd.to_numeric(temp[y_col], errors="coerce")
    temp = temp.dropna()
    if len(temp) < 2:
        return 0.0, 0.0

    con = duckdb.connect()
    con.register("tbl", temp)
    monthly = con.execute(
        f'SELECT DATE_TRUNC(\'month\', "{date_col}") AS m, SUM("{y_col}") AS val '
        'FROM tbl GROUP BY 1 ORDER BY 1'
    ).fetchdf()
    con.close()

    if len(monthly) < 2:
        return 0.0, 0.0

    x = np.arange(len(monthly), dtype=float)
    y = monthly["val"].to_numpy(dtype=float)
    slope = float(np.polyfit(x, y, 1)[0])
    span_days = float((temp[date_col].max() - temp[date_col].min()).days)
    return slope, span_days


def check_cherry_picked_window(
    raw_df: pd.DataFrame,
    plotted_df: pd.DataFrame,
    date_col: str | None,
    y_col: str,
) -> Finding:
    """Detect selective date-range filtering that reverses or exaggerates the overall trend."""
    if not date_col or date_col not in raw_df.columns or date_col not in plotted_df.columns:
        return Finding(
            layer="data",
            rule_id="DATA_CHERRY_PICKED_WINDOW",
            severity="pass",
            title="Time-Window Check Skipped",
            explanation="No date column was provided for temporal cherry-picking analysis.",
            evidence={"date_col": date_col},
        )

    full_slope, full_days = _linear_slope(raw_df, date_col, y_col)
    plot_slope, plot_days = _linear_slope(plotted_df, date_col, y_col)
    coverage_pct = round((plot_days / full_days) * 100.0, 1) if full_days > 0 else 100.0

    direction_flipped = (full_slope * plot_slope) < 0
    exaggerated = abs(full_slope) > 1e-9 and (abs(plot_slope) / abs(full_slope)) > 2.0

    if coverage_pct < 50.0 and (direction_flipped or exaggerated):
        reason = "reverses the full-timeline trend direction" if direction_flipped else "exaggerates the trend by more than 2x"
        return Finding(
            layer="data",
            rule_id="DATA_CHERRY_PICKED_WINDOW",
            severity="critical",
            title="Cherry-Picked Date Window Detected",
            explanation=(
                f"The chart covers only {coverage_pct}% of the available timeline and {reason} "
                f"(plotted slope: {plot_slope:.2f} vs. full slope: {full_slope:.2f})."
            ),
            evidence={
                "coverage_pct": coverage_pct,
                "plotted_slope": round(plot_slope, 3),
                "full_slope": round(full_slope, 3),
                "direction_flipped": direction_flipped,
            },
        )

    return Finding(
        layer="data",
        rule_id="DATA_CHERRY_PICKED_WINDOW",
        severity="pass",
        title="Time Window Representative",
        explanation=f"Plotted time span covers {coverage_pct}% of the full dataset without distorting the overall trend.",
        evidence={
            "coverage_pct": coverage_pct,
            "plotted_slope": round(plot_slope, 3),
            "full_slope": round(full_slope, 3),
        },
    )


def check_aggregation_skew(
    plotted_df: pd.DataFrame,
    y_col: str,
    agg_used: str = "mean",
) -> Finding:
    """Flag mean aggregation on heavily skewed numeric distributions."""
    if agg_used.lower() != "mean" or y_col not in plotted_df.columns:
        return Finding(
            layer="data",
            rule_id="DATA_AGGREGATION_SKEW",
            severity="pass",
            title="Aggregation Choice Appropriate",
            explanation=f"Aggregation '{agg_used}' is not affected by mean-skew distortion.",
            evidence={"agg_used": agg_used},
        )

    series = pd.to_numeric(plotted_df[y_col], errors="coerce").dropna()
    if len(series) < 10:
        return Finding(
            layer="data",
            rule_id="DATA_AGGREGATION_SKEW",
            severity="pass",
            title="Insufficient Rows for Skew Test",
            explanation="Fewer than 10 numeric values available to evaluate distribution skew.",
            evidence={"n": len(series)},
        )

    skew_val = float(stats.skew(series))
    mean_val = float(series.mean())
    median_val = float(series.median())
    div_pct = abs(mean_val - median_val) / abs(median_val) * 100.0 if abs(median_val) > 1e-9 else 0.0

    if abs(skew_val) > 1.5 and div_pct > 25.0:
        return Finding(
            layer="data",
            rule_id="DATA_AGGREGATION_SKEW",
            severity="warning",
            title="Misleading Mean on Skewed Metric",
            explanation=(
                f"'{y_col}' is heavily skewed (skew={skew_val:.2f}), causing the mean ({mean_val:.2f}) "
                f"to diverge from the median ({median_val:.2f}) by {div_pct:.1f}%. Consider plotting the median."
            ),
            evidence={
                "skewness": round(skew_val, 3),
                "mean": round(mean_val, 3),
                "median": round(median_val, 3),
                "divergence_pct": round(div_pct, 1),
            },
        )

    return Finding(
        layer="data",
        rule_id="DATA_AGGREGATION_SKEW",
        severity="pass",
        title="Distribution Skew Within Safe Bounds",
        explanation=f"Mean ({mean_val:.2f}) and median ({median_val:.2f}) align reasonably (skew={skew_val:.2f}).",
        evidence={"skewness": round(skew_val, 3), "mean": round(mean_val, 3), "median": round(median_val, 3)},
    )


def check_simpsons_paradox(
    plotted_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    group_cols: Sequence[str] | None = None,
) -> Finding:
    """Check whether the overall x-y correlation reverses inside major categorical subgroups."""
    if x_col not in plotted_df.columns or y_col not in plotted_df.columns:
        return Finding(
            layer="data",
            rule_id="DATA_SIMPSONS_PARADOX",
            severity="pass",
            title="Simpson's Paradox Check Skipped",
            explanation="Required x/y columns were not found for subgroup reversal analysis.",
            evidence={},
        )

    x_num = pd.to_numeric(plotted_df[x_col], errors="coerce")
    y_num = pd.to_numeric(plotted_df[y_col], errors="coerce")
    valid = plotted_df.loc[x_num.notna() & y_num.notna()].copy()
    valid["_x"] = x_num[valid.index]
    valid["_y"] = y_num[valid.index]

    if len(valid) < 40 or valid["_x"].nunique() < 3 or valid["_y"].nunique() < 3:
        return Finding(
            layer="data",
            rule_id="DATA_SIMPSONS_PARADOX",
            severity="pass",
            title="Simpson's Paradox Not Applicable",
            explanation="Both x and y must be numeric with sufficient variance to test correlation reversal.",
            evidence={"valid_rows": len(valid)},
        )

    overall_corr = float(valid["_x"].corr(valid["_y"]))
    if np.isnan(overall_corr) or abs(overall_corr) < 0.05:
        return Finding(
            layer="data",
            rule_id="DATA_SIMPSONS_PARADOX",
            severity="pass",
            title="No Strong Aggregate Trend to Reverse",
            explanation=f"Overall correlation between '{x_col}' and '{y_col}' is near zero ({overall_corr:.3f}).",
            evidence={"overall_corr": round(overall_corr, 3)},
        )

    candidates = list(group_cols) if group_cols else [
        c for c in valid.columns
        if c not in (x_col, y_col, "_x", "_y") and 2 <= valid[c].nunique() <= 10
    ]

    for col in candidates:
        if col not in valid.columns:
            continue
        subgroup_corrs: dict[str, float] = {}
        for grp, sub in valid.groupby(col):
            if len(sub) >= 20 and sub["_x"].nunique() > 1 and sub["_y"].nunique() > 1:
                r = float(sub["_x"].corr(sub["_y"]))
                if not np.isnan(r):
                    subgroup_corrs[str(grp)] = round(r, 3)

        if len(subgroup_corrs) >= 2:
            reversed_groups = [g for g, r in subgroup_corrs.items() if (r * overall_corr) < 0]
            reversal_ratio = len(reversed_groups) / len(subgroup_corrs)
            if reversal_ratio >= 0.7:
                return Finding(
                    layer="data",
                    rule_id="DATA_SIMPSONS_PARADOX",
                    severity="critical",
                    title=f"Simpson's Paradox Detected in '{col}'",
                    explanation=(
                        f"Overall correlation between '{x_col}' and '{y_col}' is {overall_corr:+.2f}, "
                        f"but reverses sign in {len(reversed_groups)} of {len(subgroup_corrs)} '{col}' subgroups."
                    ),
                    evidence={
                        "group_col": col,
                        "overall_corr": round(overall_corr, 3),
                        "subgroup_corrs": subgroup_corrs,
                    },
                )

    return Finding(
        layer="data",
        rule_id="DATA_SIMPSONS_PARADOX",
        severity="pass",
        title="No Subgroup Trend Reversal Detected",
        explanation=f"The aggregate relationship ({overall_corr:+.2f}) holds consistently across tested subgroups.",
        evidence={"overall_corr": round(overall_corr, 3), "checked_groups": candidates[:5]},
    )


def run_data_audit(
    raw_df: pd.DataFrame,
    plotted_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    date_col: str | None = None,
    group_cols: Sequence[str] | None = None,
    agg_used: str = "mean",
) -> list[dict[str, Any]]:
    """Run all 4 data-integrity checks and return canonical Finding dicts."""
    findings = [
        check_null_and_row_drops(raw_df, plotted_df, y_col),
        check_cherry_picked_window(raw_df, plotted_df, date_col, y_col),
        check_aggregation_skew(plotted_df, y_col, agg_used=agg_used),
        check_simpsons_paradox(plotted_df, x_col, y_col, group_cols=group_cols),
    ]
    return serialize_findings(findings)


if __name__ == "__main__":
    df_raw = pd.read_csv("data/samples/supply_chain_sample.csv")
    # Simulate a misleading view: drop 25% of rows + cherry-pick a short window
    df_plot = df_raw.sample(frac=0.75, random_state=7)
    results = run_data_audit(
        raw_df=df_raw,
        plotted_df=df_plot,
        x_col="Order Item Discount Rate",
        y_col="Sales",
        date_col="order date (DateOrders)",
        group_cols=["Market", "Customer Segment", "Shipping Mode"],
        agg_used="mean",
    )
    summary = calculate_trust_score(results)
    print(f"Trust Score: {summary.score}/100 ({summary.label})")
    for f in results:
        print(f"[{f['severity'].upper():8}] {f['rule_id']}: {f['title']} -> {f['explanation']}")