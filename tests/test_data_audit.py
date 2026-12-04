"""Automated unit tests for Layer 1: src/data_audit.py (Person A).

Tests all 4 rules on both CLEAN (expected: pass) and FLAWED (expected: warning/critical) cases.
"""

import numpy as np
import pandas as pd

from src.data_audit import (
    check_aggregation_skew,
    check_cherry_picked_window,
    check_null_and_row_drops,
    check_simpsons_paradox,
)


def run_all_tests() -> None:
    results = []

    # --- TC01 & TC02: Silent Null / Row Drop ---
    raw = pd.DataFrame({"sales": [100.0] * 100})
    clean_plot = raw.iloc[:98]   # 2% drop -> PASS
    flawed_plot = raw.iloc[:80]  # 20% drop -> CRITICAL
    f1 = check_null_and_row_drops(raw, clean_plot, "sales")
    f2 = check_null_and_row_drops(raw, flawed_plot, "sales")
    results.append(("TC01", "DATA_NULL_DROP (Clean 2% drop)", "pass", f1.severity))
    results.append(("TC02", "DATA_NULL_DROP (Flawed 20% drop)", "critical", f2.severity))

    # --- TC03 & TC04: Cherry-Picked Date Window ---
    # Full 12-month trend goes DOWN (1000 -> 450), but months 1-4 go UP (1000 -> 1300)
    dates = pd.date_range("2025-01-01", periods=12, freq="MS")
    vals = [1000, 1100, 1200, 1300, 900, 800, 750, 700, 650, 600, 500, 450]
    df_time = pd.DataFrame({"date": dates, "revenue": vals})
    f3 = check_cherry_picked_window(df_time, df_time, "date", "revenue")
    f4 = check_cherry_picked_window(df_time, df_time.iloc[:4], "date", "revenue")
    results.append(("TC03", "DATA_CHERRY_PICKED (Full 12m)", "pass", f3.severity))
    results.append(("TC04", "DATA_CHERRY_PICKED (First 4m flip)", "critical", f4.severity))

    # --- TC05 & TC06: Aggregation Skew (Mean vs Median) ---
    normal_df = pd.DataFrame({"order_val": [95, 100, 105, 98, 102, 101, 99, 103, 97, 100] * 5})
    skewed_df = pd.DataFrame({"order_val": [50.0] * 45 + [5000.0] * 5})  # huge outliers
    f5 = check_aggregation_skew(normal_df, "order_val", agg_used="mean")
    f6 = check_aggregation_skew(skewed_df, "order_val", agg_used="mean")
    results.append(("TC05", "DATA_AGG_SKEW (Symmetric)", "pass", f5.severity))
    results.append(("TC06", "DATA_AGG_SKEW (Heavy right skew)", "warning", f6.severity))

    # --- TC07 & TC08: Simpson's Paradox ---
    rng = np.random.default_rng(42)
    # Clean: positive correlation overall AND in both groups
    x_clean = rng.normal(50, 10, 120)
    df_clean_sp = pd.DataFrame({
        "group": ["A"] * 60 + ["B"] * 60,
        "x": x_clean,
        "y": 2.0 * x_clean + rng.normal(0, 5, 120),
    })
    # Flawed: negative correlation INSIDE Group A and Group B, but POSITIVE overall!
    xa = rng.normal(10, 2, 60)
    ya = -2.0 * xa + 30 + rng.normal(0, 1, 60)
    xb = rng.normal(30, 2, 60)
    yb = -2.0 * xb + 110 + rng.normal(0, 1, 60)
    df_flawed_sp = pd.DataFrame({
        "group": ["A"] * 60 + ["B"] * 60,
        "x": np.concatenate([xa, xb]),
        "y": np.concatenate([ya, yb]),
    })
    f7 = check_simpsons_paradox(df_clean_sp, "x", "y", group_cols=["group"])
    f8 = check_simpsons_paradox(df_flawed_sp, "x", "y", group_cols=["group"])
    results.append(("TC07", "DATA_SIMPSONS (Consistent groups)", "pass", f7.severity))
    results.append(("TC08", "DATA_SIMPSONS (Group reversal)", "critical", f8.severity))

    # Print formatted Test Case Table
    print(f"\n{'ID':<6} {'Test Case':<38} {'Expected':<10} {'Actual':<10} {'Status'}")
    print("-" * 76)
    passed = 0
    for tc_id, desc, exp, act in results:
        ok = exp == act
        passed += int(ok)
        print(f"{tc_id:<6} {desc:<38} {exp:<10} {act:<10} {'PASS' if ok else 'FAIL'}")
    print(f"\nSummary: {passed}/{len(results)} test cases passed.")


if __name__ == "__main__":
    run_all_tests()