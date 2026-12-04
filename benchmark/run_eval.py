"""Automated 60-case evaluation runner for VeriVis Lite (Person A).

Runs all available audit layers across benchmark/cases.json and computes
Precision, Recall, F1-score, and False-Positive Rate (FPR).
"""

import json
from pathlib import Path

import pandas as pd

from src.data_audit import run_data_audit

# Safely import Person B's layers if already merged on this branch
try:
    from src.vis_linter import run_vis_audit
except Exception:
    run_vis_audit = None

try:
    from src.narrative_audit import run_narrative_audit
except Exception:
    run_narrative_audit = None


def apply_filter_spec(raw_df: pd.DataFrame, fspec: dict) -> pd.DataFrame:
    """Reconstruct the exact plotted_df from raw_df using the benchmark filter_spec."""
    ftype = fspec.get("type", "none")
    if ftype == "drop_frac":
        return raw_df.sample(frac=float(fspec["frac"]), random_state=int(fspec.get("seed", 1)))
    if ftype == "head_n":
        return raw_df.iloc[: int(fspec["n"])].copy()
    return raw_df.copy()


def run_evaluation() -> None:
    cases = json.loads(Path("benchmark/cases.json").read_text(encoding="utf-8"))
    df_cache: dict[str, pd.DataFrame] = {}

    tp = fp = fn = tn = 0
    per_case_records = []

    for case in cases:
        dpath = case["dataset"]
        if dpath not in df_cache:
            df_cache[dpath] = pd.read_csv(dpath)
        raw_df = df_cache[dpath]
        plotted_df = apply_filter_spec(raw_df, case["filter_spec"])
        fig_dict = json.loads(Path(case["chart_path"]).read_text(encoding="utf-8"))

        # 1. Run Layer 1 (Data Auditor - Person A)
        findings = run_data_audit(
            raw_df=raw_df,
            plotted_df=plotted_df,
            x_col=case["x_col"],
            y_col=case["y_col"],
            date_col=case.get("date_col"),
            agg_used=case.get("agg_used", "mean"),
        )

        # 2. Run Layer 2 (Visual Linter - Person B) if merged
        if run_vis_audit is not None:
            findings.extend(run_vis_audit(fig_dict))

        # 3. Run Layer 3 (Narrative Auditor - Person B) if merged
        if run_narrative_audit is not None:
            try:
                nar_out = run_narrative_audit(case["caption"], plotted_df, case["y_col"])
            except TypeError:
                nar_out = run_narrative_audit(case["caption"], plotted_df)
            findings.extend(nar_out.get("findings", []))

        flagged_rules = sorted({f["rule_id"] for f in findings if f["severity"] in ("warning", "critical")})
        expected_rules = sorted(case["expected_rules"])

        is_actually_flawed = len(expected_rules) > 0
        # For a fair partial-layer test before Person B merges, check only active layers
        predicted_flawed = len(flagged_rules) > 0
        exact_rule_hit = all(r in flagged_rules for r in expected_rules) if is_actually_flawed else (not predicted_flawed)

        if is_actually_flawed and predicted_flawed and exact_rule_hit:
            tp += 1
            outcome = "TP"
        elif is_actually_flawed and not (predicted_flawed and exact_rule_hit):
            fn += 1
            outcome = "FN"
        elif (not is_actually_flawed) and predicted_flawed:
            fp += 1
            outcome = "FP"
        else:
            tn += 1
            outcome = "TN"

        per_case_records.append({
            "case_id": case["case_id"],
            "category": case["category"],
            "expected": expected_rules,
            "flagged": flagged_rules,
            "outcome": outcome,
        })

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    print("\n=== VERIVIS LITE — 60-CASE BENCHMARK EVALUATION ===")
    print(f"Active Layers: Data=ON | Visual={'ON' if run_vis_audit else 'STUB/OFF'} | Narrative={'ON' if run_narrative_audit else 'STUB/OFF'}")
    print(f"TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"Precision : {precision:.3f}")
    print(f"Recall    : {recall:.3f}")
    print(f"F1-Score  : {f1:.3f}")
    print(f"FPR (Clean false alarms): {fpr:.3f}")

    # Breakdown by category
    print("\nPer-Category Accuracy:")
    rec_df = pd.DataFrame(per_case_records)
    for cat, sub in rec_df.groupby("category"):
        correct = sub["outcome"].isin(["TP", "TN"]).sum()
        print(f"  {cat:<15}: {correct}/{len(sub)} correct")

    # Show any misses on Data or Clean cases so we can inspect/tune immediately
    misses = rec_df[(rec_df["category"].isin(["clean", "data_flaw"])) & (~rec_df["outcome"].isin(["TP", "TN"]))]
    if not misses.empty:
        print("\nClean/Data misses to inspect:")
        for _, row in misses.iterrows():
            print(f"  {row['case_id']} ({row['category']}): expected={row['expected']} | flagged={row['flagged']}")

    Path("benchmark/verivis_results.json").write_text(json.dumps(per_case_records, indent=2), encoding="utf-8")
    print("\nSaved detailed results -> benchmark/verivis_results.json")


if __name__ == "__main__":
    run_evaluation()