"""Conference-grade Ablation Study & Qualitative VLM Failure Extractor (Person A).

Evaluates 5 layer configurations on all 60 benchmark cases (0 API calls):
1. Data Layer Only (L1)
2. Visual Layer Only (L2)
3. Narrative Layer Only (L3)
4. Visual + Narrative (L2 + L3 — without Data Provenance)
5. Full VeriVis Lite (L1 + L2 + L3)

Also extracts concrete examples where the Vision-Only LLM was fooled while VeriVis caught the flaw.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from benchmark.run_eval import apply_filter_spec
from src.data_audit import run_data_audit
from src.narrative_audit import run_narrative_audit
from src.vis_linter import run_vis_audit

PLOTS_DIR = Path("benchmark/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_config(cases: list[dict], df_cache: dict, use_l1: bool, use_l2: bool, use_l3: bool) -> dict:
    tp = fp = fn = tn = 0
    for case in cases:
        raw_df = df_cache[case["dataset"]]
        plotted_df = apply_filter_spec(raw_df, case["filter_spec"])
        fig_dict = json.loads(Path(case["chart_path"]).read_text(encoding="utf-8"))

        findings = []
        if use_l1:
            findings.extend(run_data_audit(
                raw_df=raw_df, plotted_df=plotted_df,
                x_col=case["x_col"], y_col=case["y_col"],
                date_col=case.get("date_col"), agg_used=case.get("agg_used", "mean"),
            ))
        if use_l2:
            findings.extend(run_vis_audit(fig_dict))
        if use_l3:
            try:
                nar_out = run_narrative_audit(case["caption"], plotted_df, case["y_col"])
            except TypeError:
                nar_out = run_narrative_audit(case["caption"], plotted_df)
            findings.extend(nar_out.get("findings", []))

        flagged = {f["rule_id"] for f in findings if f["severity"] in ("warning", "critical")}
        expected = set(case["expected_rules"])
        is_flawed = len(expected) > 0
        pred_flawed = len(flagged) > 0
        exact_hit = expected.issubset(flagged) if is_flawed else (not pred_flawed)

        if is_flawed and pred_flawed and exact_hit:
            tp += 1
        elif is_flawed:
            fn += 1
        elif pred_flawed:
            fp += 1
        else:
            tn += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "fpr": round(fpr, 3),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def run_ablation() -> None:
    cases = json.loads(Path("benchmark/cases.json").read_text(encoding="utf-8"))
    df_cache = {c["dataset"]: pd.read_csv(c["dataset"]) for c in cases}

    configs = [
        ("L1 Only (Data)", True, False, False),
        ("L2 Only (Visual)", False, True, False),
        ("L3 Only (Narrative)", False, False, True),
        ("L2 + L3 (No Data)", False, True, True),
        ("Full VeriVis (L1+L2+L3)", True, True, True),
    ]

    ablation_rows = []
    print("\n=== ABLATION STUDY (60-CASE BENCHMARK) ===")
    print(f"{'Configuration':<26} {'Precision':>10} {'Recall':>8} {'F1-Score':>10} {'FPR':>8}")
    print("-" * 66)
    for name, l1, l2, l3 in configs:
        m = evaluate_config(cases, df_cache, l1, l2, l3)
        ablation_rows.append({"config": name, **m})
        print(f"{name:<26} {m['precision']:>10.3f} {m['recall']:>8.3f} {m['f1']:>10.3f} {m['fpr']:>8.3f}")

    Path("benchmark/ablation_results.json").write_text(json.dumps(ablation_rows, indent=2), encoding="utf-8")

    # Plot Ablation F1-Score bar chart
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=200)
    names = [r["config"] for r in ablation_rows]
    f1s = [r["f1"] * 100 for r in ablation_rows]
    colors = ["#64748B", "#64748B", "#64748B", "#0EA5E9", "#10B981"]
    bars = ax.barh(names, f1s, color=colors)
    ax.set_xlabel("F1-Score (%)")
    ax.set_title("Ablation Study: Contribution of Each Auditing Layer (N=60)")
    ax.set_xlim(0, 112)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar in bars:
        w = bar.get_width()
        ax.annotate(f"{w:.1f}%", (w, bar.get_y() + bar.get_height() / 2),
                    ha="left", va="center", fontsize=9, xytext=(4, 0), textcoords="offset points")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "ablation_study.png")
    plt.close(fig)

    # Extract real qualitative examples where Vision-Only LLM got fooled but VeriVis caught it
    vlm_res = json.loads(Path("benchmark/vlm_baseline_results.json").read_text(encoding="utf-8"))
    vv_res = {r["case_id"]: r for r in json.loads(Path("benchmark/verivis_results.json").read_text(encoding="utf-8"))}
    case_map = {c["case_id"]: c for c in cases}

    fooled = []
    for r in vlm_res:
        cid = r["case_id"]
        if r["outcome"] in ("FN", "FP") and vv_res.get(cid, {}).get("outcome") in ("TP", "TN"):
            fooled.append({
                "case_id": cid,
                "category": r["category"],
                "expected_rules": r["expected"],
                "caption": case_map[cid]["caption"],
                "vlm_outcome": r["outcome"],
                "vlm_reason": r["vlm_reason"],
                "verivis_flagged": vv_res[cid]["flagged"],
            })

    Path("benchmark/vlm_failure_examples.json").write_text(json.dumps(fooled, indent=2), encoding="utf-8")
    print(f"\nSaved {len(fooled)} real 'VLM Fooled' case studies -> benchmark/vlm_failure_examples.json")
    print("Top 3 qualitative examples for your slides & paper:")
    for ex in fooled[:3]:
        print(f"  - {ex['case_id']} ({ex['category']}, VLM={ex['vlm_outcome']}): VLM said: \"{ex['vlm_reason'][:110]}...\"")


if __name__ == "__main__":
    run_ablation()