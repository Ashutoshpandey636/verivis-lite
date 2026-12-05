"""Head-to-head statistical evaluation: VeriVis Lite vs. Vision-Only LLM (Person A).

Computes Precision, Recall, F1, FPR, Per-Category Accuracy, and Exact McNemar's Test,
saves benchmark/comparison_summary.json, and generates publication-ready plots.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

PLOTS_DIR = Path("benchmark/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def compute_metrics(records: list[dict]) -> dict:
    tp = sum(1 for r in records if r["outcome"] == "TP")
    fp = sum(1 for r in records if r["outcome"] == "FP")
    fn = sum(1 for r in records if r["outcome"] == "FN")
    tn = sum(1 for r in records if r["outcome"] == "TN")
    total = len(records)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / total if total else 0.0

    df = pd.DataFrame(records)
    cat_acc = {}
    for cat, sub in df.groupby("category"):
        cat_acc[cat] = round(float(sub["outcome"].isin(["TP", "TN"]).mean() * 100.0), 1)

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "category_accuracy_pct": cat_acc,
    }


def run_analysis() -> None:
    vv_list = json.loads(Path("benchmark/verivis_results.json").read_text(encoding="utf-8"))
    vlm_list = json.loads(Path("benchmark/vlm_baseline_results.json").read_text(encoding="utf-8"))

    vv_map = {r["case_id"]: r for r in vv_list}
    vlm_map = {r["case_id"]: r for r in vlm_list}
    common_ids = sorted(set(vv_map) & set(vlm_map))

    vv_aligned = [vv_map[cid] for cid in common_ids]
    vlm_aligned = [vlm_map[cid] for cid in common_ids]

    vv_m = compute_metrics(vv_aligned)
    vlm_m = compute_metrics(vlm_aligned)

    # Exact McNemar's Test on paired correctness
    both_right = both_wrong = vv_only = vlm_only = 0
    for cid in common_ids:
        vv_ok = vv_map[cid]["outcome"] in ("TP", "TN")
        vlm_ok = vlm_map[cid]["outcome"] in ("TP", "TN")
        if vv_ok and vlm_ok:
            both_right += 1
        elif vv_ok and not vlm_ok:
            vv_only += 1
        elif (not vv_ok) and vlm_ok:
            vlm_only += 1
        else:
            both_wrong += 1

    discordant = vv_only + vlm_only
    p_value = float(binomtest(min(vv_only, vlm_only), discordant, 0.5).pvalue) if discordant > 0 else 1.0
    h0_rejected = p_value < 0.05

    summary = {
        "n_cases": len(common_ids),
        "verivis_lite": vv_m,
        "vlm_baseline": vlm_m,
        "mcnemar": {
            "both_correct": both_right,
            "verivis_only_correct_b": vv_only,
            "vlm_only_correct_c": vlm_only,
            "both_wrong": both_wrong,
            "p_value": p_value,
            "h0_rejected_at_0_05": h0_rejected,
        },
    }
    Path("benchmark/comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print crisp console table
    print(f"\n=== HEAD-TO-HEAD EVALUATION (N={len(common_ids)} CASES) ===")
    print(f"{'Metric':<18} {'VeriVis Lite':>14} {'Vision-Only LLM':>18}")
    print("-" * 52)
    for k, label in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-Score"), ("fpr", "False-Pos Rate")]:
        print(f"{label:<18} {vv_m[k]:>14.3f} {vlm_m[k]:>18.3f}")

    print("\nPer-Category Accuracy (%):")
    for cat in ["clean", "visual_flaw", "data_flaw", "narrative_flaw"]:
        print(f"  {cat:<15}  VeriVis={vv_m['category_accuracy_pct'].get(cat, 0):5.1f}%  |  VLM={vlm_m['category_accuracy_pct'].get(cat, 0):5.1f}%")

    print("\n=== EXACT MCNEMAR'S HYPOTHESIS TEST ===")
    print(f"VeriVis right & VLM wrong (b): {vv_only}")
    print(f"VLM right & VeriVis wrong (c): {vlm_only}")
    print(f"Exact p-value                : {p_value:.6g}")
    print(f"Result                       : {'REJECT H0 -> H1 PROVEN (p < 0.05)' if h0_rejected else 'FAIL TO REJECT H0'}")

    # --- Plot 1: Overall Metrics Comparison ---
    plt.rcParams.update({"font.size": 10})
    metrics = ["Precision", "Recall", "F1-Score", "FPR (Lower=Better)"]
    vv_vals = [vv_m["precision"] * 100, vv_m["recall"] * 100, vv_m["f1"] * 100, vv_m["fpr"] * 100]
    vlm_vals = [vlm_m["precision"] * 100, vlm_m["recall"] * 100, vlm_m["f1"] * 100, vlm_m["fpr"] * 100]

    x = np.arange(len(metrics))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    b1 = ax.bar(x - w / 2, vv_vals, w, label="VeriVis Lite (Provenance-Grounded)", color="#0EA5E9")
    b2 = ax.bar(x + w / 2, vlm_vals, w, label="Vision-Only LLM (Gemini 3.5 Flash Lite)", color="#64748B")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("VeriVis Lite vs. Vision-Only LLM (60-Case Benchmark)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 118)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "overall_metrics.png")
    plt.close(fig)

    # --- Plot 2: Per-Category Accuracy ---
    cats = ["clean", "visual_flaw", "data_flaw", "narrative_flaw"]
    cat_labels = ["Clean Charts\n(N=20)", "Visual Flaws\n(N=20)", "Data Flaws\n(N=15)", "Narrative Flaws\n(N=5)"]
    vv_cat = [vv_m["category_accuracy_pct"].get(c, 0) for c in cats]
    vlm_cat = [vlm_m["category_accuracy_pct"].get(c, 0) for c in cats]

    x2 = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    b1 = ax.bar(x2 - w / 2, vv_cat, w, label="VeriVis Lite", color="#10B981")
    b2 = ax.bar(x2 + w / 2, vlm_cat, w, label="Vision-Only LLM", color="#F59E0B")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy Breakdown by Error Category")
    ax.set_xticks(x2)
    ax.set_xticklabels(cat_labels)
    ax.set_ylim(0, 118)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0f}%", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "category_accuracy.png")
    plt.close(fig)
    print("\nSaved charts -> benchmark/plots/overall_metrics.png & category_accuracy.png")


if __name__ == "__main__":
    run_analysis()