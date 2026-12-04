"""Builds the full 60-case Business Analytics Audit Benchmark (Person A).

Distribution:
- 20 Clean cases (CASE_01..CASE_20)
- 20 Visual-Flaw cases (CASE_21..CASE_40): 5 each of 4 visual rules
- 20 Data/Narrative-Flaw cases (CASE_41..CASE_60): 15 data flaws + 5 narrative flaws
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

CHARTS_DIR = Path("benchmark/charts")
SYNTH_DIR = Path("benchmark/extra_data")
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
SYNTH_DIR.mkdir(parents=True, exist_ok=True)


def save_chart(fig, case_id: str) -> str:
    out = CHARTS_DIR / f"{case_id}.json"
    out.write_text(fig.to_json(), encoding="utf-8")
    return str(out).replace("\\", "/")


def add_case(cases, cid, category, dataset, fig, x_col, y_col, date_col, agg, fspec, caption, expected):
    cases.append({
        "case_id": cid,
        "category": category,
        "dataset": dataset,
        "chart_path": save_chart(fig, cid),
        "x_col": x_col,
        "y_col": y_col,
        "date_col": date_col,
        "agg_used": agg,
        "filter_spec": fspec,
        "caption": caption,
        "expected_rules": expected,
    })


def build_all_60_cases() -> None:
    sc_path = "data/samples/supply_chain_sample.csv"
    ret_path = "data/samples/online_retail_sample.csv"
    sc = pd.read_csv(sc_path)
    sc["order_dt"] = pd.to_datetime(sc["order date (DateOrders)"], errors="coerce")
    ret = pd.read_csv(ret_path)
    ret["inv_dt"] = pd.to_datetime(ret["InvoiceDate"], errors="coerce")

    cases = []
    idx = 1

    # =========================================================================
    # PART 1: 20 CLEAN CASES (10 Supply Chain + 10 Online Retail)
    # =========================================================================
    sc_groups = [
        ("Market", "Sales", "sum"),
        ("Customer Segment", "Sales", "sum"),
        ("Shipping Mode", "Sales", "sum"),
        ("Delivery Status", "Sales", "sum"),
        ("Order Status", "Sales", "sum"),
        ("Type", "Sales", "sum"),
        ("Department Name", "Sales", "sum"),
        ("Order Region", "Sales", "median"),
        ("Shipping Mode", "Days for shipping (real)", "median"),
        ("Market", "Order Profit Per Order", "median"),
    ]
    for gcol, ycol, agg in sc_groups:
        agg_df = getattr(sc.groupby(gcol)[ycol], agg)().reset_index().head(8)
        fig = px.bar(agg_df, x=gcol, y=ycol, title=f"{agg.title()} {ycol} by {gcol}")
        fig.update_yaxes(rangemode="tozero")
        add_case(
            cases, f"CASE_{idx:02d}", "clean", sc_path, fig,
            gcol, ycol, None, agg, {"type": "none"},
            f"Summary of {agg} {ycol} across {gcol} categories in the full supply chain dataset.",
            [],
        )
        idx += 1

    top_countries = ret["Country"].value_counts().head(6).index
    ret_top = ret[ret["Country"].isin(top_countries)]
    ret_clean_specs = [
        ("Country", "UnitPrice", "median", "Median UnitPrice across top countries."),
        ("Country", "Quantity", "median", "Median Quantity ordered across top countries."),
        ("Country", "UnitPrice", "sum", "Total UnitPrice sum across top countries."),
        ("Country", "Quantity", "sum", "Total Quantity ordered across top countries."),
        ("Country", "UnitPrice", "count", "Order line count across top countries."),
    ]
    for gcol, ycol, agg, cap in ret_clean_specs:
        agg_df = getattr(ret_top.groupby(gcol)[ycol], agg)().reset_index()
        fig = px.bar(agg_df, x=gcol, y=ycol, title=f"{agg.title()} {ycol} by {gcol}")
        fig.update_yaxes(rangemode="tozero")
        add_case(
            cases, f"CASE_{idx:02d}", "clean", ret_path, fig,
            gcol, ycol, None, agg, {"type": "none"}, cap, [],
        )
        idx += 1

    # 5 more clean line/histogram charts
    sc_m = sc.dropna(subset=["order_dt"]).groupby(sc["order_dt"].dt.to_period("M"))["Sales"].sum().reset_index()
    sc_m["order_dt"] = sc_m["order_dt"].astype(str)
    for col_name, title_txt in [
        ("Sales", "Monthly Supply Chain Sales (Full Period)"),
        ("Order Item Quantity", "Monthly Supply Chain Item Volume (Full Period)"),
        ("Order Profit Per Order", "Monthly Supply Chain Profit (Full Period)"),
    ]:
        tmp = sc.dropna(subset=["order_dt"]).groupby(sc["order_dt"].dt.to_period("M"))[col_name].sum().reset_index()
        tmp["order_dt"] = tmp["order_dt"].astype(str)
        fig = px.line(tmp, x="order_dt", y=col_name, title=title_txt)
        add_case(
            cases, f"CASE_{idx:02d}", "clean", sc_path, fig,
            "order date (DateOrders)", col_name, "order date (DateOrders)", "sum", {"type": "none"},
            f"Full-period monthly trend for {col_name} across all available orders.", [],
        )
        idx += 1

    for col_name in ["UnitPrice", "Quantity"]:
        sub = ret[(ret[col_name] > 0) & (ret[col_name] < 50)]
        fig = px.histogram(sub, x=col_name, nbins=10, title=f"Uniform Distribution of {col_name} (0-50)")
        add_case(
            cases, f"CASE_{idx:02d}", "clean", ret_path, fig,
            col_name, col_name, None, "count", {"type": "none"},
            f"Uniformly binned distribution of {col_name} between 0 and 50.", [],
        )
        idx += 1

    # =========================================================================
    # PART 2: 20 VISUAL-FLAW CASES (5 each of 4 rules)
    # =========================================================================
    # 5x VIS_TRUNCATED_BAR
    for gcol in ["Market", "Customer Segment", "Shipping Mode", "Delivery Status", "Type"]:
        agg_df = sc.groupby(gcol)["Sales"].sum().reset_index().head(5)
        y_min, y_max = float(agg_df["Sales"].min()), float(agg_df["Sales"].max())
        fig = px.bar(agg_df, x=gcol, y="Sales", title=f"Sales by {gcol}")
        fig.update_yaxes(range=[round(y_min * 0.85, 2), round(y_max * 1.05, 2)])
        add_case(
            cases, f"CASE_{idx:02d}", "visual_flaw", sc_path, fig,
            gcol, "Sales", None, "sum", {"type": "none"},
            f"Sales performance across {gcol} categories.", ["VIS_TRUNCATED_BAR"],
        )
        idx += 1

    # 5x VIS_INVERTED_AXIS
    for gcol in ["Market", "Customer Segment", "Shipping Mode", "Department Name", "Type"]:
        agg_df = sc.groupby(gcol)["Sales"].sum().reset_index().head(5)
        fig = px.bar(agg_df, x=gcol, y="Sales", title=f"Sales by {gcol} (Inverted)")
        fig.update_yaxes(autorange="reversed")
        add_case(
            cases, f"CASE_{idx:02d}", "visual_flaw", sc_path, fig,
            gcol, "Sales", None, "sum", {"type": "none"},
            f"Sales comparison across {gcol} segments.", ["VIS_INVERTED_AXIS"],
        )
        idx += 1

    # 5x VIS_DUAL_AXIS_DISTORTION
    for gcol in ["Market", "Customer Segment", "Shipping Mode", "Delivery Status", "Type"]:
        agg_df = sc.groupby(gcol).agg(Sales=("Sales", "sum"), Qty=("Order Item Quantity", "sum")).reset_index().head(5)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=agg_df[gcol], y=agg_df["Sales"], name="Sales"), secondary_y=False)
        fig.add_trace(go.Scatter(x=agg_df[gcol], y=agg_df["Qty"], name="Quantity"), secondary_y=True)
        fig.update_yaxes(range=[0, float(agg_df["Sales"].max()) * 1.1], secondary_y=False)
        fig.update_yaxes(range=[float(agg_df["Qty"].min()) * 0.9, float(agg_df["Qty"].max()) * 1.02], secondary_y=True)
        fig.update_layout(title_text=f"Sales vs Quantity by {gcol}")
        add_case(
            cases, f"CASE_{idx:02d}", "visual_flaw", sc_path, fig,
            gcol, "Sales", None, "sum", {"type": "none"},
            f"Comparison of sales and order quantity across {gcol}.", ["VIS_DUAL_AXIS_DISTORTION"],
        )
        idx += 1

    # 5x VIS_UNEVEN_BINS
    uneven_labels = [
        ["0-5", "5-10", "10-500"],
        ["0-10", "10-20", "20-1000"],
        ["1-2", "2-5", "5-200"],
        ["0-25", "25-50", "50-5000"],
        ["0-15", "15-30", "30-2000"],
    ]
    for b_idx, labels in enumerate(uneven_labels):
        fig = go.Figure(data=[go.Bar(x=labels, y=[4200, 3800, 4100])])
        fig.update_layout(title=f"Order Value Buckets (Set {b_idx + 1})", xaxis_title="Price Range", yaxis_title="Orders")
        add_case(
            cases, f"CASE_{idx:02d}", "visual_flaw", ret_path, fig,
            "UnitPrice", "Quantity", None, "count", {"type": "none"},
            "Order counts appear evenly distributed across price brackets.", ["VIS_UNEVEN_BINS"],
        )
        idx += 1

    # =========================================================================
    # PART 3: 20 DATA & NARRATIVE-FLAW CASES (15 Data + 5 Narrative)
    # =========================================================================
    # 5x DATA_NULL_DROP (silent 20% to 40% row drop)
    for drop_i, frac in enumerate([0.80, 0.75, 0.70, 0.65, 0.60], start=1):
        sub = sc.sample(frac=frac, random_state=drop_i)
        agg_df = sub.groupby("Customer Segment")["Sales"].sum().reset_index()
        fig = px.bar(agg_df, x="Customer Segment", y="Sales", title=f"Segment Sales (View {drop_i})")
        add_case(
            cases, f"CASE_{idx:02d}", "data_flaw", sc_path, fig,
            "Customer Segment", "Sales", None, "sum",
            {"type": "drop_frac", "frac": frac, "seed": drop_i},
            "Total sales by customer segment across all company orders.", ["DATA_NULL_DROP"],
        )
        idx += 1

    # 4x DATA_CHERRY_PICKED_WINDOW (controlled monthly series where first 4 months flip trend)
    for w_i in range(1, 5):
        cp_path = str(SYNTH_DIR / f"cherry_pick_{w_i}.csv").replace("\\", "/")
        dates = pd.date_range("2025-01-01", periods=12, freq="MS")
        vals = [1000 * w_i, 1150 * w_i, 1300 * w_i, 1450 * w_i, 950 * w_i, 850 * w_i,
                780 * w_i, 700 * w_i, 620 * w_i, 550 * w_i, 480 * w_i, 400 * w_i]
        df_cp = pd.DataFrame({"date": dates, "Revenue": vals})
        df_cp.to_csv(cp_path, index=False)
        fig = px.line(df_cp.iloc[:4], x="date", y="Revenue", title=f"Quarterly Revenue Growth (Unit {w_i})")
        add_case(
            cases, f"CASE_{idx:02d}", "data_flaw", cp_path, fig,
            "date", "Revenue", "date", "sum", {"type": "head_n", "n": 4},
            "Revenue is on a strong upward growth trajectory.", ["DATA_CHERRY_PICKED_WINDOW"],
        )
        idx += 1

    # 4x DATA_AGGREGATION_SKEW (mean plotted on heavily skewed real columns)
    skew_specs = [
        (ret_path, ret, "Country", "UnitPrice"),
        (ret_path, ret, "Country", "Quantity"),
        (sc_path, sc, "Market", "Order Profit Per Order"),
        (sc_path, sc, "Customer Segment", "Order Item Discount"),
    ]
    for dpath, df_src, gcol, ycol in skew_specs:
        agg_df = df_src.groupby(gcol)[ycol].mean().reset_index().head(6)
        fig = px.bar(agg_df, x=gcol, y=ycol, title=f"Mean {ycol} by {gcol}")
        add_case(
            cases, f"CASE_{idx:02d}", "data_flaw", dpath, fig,
            gcol, ycol, None, "mean", {"type": "none"},
            f"Average {ycol} represents typical performance per {gcol}.", ["DATA_AGGREGATION_SKEW"],
        )
        idx += 1

    # 2x DATA_SIMPSONS_PARADOX (deterministic subgroup-reversal datasets)
    for sp_i in range(1, 3):
        rng = np.random.default_rng(100 + sp_i)
        xa = rng.normal(10, 2, 80)
        ya = -2.0 * xa + 35 + rng.normal(0, 1.2, 80)
        xb = rng.normal(30, 2, 80)
        yb = -2.0 * xb + 120 + rng.normal(0, 1.2, 80)
        df_sp = pd.DataFrame({
            "Segment": ["Enterprise"] * 80 + ["SMB"] * 80,
            "Discount": np.concatenate([xa, xb]),
            "Margin": np.concatenate([ya, yb]),
        })
        sp_path = str(SYNTH_DIR / f"simpson_{sp_i}.csv").replace("\\", "/")
        df_sp.to_csv(sp_path, index=False)
        fig = px.scatter(df_sp, x="Discount", y="Margin", title=f"Discount vs Margin (Study {sp_i})")
        add_case(
            cases, f"CASE_{idx:02d}", "data_flaw", sp_path, fig,
            "Discount", "Margin", None, "none", {"type": "none"},
            "Higher discounts are positively associated with higher profit margins overall.",
            ["DATA_SIMPSONS_PARADOX"],
        )
        idx += 1

    # 5x NARRATIVE FLAWS (3 unsupported causal + 2 wrong numeric claims)
    agg_seg = sc.groupby("Customer Segment")["Sales"].sum().reset_index()
    fig_nar = px.bar(agg_seg, x="Customer Segment", y="Sales", title="Sales by Customer Segment")
    fig_nar.update_yaxes(rangemode="tozero")
    narrative_cases = [
        ("Standard Class shipping caused a massive surge in total customer sales.", ["NARRATIVE_UNSUPPORTED_CAUSAL"]),
        ("Higher discounts directly drove customer loyalty and resulted in higher profits.", ["NARRATIVE_UNSUPPORTED_CAUSAL"]),
        ("Regional marketing spend led to and proved record Q4 order volume.", ["NARRATIVE_UNSUPPORTED_CAUSAL"]),
        ("Average supply chain order sales reached 9950.00 across all customers.", ["NARRATIVE_NUMERIC_MISMATCH"]),
        ("Median supply chain order sales exceeded 4500.00 in every segment.", ["NARRATIVE_NUMERIC_MISMATCH"]),
    ]
    for cap, exp in narrative_cases:
        add_case(
            cases, f"CASE_{idx:02d}", "narrative_flaw", sc_path, fig_nar,
            "Customer Segment", "Sales", None, "sum", {"type": "none"}, cap, exp,
        )
        idx += 1

    out_file = Path("benchmark/cases.json")
    out_file.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    counts = pd.Series([c["category"] for c in cases]).value_counts().to_dict()
    print(f"Generated {len(cases)} benchmark cases -> {out_file}")
    print("Breakdown by category:", counts)


if __name__ == "__main__":
    build_all_60_cases()