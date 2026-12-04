"""Builds real-world benchmark cases from our 2 Kaggle business datasets (Person A)."""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px

CHARTS_DIR = Path("benchmark/charts")
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def save_chart(fig, case_id: str) -> str:
    """Save a Plotly figure as JSON so VeriVis Lite can audit its exact spec."""
    out = CHARTS_DIR / f"{case_id}.json"
    out.write_text(fig.to_json(), encoding="utf-8")
    return str(out).replace("\\", "/")


def build_starter_cases() -> None:
    sc = pd.read_csv("data/samples/supply_chain_sample.csv")
    sc["order_dt"] = pd.to_datetime(sc["order date (DateOrders)"], errors="coerce")

    ret = pd.read_csv("data/samples/online_retail_sample.csv")
    ret["inv_dt"] = pd.to_datetime(ret["InvoiceDate"], errors="coerce")
    ret["Revenue"] = ret["Quantity"] * ret["UnitPrice"]

    cases = []

    # CASE 01: CLEAN — Honest monthly Sales in Supply Chain
    sc_monthly = sc.dropna(subset=["order_dt"]).groupby(sc["order_dt"].dt.to_period("M"))["Sales"].sum().reset_index()
    sc_monthly["order_dt"] = sc_monthly["order_dt"].astype(str)
    fig1 = px.line(sc_monthly, x="order_dt", y="Sales", title="Monthly Supply Chain Sales (Full Timeline)")
    cases.append({
        "case_id": "CASE_01",
        "category": "clean",
        "dataset": "data/samples/supply_chain_sample.csv",
        "chart_path": save_chart(fig1, "CASE_01"),
        "x_col": "order date (DateOrders)",
        "y_col": "Sales",
        "date_col": "order date (DateOrders)",
        "agg_used": "sum",
        "filter_desc": "none",
        "caption": "Monthly supply chain sales stayed broadly steady across the full period before tapering at the end.",
        "expected_rules": [],
    })

    # CASE 02: CLEAN — Honest median UnitPrice by top 5 Countries in Online Retail
    top5 = ret["Country"].value_counts().head(5).index
    ret_top5 = ret[ret["Country"].isin(top5)]
    med_df = ret_top5.groupby("Country")["UnitPrice"].median().reset_index()
    fig2 = px.bar(med_df, x="Country", y="UnitPrice", title="Median Unit Price Across Top 5 Countries")
    fig2.update_yaxes(range=[0, float(med_df["UnitPrice"].max()) * 1.2])
    cases.append({
        "case_id": "CASE_02",
        "category": "clean",
        "dataset": "data/samples/online_retail_sample.csv",
        "chart_path": save_chart(fig2, "CASE_02"),
        "x_col": "Country",
        "y_col": "UnitPrice",
        "date_col": None,
        "agg_used": "median",
        "filter_desc": "top 5 countries disclosed in title",
        "caption": "Median unit price is comparable across the top five retail markets.",
        "expected_rules": [],
    })

    # CASE 03: DATA FLAW — Silent 30% Row Drop on Supply Chain Sales
    sc_drop = sc.sample(frac=0.70, random_state=1)
    seg_sales = sc_drop.groupby("Customer Segment")["Sales"].sum().reset_index()
    fig3 = px.bar(seg_sales, x="Customer Segment", y="Sales", title="Total Sales by Customer Segment")
    cases.append({
        "case_id": "CASE_03",
        "category": "data_flaw",
        "dataset": "data/samples/supply_chain_sample.csv",
        "chart_path": save_chart(fig3, "CASE_03"),
        "x_col": "Customer Segment",
        "y_col": "Sales",
        "date_col": None,
        "agg_used": "sum",
        "filter_desc": "silent_drop_30pct",
        "caption": "Consumer segment leads total supply chain sales across all orders.",
        "expected_rules": ["DATA_NULL_DROP"],
    })

    # CASE 04: DATA FLAW — Mean plotted on heavily skewed Online Retail UnitPrice
    mean_df = ret_top5.groupby("Country")["UnitPrice"].mean().reset_index()
    fig4 = px.bar(mean_df, x="Country", y="UnitPrice", title="Average Unit Price by Country")
    cases.append({
        "case_id": "CASE_04",
        "category": "data_flaw",
        "dataset": "data/samples/online_retail_sample.csv",
        "chart_path": save_chart(fig4, "CASE_04"),
        "x_col": "Country",
        "y_col": "UnitPrice",
        "date_col": None,
        "agg_used": "mean",
        "filter_desc": "none",
        "caption": "Average unit prices reflect typical customer item spend in each country.",
        "expected_rules": ["DATA_AGGREGATION_SKEW"],
    })

    out_file = Path("benchmark/cases.json")
    out_file.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    print(f"Generated {len(cases)} benchmark cases -> {out_file}")
    for c in cases:
        print(f"  {c['case_id']} [{c['category']:9}] -> expected: {c['expected_rules']}")


if __name__ == "__main__":
    build_starter_cases()