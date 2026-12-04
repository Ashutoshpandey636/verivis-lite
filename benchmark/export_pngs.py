"""Exports all 60 Plotly JSON benchmark charts to PNG images for Vision-LLM evaluation (Person A)."""

import json
from pathlib import Path

import plotly.io as pio

CHARTS_DIR = Path("benchmark/charts")
PNGS_DIR = Path("benchmark/pngs")
PNGS_DIR.mkdir(parents=True, exist_ok=True)


def export_all_pngs() -> None:
    chart_files = sorted(CHARTS_DIR.glob("CASE_*.json"))
    if not chart_files:
        print("No CASE_*.json files found in benchmark/charts/.")
        return

    exported = 0
    for idx, cpath in enumerate(chart_files, start=1):
        fig = pio.from_json(cpath.read_text(encoding="utf-8"))
        out_png = PNGS_DIR / f"{cpath.stem}.png"
        fig.write_image(str(out_png), width=900, height=520, scale=2)
        exported += 1
        if idx % 10 == 0 or idx == len(chart_files):
            print(f"Exported {idx}/{len(chart_files)} PNGs...")

    print(f"Done! Saved {exported} chart images to {PNGS_DIR}/")


if __name__ == "__main__":
    export_all_pngs()