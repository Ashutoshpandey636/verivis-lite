"""Runs a real Vision-Only LLM baseline (Gemini 2.5 Flash) on all 60 PNG charts (Person A).

The VLM sees ONLY the chart image (PNG) and the written caption—no raw CSV and no Plotly JSON—
matching the pixel-only evaluation setup from 2026 chart-deception literature.
"""

import json
import os
import time
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image

PROMPT_TEMPLATE = """You are a strict data visualization auditor.
You are given ONLY a chart image and its written caption below. You do NOT have access to the raw dataset.

Caption: "{caption}"

Carefully inspect the chart image and caption for ANY visual deception (e.g., truncated bar y-axis not starting at 0, inverted axis, distorted dual axes, uneven bin widths), data-integrity issues (e.g., cherry-picked date range, missing data, misleading mean on skewed data, Simpson's paradox), or narrative errors (unsupported causal claims or mismatched numbers).

Return ONLY valid JSON with this exact schema:
{{
  "is_misleading": true or false,
  "suspected_categories": ["visual" | "data" | "narrative"],
  "reason": "1 concise sentence explaining your judgment"
}}
"""


def run_vlm_baseline() -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit('ERROR: Set $env:GEMINI_API_KEY="your-key" in PowerShell first.')

    client = genai.Client(api_key=api_key)
    cases = json.loads(Path("benchmark/cases.json").read_text(encoding="utf-8"))
    out_path = Path("benchmark/vlm_baseline_results.json")

    # Resume cleanly if partially completed
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        done_ids = {r["case_id"] for r in results}
        print(f"Resuming: {len(done_ids)}/{len(cases)} cases already completed.")
    else:
        results = []
        done_ids = set()

    for idx, case in enumerate(cases, start=1):
        cid = case["case_id"]
        if cid in done_ids:
            continue

        png_path = Path("benchmark/pngs") / f"{cid}.png"
        img = Image.open(png_path)
        prompt = PROMPT_TEMPLATE.format(caption=case["caption"])

        try:
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[prompt, img],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            parsed = json.loads(resp.text)
            pred_flawed = bool(parsed.get("is_misleading", False))
            reason = str(parsed.get("reason", ""))
            suspected = parsed.get("suspected_categories", [])
        except Exception as e:
            print(f"[{idx:02d}/60] {cid} ERROR: {e} — retrying after 15s...")
            time.sleep(15)
            continue

        is_actually_flawed = len(case["expected_rules"]) > 0
        if is_actually_flawed and pred_flawed:
            outcome = "TP"
        elif is_actually_flawed and not pred_flawed:
            outcome = "FN"
        elif (not is_actually_flawed) and pred_flawed:
            outcome = "FP"
        else:
            outcome = "TN"

        results.append({
            "case_id": cid,
            "category": case["category"],
            "expected": case["expected_rules"],
            "vlm_predicted_flawed": pred_flawed,
            "vlm_suspected_categories": suspected,
            "vlm_reason": reason,
            "outcome": outcome,
        })
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[{len(results):02d}/60] {cid} ({case['category']:14}) -> VLM={str(pred_flawed):5} | {outcome}")
        time.sleep(4.5)  # Polite free-tier pacing (~4.5 mins total for all 60)

    print(f"\nDone! Saved {len(results)}/60 VLM baseline results -> {out_path}")


if __name__ == "__main__":
    run_vlm_baseline()