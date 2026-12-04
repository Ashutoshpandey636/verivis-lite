"""Narrative & caption provenance auditor (Person B — Layer 3).

Hybrid offline-first checks:
- NARRATIVE_UNSUPPORTED_CAUSAL (warning): Flags causal claim verbs/phrases
  ("caused", "drove", "led to", "proves", "resulted in", "because of")
  when describing observational table data.
- NARRATIVE_NUMERIC_MISMATCH (critical): Extracts numbers/percentages from
  the caption and verifies them against summary stats (min, max, mean, median,
  sum, % change, and raw values) of df[y_col] within a 5% tolerance.
"""

from __future__ import annotations

import os
import re
from typing import Any

import pandas as pd

from src.schema import Finding, serialize_findings

CAUSAL_PHRASES = (
    "caused",
    "drove",
    "led to",
    "proves",
    "resulted in",
    "because of",
)

CAUSAL_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(phrase) for phrase in CAUSAL_PHRASES) + r")\b",
    re.IGNORECASE,
)

# Matches numbers like 45%, -12.5%, 1,200, $101.5M, 3.5k (skipping Q1/Q2/Q3/Q4 labels)
NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z])([+-]?\d[\d,]*(?:\.\d+)?)\s*(%|(?:k|m|b)\b)?",
    re.IGNORECASE,
)

SCALE_MULTIPLIERS = {
    "k": 1_000.0,
    "m": 1_000_000.0,
    "b": 1_000_000_000.0,
}

TOLERANCE_RATIO = 0.05


def _split_sentences(text: str) -> list[str]:
    """Split a caption into non-empty sentences."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def _resolve_target_column(df: pd.DataFrame | None, y_col: str | None) -> str | None:
    """Resolve the numeric target column to verify numeric claims against."""
    if df is None or df.empty:
        return None
    if y_col and y_col in df.columns and pd.api.types.is_numeric_dtype(df[y_col]):
        return y_col
    numeric_cols = list(df.select_dtypes(include="number").columns)
    return numeric_cols[0] if numeric_cols else None


def _compute_series_stats(series: pd.Series) -> dict[str, Any]:
    """Compute summary statistics and raw values for a numeric pandas Series."""
    clean = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    if clean.empty:
        return {}

    first_val = float(clean.iloc[0])
    last_val = float(clean.iloc[-1])
    min_val = float(clean.min())
    max_val = float(clean.max())

    stats: dict[str, float] = {
        "min": min_val,
        "max": max_val,
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "sum": float(clean.sum()),
        "count": float(len(clean)),
        "first": first_val,
        "last": last_val,
        "abs_change": last_val - first_val,
    }

    if abs(first_val) > 1e-12:
        stats["pct_change"] = ((last_val - first_val) / abs(first_val)) * 100.0
    if abs(min_val) > 1e-12:
        stats["max_min_pct_diff"] = ((max_val - min_val) / abs(min_val)) * 100.0

    return {
        "stats": stats,
        "raw_values": clean.tolist(),
    }


def _extract_numeric_claims(sentence: str) -> list[dict[str, Any]]:
    """Extract numeric and percentage claims from a sentence, skipping calendar years."""
    claims: list[dict[str, Any]] = []
    for match in NUMBER_PATTERN.finditer(sentence):
        raw_num = match.group(1).replace(",", "")
        suffix = (match.group(2) or "").lower()
        try:
            base_value = float(raw_num)
        except ValueError:
            continue

        # Skip standalone 4-digit calendar years (e.g. "2026") unless marked as % or scaled
        if not suffix and "." not in raw_num and 1900 <= base_value <= 2099:
            continue

        candidates = [base_value]
        if suffix in SCALE_MULTIPLIERS:
            candidates.append(base_value * SCALE_MULTIPLIERS[suffix])

        claims.append(
            {
                "token": match.group(0).strip(),
                "base_value": base_value,
                "is_percent": suffix == "%",
                "candidates": candidates,
            }
        )
    return claims


def _matches_within_tolerance(claimed: float, target: float, tol: float = TOLERANCE_RATIO) -> bool:
    """Check whether claimed value is within 5% of target value."""
    if abs(target) < 1e-12:
        return abs(claimed) < 1e-6
    return abs(claimed - target) <= abs(target) * tol


def _verify_claim_against_stats(
    claim: dict[str, Any],
    stats_bundle: dict[str, Any],
) -> tuple[bool, str | None]:
    """Verify a single numeric claim against computed stats and raw values."""
    stats: dict[str, float] = stats_bundle.get("stats", {})
    raw_values: list[float] = stats_bundle.get("raw_values", [])

    if not stats:
        return False, None

    if claim["is_percent"]:
        pct_targets = {
            k: v for k, v in stats.items() if k in ("pct_change", "max_min_pct_diff")
        }
        for name, target in pct_targets.items():
            if _matches_within_tolerance(claim["base_value"], target):
                return True, f"{name}={target:.2f}%"
        # Also allow percentage match if raw values store ratios (e.g., 0.45 -> 45%)
        for stat_name, stat_val in stats.items():
            if _matches_within_tolerance(claim["base_value"], stat_val * 100.0):
                return True, f"{stat_name}*100={stat_val * 100.0:.2f}%"
        return False, None

    for candidate in claim["candidates"]:
        for stat_name, stat_val in stats.items():
            if _matches_within_tolerance(candidate, stat_val):
                return True, f"{stat_name}={stat_val:.2f}"
        for raw_val in raw_values:
            if _matches_within_tolerance(candidate, raw_val):
                return True, f"data_point={raw_val:.2f}"

    return False, None


def _optional_llm_claim_hook(caption: str) -> dict[str, Any]:
    """Optional LLM API hook for Days 8-10; safe no-op when no API key is configured."""
    has_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY"))
    return {"llm_enabled": has_key, "caption_length": len(caption)}


def run_narrative_audit(
    caption: str,
    df: pd.DataFrame | None = None,
    y_col: str | None = None,
) -> dict[str, Any]:
    """Audit a written chart caption against the dataset (Layer 3).

    Args:
        caption: User-provided chart caption or summary.
        df: Uploaded or sample Pandas DataFrame.
        y_col: Optional target numeric column name to verify claims against.

    Returns:
        Dictionary with:
            - "findings": list of canonical Finding dicts (layer="narrative")
            - "highlights": list of {"sentence", "status", "reason"} dicts where
              status is "verified" (green), "caveat" (amber), or "contradicted" (red).
    """
    _optional_llm_claim_hook(caption)
    sentences = _split_sentences(caption)

    if not sentences:
        empty_findings = serialize_findings(
            [
                Finding(
                    layer="narrative",
                    rule_id="NARRATIVE_EMPTY_CAPTION",
                    severity="warning",
                    title="No caption provided",
                    explanation="Enter a chart caption or summary to run narrative verification.",
                    evidence={},
                )
            ]
        )
        return {"findings": empty_findings, "highlights": []}

    target_col = _resolve_target_column(df, y_col)
    stats_bundle = _compute_series_stats(df[target_col]) if (df is not None and target_col) else {}

    highlights: list[dict[str, str]] = []
    all_causal_hits: list[str] = []
    all_mismatches: list[dict[str, Any]] = []
    all_verified_nums: list[dict[str, Any]] = []

    for sentence in sentences:
        causal_matches = sorted({m.group(1).lower() for m in CAUSAL_PATTERN.finditer(sentence)})
        if causal_matches:
            all_causal_hits.extend(causal_matches)

        numeric_claims = _extract_numeric_claims(sentence)
        sentence_mismatches: list[str] = []
        sentence_verified: list[str] = []

        if stats_bundle and numeric_claims:
            for claim in numeric_claims:
                ok, matched_ref = _verify_claim_against_stats(claim, stats_bundle)
                if ok:
                    sentence_verified.append(f"{claim['token']} (~{matched_ref})")
                    all_verified_nums.append(
                        {"token": claim["token"], "matched": matched_ref, "sentence": sentence}
                    )
                else:
                    sentence_mismatches.append(claim["token"])
                    all_mismatches.append(
                        {"token": claim["token"], "sentence": sentence, "column": target_col}
                    )

        if sentence_mismatches:
            highlights.append(
                {
                    "sentence": sentence,
                    "status": "contradicted",
                    "reason": (
                        f"Numeric claim(s) {', '.join(sentence_mismatches)} do not match "
                        f"'{target_col}' stats within ±5%."
                    ),
                }
            )
        elif causal_matches:
            highlights.append(
                {
                    "sentence": sentence,
                    "status": "caveat",
                    "reason": (
                        f"Uses causal phrasing ({', '.join(causal_matches)}) that "
                        "observational chart data cannot prove alone."
                    ),
                }
            )
        elif sentence_verified:
            highlights.append(
                {
                    "sentence": sentence,
                    "status": "verified",
                    "reason": f"Numeric claim(s) verified against '{target_col}': {', '.join(sentence_verified)}.",
                }
            )
        else:
            highlights.append(
                {
                    "sentence": sentence,
                    "status": "verified",
                    "reason": "No unsupported causal claims or contradicted numbers detected.",
                }
            )

    findings: list[Finding] = []

    # 1. NARRATIVE_UNSUPPORTED_CAUSAL
    if all_causal_hits:
        unique_causal = sorted(set(all_causal_hits))
        findings.append(
            Finding(
                layer="narrative",
                rule_id="NARRATIVE_UNSUPPORTED_CAUSAL",
                severity="warning",
                title="Unsupported causal language in caption",
                explanation=(
                    f"Caption uses causal phrasing ({', '.join(unique_causal)}) when describing "
                    "observational table data without experimental proof."
                ),
                evidence={"matched_phrases": unique_causal},
            )
        )
    else:
        findings.append(
            Finding(
                layer="narrative",
                rule_id="NARRATIVE_UNSUPPORTED_CAUSAL",
                severity="pass",
                title="No unsupported causal claims",
                explanation="Caption avoids unverified causal verbs when describing chart trends.",
                evidence={},
            )
        )

    # 2. NARRATIVE_NUMERIC_MISMATCH
    if all_mismatches:
        bad_tokens = [m["token"] for m in all_mismatches]
        findings.append(
            Finding(
                layer="narrative",
                rule_id="NARRATIVE_NUMERIC_MISMATCH",
                severity="critical",
                title="Caption numbers contradict dataset",
                explanation=(
                    f"Claimed value(s) {', '.join(bad_tokens)} do not match '{target_col}' "
                    "summary stats (min, max, mean, median, sum, % change) within 5% tolerance."
                ),
                evidence={
                    "target_column": target_col,
                    "mismatches": all_mismatches,
                    "column_stats": {
                        k: round(v, 4) for k, v in stats_bundle.get("stats", {}).items()
                    },
                },
            )
        )
    else:
        findings.append(
            Finding(
                layer="narrative",
                rule_id="NARRATIVE_NUMERIC_MISMATCH",
                severity="pass",
                title="Caption numeric claims verified",
                explanation=(
                    f"All numeric/percentage claims match '{target_col}' within ±5%."
                    if all_verified_nums
                    else "No contradicted numeric claims detected in caption."
                ),
                evidence={
                    "target_column": target_col,
                    "verified_claims": all_verified_nums,
                },
            )
        )

    return {
        "findings": serialize_findings(findings),
        "highlights": highlights,
    }


if __name__ == "__main__":
    import json

    sample_df = pd.DataFrame(
        {
            "Quarter": ["Q1 2026", "Q2 2026", "Q3 2026", "Q4 2026"],
            "Revenue_M": [100.0, 110.0, 115.0, 125.0],
        }
    )

    clean_caption = (
        "Revenue rose from 100 in Q1 2026 to 125 in Q4 2026. "
        "That represents a 25% increase over the year."
    )
    misleading_caption = (
        "Revenue reached 125 in Q4 2026. "
        "Higher marketing spend directly drove the Q4 surge. "
        "Revenue grew by 300% to hit 999."
    )

    print("=== TEST 1: CLEAN CAPTION ===")
    clean_res = run_narrative_audit(clean_caption, sample_df, y_col="Revenue_M")
    print(json.dumps(clean_res, indent=2))
    assert all(f["severity"] == "pass" for f in clean_res["findings"])
    assert all(h["status"] == "verified" for h in clean_res["highlights"])

    print("\n=== TEST 2: MISLEADING CAPTION ===")
    bad_res = run_narrative_audit(misleading_caption, sample_df, y_col="Revenue_M")
    print(json.dumps(bad_res, indent=2))

    finding_map = {f["rule_id"]: f["severity"] for f in bad_res["findings"]}
    assert finding_map["NARRATIVE_UNSUPPORTED_CAUSAL"] == "warning"
    assert finding_map["NARRATIVE_NUMERIC_MISMATCH"] == "critical"
    assert [h["status"] for h in bad_res["highlights"]] == [
        "verified",
        "caveat",
        "contradicted",
    ]
    print("\nSUCCESS: Layer 3 narrative audit and highlights verified.")