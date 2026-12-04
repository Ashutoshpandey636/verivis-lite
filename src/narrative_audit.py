"""Narrative & caption provenance auditor (Person B — Day 1 stub).

Full implementation (Days 6-10) will extract numeric/trend claims from the
caption, verify them against the dataset, flag unsupported causal language,
and return sentence-level green/amber/red provenance tags.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.schema import Finding, serialize_findings

CAUSAL_KEYWORDS = ("caused", "drove", "led to", "resulted in", "triggered")


def _split_sentences(text: str) -> list[str]:
    """Split a caption into non-empty sentences."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def run_narrative_audit(
    caption: str,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Audit a written chart caption against the dataset (Day 1 stub).

    Args:
        caption: User-provided chart caption or executive summary.
        df: Uploaded or sample Pandas DataFrame.

    Returns:
        Dictionary with:
            - "sentences": list of {"text", "status", "reason"} dicts where
              status is one of "verified" (green), "caveat" (amber), or
              "contradicted" (red).
            - "findings": list of serialized Finding dicts matching src/schema.py.
    """
    sentences = _split_sentences(caption)
    if not sentences:
        return {
            "sentences": [],
            "findings": serialize_findings(
                [
                    Finding(
                        layer="narrative",
                        rule_id="NAR_EMPTY_CAPTION",
                        severity="warning",
                        title="No caption provided",
                        explanation="Enter a chart caption or summary to run narrative verification.",
                        evidence={"stub": True},
                    )
                ]
            ),
        }

    highlighted_sentences: list[dict[str, str]] = []
    causal_hits: list[str] = []

    for idx, sentence in enumerate(sentences):
        lower = sentence.lower()
        matched_causal = [kw for kw in CAUSAL_KEYWORDS if kw in lower]

        if matched_causal:
            causal_hits.extend(matched_causal)
            highlighted_sentences.append(
                {
                    "text": sentence,
                    "status": "caveat",
                    "reason": f"Contains causal phrasing ({', '.join(matched_causal)}) — Day 1 stub check.",
                }
            )
        elif idx == 0:
            highlighted_sentences.append(
                {
                    "text": sentence,
                    "status": "verified",
                    "reason": "Placeholder verified sentence (Day 1 stub).",
                }
            )
        else:
            highlighted_sentences.append(
                {
                    "text": sentence,
                    "status": "contradicted",
                    "reason": "Placeholder unsupported claim for UI preview (Day 1 stub).",
                }
            )

    findings: list[Finding] = []
    if causal_hits:
        findings.append(
            Finding(
                layer="narrative",
                rule_id="NAR_UNSUPPORTED_CAUSALITY",
                severity="warning",
                title="Causal language detected (Day 1 stub)",
                explanation=(
                    "The caption uses causal phrasing that cannot be established from "
                    "observational chart data alone."
                ),
                evidence={
                    "stub": True,
                    "matched_keywords": sorted(set(causal_hits)),
                    "row_count": int(len(df)) if df is not None else 0,
                },
            )
        )
    else:
        findings.append(
            Finding(
                layer="narrative",
                rule_id="NAR_STUB_CHECK",
                severity="pass",
                title="Narrative audit stub executed",
                explanation="Placeholder pass finding confirming narrative pipeline wiring.",
                evidence={
                    "stub": True,
                    "sentence_count": len(sentences),
                    "row_count": int(len(df)) if df is not None else 0,
                },
            )
        )

    return {
        "sentences": highlighted_sentences,
        "findings": serialize_findings(findings),
    }
