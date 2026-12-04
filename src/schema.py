"""Shared data contract and Trust Score calculation for VeriVis Lite.

Both Person A (src/data_audit.py) and Person B (src/vis_linter.py,
src/narrative_audit.py, app.py) import from this module so every audit layer
produces strictly compatible Finding dictionaries.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field

LayerType = Literal["data", "visual", "narrative"]
SeverityType = Literal["pass", "warning", "critical"]

CRITICAL_PENALTY = 20
WARNING_PENALTY = 8
BASE_TRUST_SCORE = 100


class Finding(BaseModel):
    """Canonical finding object shared across data, visual, and narrative layers."""

    layer: LayerType
    rule_id: str = Field(..., min_length=1, description="Uppercase rule code, e.g. VIS_TRUNCATED_BAR")
    severity: SeverityType
    title: str = Field(..., min_length=1, description="Short finding title")
    explanation: str = Field(..., min_length=1, description="1-2 sentence plain-English explanation")
    evidence: dict[str, Any] = Field(default_factory=dict, description="Structured supporting metrics or metadata")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the Finding to a plain dictionary (Pydantic v1 & v2 compatible)."""
        if hasattr(self, "model_dump"):
            return self.model_dump()
        return self.dict()


class TrustScoreSummary(BaseModel):
    """Summary of the overall Trust Score and severity breakdown."""

    score: int = Field(..., ge=0, le=100)
    critical_count: int = Field(..., ge=0)
    warning_count: int = Field(..., ge=0)
    pass_count: int = Field(..., ge=0)
    label: str

    def to_dict(self) -> dict[str, Any]:
        if hasattr(self, "model_dump"):
            return self.model_dump()
        return self.dict()


def validate_finding(item: Finding | dict[str, Any]) -> Finding:
    """Validate a Finding instance or raw dictionary against the shared schema."""
    if isinstance(item, Finding):
        return item
    if hasattr(Finding, "model_validate"):
        return Finding.model_validate(item)
    return Finding.parse_obj(item)


def serialize_findings(findings: Sequence[Finding | dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate and convert a sequence of Findings or dicts into canonical Finding dicts."""
    return [validate_finding(item).to_dict() for item in findings]


def calculate_trust_score(findings: Sequence[Finding | dict[str, Any]]) -> TrustScoreSummary:
    """Compute the Trust Score (0-100) from a sequence of findings.

    Formula:
        Start at 100.
        Subtract 20 for each "critical" finding.
        Subtract 8 for each "warning" finding.
        Floor at 0.
    """
    validated = [validate_finding(item) for item in findings]

    critical_count = sum(1 for f in validated if f.severity == "critical")
    warning_count = sum(1 for f in validated if f.severity == "warning")
    pass_count = sum(1 for f in validated if f.severity == "pass")

    raw_score = BASE_TRUST_SCORE - (CRITICAL_PENALTY * critical_count) - (WARNING_PENALTY * warning_count)
    score = max(0, min(100, raw_score))

    if score >= 80:
        label = "High Trust"
    elif score >= 50:
        label = "Needs Review"
    else:
        label = "Low Trust"

    return TrustScoreSummary(
        score=score,
        critical_count=critical_count,
        warning_count=warning_count,
        pass_count=pass_count,
        label=label,
    )
