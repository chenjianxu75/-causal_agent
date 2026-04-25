"""Deterministic quantitative-status checks and reconstruction helpers.

This module centralizes the new quantitative edge rules:

1. ``theta_hat is None`` → edge lacks quantitative core
2. ``theta_hat is not None`` and CI is fully missing → keep, but low quality
3. ``theta_hat is not None`` and CI exists → quantified edge

It also provides:

* The first deterministic reconstruction rule
  (``reconstruct_difference_from_means``) – for mean-difference edges,
  recover the point estimate from two-group means when Step 1 notes
  contain an OCR-grounded pattern like ``6.62 [0.85] vs 6.87 [0.76]``.

* Step 4B LLM-proposal validation and application
  (``validate_llm_reconstruction`` / ``apply_llm_reconstruction``).
  The LLM is the *suggester*; nothing is applied until the rules here
  approve the proposal.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from src.validation.models import (
    MinimalEdge,
    PrevalidationRecord,
    Step1Edge,
    Step4ReconstructionOutput,
)

QuantitativeStatus = Literal["missing_theta", "theta_without_ci", "quantified"]

_TWO_GROUP_MEANS_RE = re.compile(
    r"(?P<a>-?\d+(?:\.\d+)?)"
    r"\s*(?:\[[^\]]+\]|\([^)]+\))?"
    r"\s*vs\.?\s*"
    r"(?P<b>-?\d+(?:\.\d+)?)"
    r"\s*(?:\[[^\]]+\]|\([^)]+\))?",
    re.IGNORECASE,
)


def _ci_has_any_value(ci: list[float | None] | None) -> bool:
    """Return True if the CI contains at least one numeric bound."""
    if not ci:
        return False
    return any(bound is not None for bound in ci)


def quantitative_status(edge: MinimalEdge) -> QuantitativeStatus:
    """Classify an edge by its quantitative completeness."""
    theta = edge.literature_estimate.theta_hat
    if theta is None:
        return "missing_theta"
    if not _ci_has_any_value(edge.literature_estimate.ci):
        return "theta_without_ci"
    return "quantified"


def _parse_two_group_means(text: str | None) -> tuple[float, float] | None:
    """Extract the first explicit ``mean vs mean`` pair from text."""
    if not text:
        return None
    match = _TWO_GROUP_MEANS_RE.search(text)
    if not match:
        return None
    return float(match.group("a")), float(match.group("b"))


def reconstruct_difference_from_means(
    *,
    edge: MinimalEdge,
    step1_edge: Step1Edge,
    preval: PrevalidationRecord | None,
) -> dict[str, Any] | None:
    """Reconstruct MD/theta_hat from Step 1 notes when possible.

    Only applies when:
    - Step 1 labeled the edge as a mean-difference style result
    - Step 1 notes contain an explicit ``a vs b`` pair of group means

    Returns a structured audit record when reconstruction happened,
    otherwise ``None``.
    """
    effect_scale = (step1_edge.effect_scale or "").upper()
    mu_type = ((preval.mu.type if preval else "") or "").upper()
    if effect_scale != "MD" and mu_type != "MD":
        return None

    parsed = _parse_two_group_means(step1_edge.notes)
    if parsed is None:
        return None

    group_a, group_b = parsed
    diff = round(group_a - group_b, 6)
    updated_fields: list[str] = []

    if edge.equation_formula_reported.reported_effect_value is None:
        edge.equation_formula_reported.reported_effect_value = diff
        updated_fields.append("reported_effect_value")

    if edge.literature_estimate.theta_hat is None:
        edge.literature_estimate.theta_hat = diff
        updated_fields.append("theta_hat")

    if not updated_fields:
        return None

    return {
        "method": "two_group_mean_difference_from_step1_notes",
        "group_means": [group_a, group_b],
        "difference": diff,
        "updated_fields": updated_fields,
    }


# ---------------------------------------------------------------------------
# Step 4B LLM proposal validation + application
# ---------------------------------------------------------------------------

# Effect-measure tags that imply theta_hat lives on the log scale.
_RATIO_MEASURES = {"HR", "OR", "RR", "IRR"}
# Equation types that imply theta_hat is on log scale (defensive backup
# when effect_measure is missing or ambiguous).
_RATIO_EQ_TYPES = {"E2"}

# How tightly the proposed theta_hat must agree with the proposed
# reported_effect_value once we've put both on the same scale.
_THETA_RATIO_TOL = 0.02
_THETA_DIFF_TOL = 0.001
# Slack for CI bracketing — accept tiny rounding-induced violations.
_CI_BRACKET_TOL = 0.01
_NON_SIGNIFICANT_MARKERS = (
    "not significant",
    "non-significant",
    "nonsignificant",
    "no significant",
    "ns",
)
_SIGNIFICANT_MARKERS = (
    "significant",
    "significantly",
    "bonferroni",
)


def _number_in_text(val: Any, text: str) -> bool:
    """Same numeric-traceability heuristic the audit uses."""
    if val is None:
        return True
    try:
        num = float(str(val).replace("−", "-").replace("–", "-"))
    except (ValueError, TypeError):
        if isinstance(val, str):
            return val.replace(" ", "") in text.replace(" ", "")
        return True

    candidates: set[str] = set()
    candidates.add(f"{num:.2f}")
    candidates.add(f"{num:.3f}")
    candidates.add(f"{num:.1f}")
    if not math.isfinite(num):
        return True
    if num == int(num) and abs(num) < 10_000:
        candidates.add(str(int(num)))
    if 0 < abs(num) < 1:
        candidates.add(f"{num:.2f}".lstrip("0"))
        candidates.add(f"{num:.3f}".lstrip("0"))
    if abs(num) >= 1:
        candidates.add(f"{num:g}")

    collapsed = text.replace(" ", "").replace("\n", "")
    return any(c in collapsed for c in candidates)


def _has_significance_policy_support(text: str) -> bool:
    """Return True when text supports the policy value p=0.001.

    A p-value of 0.001 may be a deliberate project-level encoding of
    significance-only wording, not a literal OCR value.
    """
    lower = (text or "").lower()
    if any(marker in lower for marker in _NON_SIGNIFICANT_MARKERS):
        return False
    return any(marker in lower for marker in _SIGNIFICANT_MARKERS)


def _is_policy_p_value(label: str, val: Any, proposal: Step4ReconstructionOutput) -> bool:
    """Return True for the significance-only p-value sentinel."""
    if label not in {"reported_p", "p_value"} or val is None:
        return False
    try:
        is_p001 = abs(float(val) - 0.001) <= 1e-12
    except (TypeError, ValueError):
        return False
    if not is_p001:
        return False
    return _has_significance_policy_support(
        " ".join(
            part
            for part in (proposal.evidence_text, proposal.calculation, proposal.method)
            if part
        )
    )


def _is_ratio_edge(edge: MinimalEdge) -> bool:
    """Determine whether this edge's theta_hat lives on log scale."""
    measure = (edge.equation_formula_reported.effect_measure or "").upper()
    if measure in _RATIO_MEASURES:
        return True
    if edge.equation_type in _RATIO_EQ_TYPES:
        return True
    return False


def _ci_brackets(
    point: float | None,
    ci: list[float | None] | None,
    *,
    tol: float = _CI_BRACKET_TOL,
) -> bool:
    """Return True if at least one CI bound exists and brackets the point.

    Both bounds must bracket if both are present. A single-sided CI is
    accepted if the present bound is on the correct side of the point.
    A fully-null CI is treated as 'no claim' and returns True.
    """
    if point is None or ci is None:
        return True
    lo, hi = (ci + [None, None])[:2]
    if lo is None and hi is None:
        return True
    if lo is not None and lo - tol > point:
        return False
    if hi is not None and hi + tol < point:
        return False
    if lo is not None and hi is not None and lo - tol > hi:
        return False
    return True


def validate_llm_reconstruction(
    edge: MinimalEdge,
    proposal: Step4ReconstructionOutput,
    ocr_text: str,
) -> tuple[bool, list[str]]:
    """Decide whether a Step 4B proposal is safe to apply.

    Returns
    -------
    (accepted, rejection_reasons)
        ``accepted=True`` only when every rule passed.
        ``rejection_reasons`` is a stable list of short codes the audit
        report can record (and is empty on accept).
    """
    reasons: list[str] = []

    if not proposal.can_reconstruct:
        reasons.append("llm_declined_can_reconstruct_false")
        return False, reasons

    if proposal.confidence == "low":
        reasons.append("low_confidence")

    if not (proposal.evidence_text or "").strip():
        reasons.append("missing_evidence_text")

    # Every digit appearing in evidence_text must be findable in OCR.
    evidence_numbers = re.findall(r"-?\d+(?:\.\d+)?", proposal.evidence_text or "")
    for num_str in evidence_numbers:
        if not _number_in_text(num_str, ocr_text):
            reasons.append(f"evidence_number_not_in_ocr:{num_str}")

    # Proposed numeric values: directly-reported values must trace to OCR,
    # but *derived* values (e.g. mean differences computed from group means)
    # may legitimately not appear in OCR. We allow that only when the LLM
    # showed its work in the ``calculation`` field.
    calculation_provided = bool((proposal.calculation or "").strip())
    numeric_proposals: list[tuple[str, Any]] = [
        ("reported_effect_value", proposal.reported_effect_value),
        ("reported_p", proposal.reported_p),
        ("p_value", proposal.p_value),
    ]
    if proposal.reported_ci:
        for i, bound in enumerate(proposal.reported_ci):
            numeric_proposals.append((f"reported_ci[{i}]", bound))
    for label, val in numeric_proposals:
        if val is None:
            continue
        if _number_in_text(val, ocr_text):
            continue
        if _is_policy_p_value(label, val, proposal):
            continue
        if not calculation_provided:
            reasons.append(
                f"value_not_in_ocr_and_no_calculation:{label}={val}"
            )

    # Theta-hat / reported-effect-value scale consistency.
    is_ratio = _is_ratio_edge(edge)
    rev = proposal.reported_effect_value
    theta = proposal.theta_hat
    if rev is not None and theta is not None:
        if is_ratio:
            if rev > 0:
                expected = math.log(rev)
                if abs(theta - expected) > _THETA_RATIO_TOL:
                    reasons.append(
                        f"scale_mismatch_ratio:theta={theta},expected_log={expected:.4f},rev={rev}"
                    )
            else:
                reasons.append(f"non_positive_ratio_value:rev={rev}")
        else:
            if abs(theta - rev) > _THETA_DIFF_TOL:
                reasons.append(
                    f"scale_mismatch_difference:theta={theta},rev={rev}"
                )

    # CI scale: reported_ci on natural scale must bracket reported_effect_value.
    if not _ci_brackets(rev, list(proposal.reported_ci or [])):
        reasons.append(
            f"reported_ci_does_not_bracket:rev={rev},ci={list(proposal.reported_ci or [])}"
        )

    # CI scale: ci on theta-scale must bracket theta_hat.
    if not _ci_brackets(theta, list(proposal.ci or [])):
        reasons.append(
            f"theta_ci_does_not_bracket:theta={theta},ci={list(proposal.ci or [])}"
        )

    # Consistency with values already on the edge.
    # Step 4B is allowed to FILL empty fields, but a proposal that disagrees
    # with a value that's already present means apply() would create a mixed
    # half-old / half-new edge — reject the whole proposal in that case.
    existing_rev = edge.equation_formula_reported.reported_effect_value
    if (
        existing_rev is not None
        and rev is not None
        and abs(existing_rev - rev) > _THETA_DIFF_TOL
    ):
        reasons.append(
            f"contradicts_existing_reported_effect_value:existing={existing_rev},proposed={rev}"
        )

    existing_p = edge.equation_formula_reported.reported_p
    if (
        existing_p is not None
        and proposal.reported_p is not None
        and abs(existing_p - proposal.reported_p) > _THETA_DIFF_TOL
    ):
        reasons.append(
            f"contradicts_existing_reported_p:existing={existing_p},proposed={proposal.reported_p}"
        )

    return (not reasons), reasons


def apply_llm_reconstruction(
    edge: MinimalEdge,
    proposal: Step4ReconstructionOutput,
) -> list[str]:
    """Apply a *validated* proposal to ``edge`` in place.

    Only fields that were previously empty are filled — we never
    overwrite existing values, so a proposal that happens to disagree
    with a Step 4A-derived value cannot silently overwrite it.

    Returns the list of edge field paths that were updated.
    """
    updated: list[str] = []

    efr = edge.equation_formula_reported
    le = edge.literature_estimate

    if efr.reported_effect_value is None and proposal.reported_effect_value is not None:
        efr.reported_effect_value = proposal.reported_effect_value
        updated.append("equation_formula_reported.reported_effect_value")

    if (
        efr.reported_ci is None
        or all(b is None for b in efr.reported_ci)
    ) and proposal.reported_ci and any(b is not None for b in proposal.reported_ci):
        efr.reported_ci = list(proposal.reported_ci)
        updated.append("equation_formula_reported.reported_ci")

    if efr.reported_p is None and proposal.reported_p is not None:
        efr.reported_p = proposal.reported_p
        updated.append("equation_formula_reported.reported_p")

    if le.theta_hat is None and proposal.theta_hat is not None:
        le.theta_hat = proposal.theta_hat
        updated.append("literature_estimate.theta_hat")

    if (
        le.ci is None
        or all(b is None for b in le.ci)
    ) and proposal.ci and any(b is not None for b in proposal.ci):
        le.ci = list(proposal.ci)
        updated.append("literature_estimate.ci")

    if le.p_value is None and proposal.p_value is not None:
        le.p_value = proposal.p_value
        updated.append("literature_estimate.p_value")

    return updated
