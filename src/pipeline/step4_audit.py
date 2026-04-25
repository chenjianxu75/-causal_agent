"""Step 4 – reduced audit with auto-fix and optional LLM reconstruction.

Per PLAN.md §Step 4 Phase A the audit performs deterministic checks
and auto-fixes on each edge:

**Checks:**
1. Numeric hallucination — ``reported_effect_value`` / ``reported_ci``
   must appear in OCR text
2. ``reported_effect_value ↔ theta_hat`` scale consistency
3. ``reported_ci ↔ theta_hat`` logical consistency (CI should bracket
   the point estimate on the reported scale)
4. ``equation_formula_reported.model_type == literature_estimate.model``
5. ``top-level equation_type == literature_estimate.equation_type``
6. ``p_value`` normalization (string → float)
7. Cross-edge theta duplication detection
8. Extra-field cleanup (no fields outside the 7-field schema)

**Auto-fixes:**
- ``nullify`` hallucinated numeric values
- ``clear_ci_and_effect`` when CI is logically inconsistent
- ``normalize_p`` string p-values to float
- Strip non-whitelist fields

Phase B (LLM reconstruction) is optional and disabled by default. When
enabled, it only proposes missing quantitative values; deterministic
validation still decides whether the proposal can be applied.

Writes ``step4_audit.json``.
Returns the **kept** edge list (does NOT modify step2_edges.json;
final output goes to edges.json via Step 17 final schema enforcement).
"""

from __future__ import annotations

import json
import logging
import math
from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.executors.codex_runner import CodexConfig
from src.pipeline.quant_reconstruct import (
    apply_llm_reconstruction,
    quantitative_status,
    reconstruct_difference_from_means,
    validate_llm_reconstruction,
)
from src.pipeline.step4_llm_reconstruct import (
    run_step4_llm_reconstruction,
    should_attempt_llm_reconstruction,
)
from src.validation.models import (
    MinimalEdge,
    Step1Output,
    Step1_5Output,
    Step4ReconstructionOutput,
)

logger = logging.getLogger(__name__)

_RESULT_FILE = "step4_audit.json"

# Ratio equation types where theta_hat is on log scale
_RATIO_EQ_TYPES = {"E2"}
# Ratio effect measures where reported value is on natural scale
_RATIO_MEASURES = {"HR", "OR", "RR", "IRR"}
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


# ---------------------------------------------------------------------------
# Numeric hallucination check
# ---------------------------------------------------------------------------

def _number_in_text(val: Any, text: str) -> bool:
    """Check whether a numeric value appears in the collapsed OCR text."""
    if val is None:
        return True

    try:
        num = float(str(val).replace("\u2212", "-").replace("\u2013", "-"))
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


# ---------------------------------------------------------------------------
# Individual audit checks + fixes
# ---------------------------------------------------------------------------

def _has_significance_policy_support(
    *,
    step1_edge: Any | None,
    ocr_text: str,
) -> bool:
    """Return True when p=0.001 is supported by significance-only evidence.

    The project policy intentionally maps clear significance wording without a
    concrete p-value to ``0.001``. That policy value is not a hallucination even
    though the literal number may not appear in OCR.
    """
    if step1_edge is not None:
        if getattr(step1_edge, "significant", None) is True:
            return True
        raw_p = getattr(step1_edge, "p_value", None)
        if isinstance(raw_p, str):
            lower = raw_p.lower()
            if any(marker in lower for marker in _NON_SIGNIFICANT_MARKERS):
                return False
            if any(marker in lower for marker in _SIGNIFICANT_MARKERS):
                return True

    lower_ocr = ocr_text.lower()
    if any(marker in lower_ocr for marker in _NON_SIGNIFICANT_MARKERS):
        return False
    return any(marker in lower_ocr for marker in _SIGNIFICANT_MARKERS)


def _audit_hallucination(
    edge: MinimalEdge,
    ocr_text: str,
    *,
    step1_edge: Any | None = None,
) -> list[dict[str, Any]]:
    """Check reported_effect_value and reported_ci against OCR text.
    Returns issues list. Auto-fix: nullify values not found."""
    issues: list[dict[str, Any]] = []
    efr = edge.equation_formula_reported

    # reported_effect_value
    if efr.reported_effect_value is not None:
        if not _number_in_text(efr.reported_effect_value, ocr_text):
            issues.append({
                "check": "hallucination_reported_effect_value",
                "edge_id": edge.edge_id,
                "value": efr.reported_effect_value,
                "fix": "nullify",
            })
            efr.reported_effect_value = None

    # reported_ci
    if efr.reported_ci:
        for i, bound in enumerate(efr.reported_ci):
            if bound is not None and not _number_in_text(bound, ocr_text):
                label = "ci_lower" if i == 0 else "ci_upper"
                issues.append({
                    "check": f"hallucination_{label}",
                    "edge_id": edge.edge_id,
                    "value": bound,
                    "fix": "nullify",
                })
                efr.reported_ci[i] = None

    # reported_p
    if efr.reported_p is not None:
        if not _number_in_text(efr.reported_p, ocr_text):
            if (
                abs(float(efr.reported_p) - 0.001) <= 1e-12
                and _has_significance_policy_support(
                    step1_edge=step1_edge,
                    ocr_text=ocr_text,
                )
            ):
                return issues
            issues.append({
                "check": "hallucination_reported_p",
                "edge_id": edge.edge_id,
                "value": efr.reported_p,
                "fix": "nullify",
            })
            efr.reported_p = None

    return issues


def _is_crude_ir_text(text: str) -> bool:
    lower = (text or "").lower()
    if "incidence rate ratio" in lower or "rate ratio" in lower or "irr" in lower:
        return False
    has_rate = "incidence rate" in lower or "incidence per" in lower
    has_person_time = (
        "person-year" in lower
        or "person year" in lower
        or "per 1000" in lower
        or "per 1,000" in lower
    )
    return has_rate and has_person_time


def _is_crude_ir_edge(edge: MinimalEdge, step1_edge: Any | None) -> bool:
    """Detect descriptive incidence-rate rows that must not be Cox/HR."""
    if step1_edge is not None:
        step1_scale = (getattr(step1_edge, "effect_scale", None) or "").strip().upper()
        if step1_scale == "IR":
            return True
        if step1_scale == "IRR":
            return False
        step1_text = " ".join(
            str(part)
            for part in (
                getattr(step1_edge, "effect_scale", None),
                getattr(step1_edge, "statistical_method", None),
                getattr(step1_edge, "Y", None),
                getattr(step1_edge, "source", None),
                getattr(step1_edge, "notes", None),
            )
            if part
        )
        if _is_crude_ir_text(step1_text):
            return True

    efr = edge.equation_formula_reported
    measure = (efr.effect_measure or "").strip().lower()
    if measure in {"ir", "incidence rate", "incidence rate per 1000 person-years"}:
        return True

    edge_text = " ".join(
        part
        for part in (
            efr.effect_measure,
            efr.Y,
            efr.equation,
            edge.equation_formula.formula,
        )
        if part
    )
    return _is_crude_ir_text(edge_text)


def _descriptive_ir_formula(edge: MinimalEdge) -> str:
    x_label = (
        edge.equation_formula_reported.X
        or edge.edge_id
    )
    safe_x = "".join(ch if ch.isalnum() else "_" for ch in x_label)[:40].strip("_")
    safe_x = safe_x or "X"
    return f"IR_{safe_x} = events_{safe_x} / person_years_{safe_x} * 1000"


def _audit_crude_ir_semantics(
    edge: MinimalEdge,
    *,
    step1_edge: Any | None,
) -> list[dict[str, Any]]:
    """Repair crude incidence rates that were incorrectly wrapped as Cox/HR.

    This is a deterministic semantic fix: Table rows reporting incidence
    per person-time are descriptive rates, not Cox coefficients. They stay
    on identity scale and must not use do()/Cox/HR/log wrapping.
    """
    if not _is_crude_ir_edge(edge, step1_edge):
        return []

    efr = edge.equation_formula_reported
    le = edge.literature_estimate
    updated_fields: list[str] = []

    reported_value = efr.reported_effect_value
    if reported_value is None and step1_edge is not None:
        reported_value = getattr(step1_edge, "estimate", None)
        if reported_value is not None:
            efr.reported_effect_value = reported_value
            updated_fields.append("equation_formula_reported.reported_effect_value")

    if (not efr.reported_ci or all(v is None for v in efr.reported_ci)) and step1_edge is not None:
        step1_ci = getattr(step1_edge, "ci", None)
        if step1_ci and any(v is not None for v in step1_ci):
            efr.reported_ci = list(step1_ci)
            updated_fields.append("equation_formula_reported.reported_ci")

    formula = _descriptive_ir_formula(edge)

    replacements = {
        "equation_type": "E1",
        "literature_estimate.equation_type": "E1",
        "literature_estimate.model": "descriptive_rate",
        "equation_formula_reported.model_type": "descriptive_rate",
        "equation_formula_reported.link_function": "identity",
        "equation_formula_reported.effect_measure": "IR",
        "equation_formula.formula": formula,
        "literature_estimate.equation_formula": formula,
        "equation_formula_reported.equation": formula,
        "literature_estimate.adjustment_set": [],
        "equation_formula_reported.Z": [],
        "literature_estimate.grade": "C",
    }

    if edge.equation_type != "E1":
        edge.equation_type = "E1"
        updated_fields.append("equation_type")
    if le.equation_type != "E1":
        le.equation_type = "E1"
        updated_fields.append("literature_estimate.equation_type")
    if le.model != "descriptive_rate":
        le.model = "descriptive_rate"
        updated_fields.append("literature_estimate.model")
    if efr.model_type != "descriptive_rate":
        efr.model_type = "descriptive_rate"
        updated_fields.append("equation_formula_reported.model_type")
    if efr.link_function != "identity":
        efr.link_function = "identity"
        updated_fields.append("equation_formula_reported.link_function")
    if efr.effect_measure != "IR":
        efr.effect_measure = "IR"
        updated_fields.append("equation_formula_reported.effect_measure")
    if edge.equation_formula.formula != formula:
        edge.equation_formula.formula = formula
        updated_fields.append("equation_formula.formula")
    if le.equation_formula != formula:
        le.equation_formula = formula
        updated_fields.append("literature_estimate.equation_formula")
    if efr.equation != formula:
        efr.equation = formula
        updated_fields.append("equation_formula_reported.equation")
    if le.adjustment_set:
        le.adjustment_set = []
        updated_fields.append("literature_estimate.adjustment_set")
    if efr.Z:
        efr.Z = []
        updated_fields.append("equation_formula_reported.Z")
    if le.grade != "C":
        le.grade = "C"
        updated_fields.append("literature_estimate.grade")

    if reported_value is not None and le.theta_hat != reported_value:
        le.theta_hat = reported_value
        updated_fields.append("literature_estimate.theta_hat")
    if efr.reported_ci and any(v is not None for v in efr.reported_ci):
        if le.ci != list(efr.reported_ci):
            le.ci = list(efr.reported_ci)
            updated_fields.append("literature_estimate.ci")

    if not updated_fields:
        return []

    return [{
        "check": "crude_incidence_rate_semantics",
        "edge_id": edge.edge_id,
        "fix": "repair_descriptive_rate",
        "updated_fields": updated_fields,
        "replacement_semantics": replacements,
        "message": "Crude incidence rate per person-time repaired to descriptive-rate identity scale.",
    }]


def _audit_scale_consistency(edge: MinimalEdge) -> list[dict[str, Any]]:
    """Check reported_effect_value ↔ theta_hat scale consistency.
    For ratio measures: theta_hat ≈ log(reported_effect_value)."""
    issues: list[dict[str, Any]] = []
    le = edge.literature_estimate
    efr = edge.equation_formula_reported

    if le.theta_hat is None or efr.reported_effect_value is None:
        return issues

    effect_measure = (efr.effect_measure or "").upper()
    is_ratio = effect_measure in _RATIO_MEASURES or edge.equation_type in _RATIO_EQ_TYPES

    if is_ratio:
        rev = efr.reported_effect_value
        if rev > 0:
            expected_theta = math.log(rev)
            if abs(le.theta_hat - expected_theta) > 0.01:
                issues.append({
                    "check": "scale_consistency",
                    "edge_id": edge.edge_id,
                    "theta_hat": le.theta_hat,
                    "expected_log": round(expected_theta, 4),
                    "reported_effect_value": rev,
                    "message": (
                        f"theta_hat={le.theta_hat:.4f} but "
                        f"log({rev})={expected_theta:.4f}"
                    ),
                })
    else:
        # For difference measures, theta_hat should == reported_effect_value
        if abs(le.theta_hat - efr.reported_effect_value) > 0.001:
            issues.append({
                "check": "scale_consistency",
                "edge_id": edge.edge_id,
                "theta_hat": le.theta_hat,
                "reported_effect_value": efr.reported_effect_value,
                "message": (
                    f"theta_hat={le.theta_hat} ≠ "
                    f"reported_effect_value={efr.reported_effect_value}"
                ),
            })

    return issues


def _audit_ci_logic(edge: MinimalEdge) -> list[dict[str, Any]]:
    """Check CI brackets the point estimate on reported scale.
    Auto-fix: clear_ci_and_effect if logically inconsistent."""
    issues: list[dict[str, Any]] = []
    efr = edge.equation_formula_reported

    if efr.reported_effect_value is None:
        return issues

    ci = efr.reported_ci
    if ci is None or len(ci) != 2:
        return issues

    lo, hi = ci[0], ci[1]
    if lo is None or hi is None:
        return issues

    rev = efr.reported_effect_value

    # CI lower should be ≤ point estimate ≤ CI upper
    if lo > rev or hi < rev:
        issues.append({
            "check": "ci_logic",
            "edge_id": edge.edge_id,
            "reported_effect_value": rev,
            "ci": [lo, hi],
            "fix": "clear_ci_and_effect",
            "message": f"CI [{lo}, {hi}] does not bracket estimate {rev}",
        })
        # Auto-fix: clear
        efr.reported_ci = [None, None]
        efr.reported_effect_value = None

    # CI lower should be < CI upper
    if lo is not None and hi is not None and lo > hi:
        issues.append({
            "check": "ci_bounds_order",
            "edge_id": edge.edge_id,
            "ci": [lo, hi],
            "fix": "clear_ci_and_effect",
            "message": f"CI lower ({lo}) > CI upper ({hi})",
        })
        efr.reported_ci = [None, None]

    return issues


def _audit_model_type_sync(edge: MinimalEdge) -> list[dict[str, Any]]:
    """equation_formula_reported.model_type should match literature_estimate.model."""
    issues: list[dict[str, Any]] = []
    efr_model = (edge.equation_formula_reported.model_type or "").lower().strip()
    le_model = (edge.literature_estimate.model or "").lower().strip()

    if efr_model and le_model and efr_model != le_model:
        # Not an auto-fix — just flag
        issues.append({
            "check": "model_type_sync",
            "edge_id": edge.edge_id,
            "efr_model_type": edge.equation_formula_reported.model_type,
            "le_model": edge.literature_estimate.model,
            "message": f"model_type '{efr_model}' ≠ model '{le_model}'",
        })
    return issues


def _audit_equation_type_sync(edge: MinimalEdge) -> list[dict[str, Any]]:
    """top-level equation_type must == literature_estimate.equation_type.
    Auto-fix: force sync to top-level."""
    issues: list[dict[str, Any]] = []
    if edge.equation_type != edge.literature_estimate.equation_type:
        issues.append({
            "check": "equation_type_sync",
            "edge_id": edge.edge_id,
            "top_level": edge.equation_type,
            "le_level": edge.literature_estimate.equation_type,
            "fix": "sync_to_top_level",
        })
        edge.literature_estimate.equation_type = edge.equation_type
    return issues


def _audit_normalize_p(edge: MinimalEdge) -> list[dict[str, Any]]:
    """Normalize p_value to float if it's a string.
    '<0.001' → 0.001, significance-only wording → 0.001, otherwise null."""
    issues: list[dict[str, Any]] = []
    le = edge.literature_estimate

    def _normalize_p_like(value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        text = str(value).strip()
        cleaned = text.lstrip("<>≤≥ ").strip()
        try:
            return float(cleaned)
        except ValueError:
            lower = text.lower()
            if any(marker in lower for marker in _NON_SIGNIFICANT_MARKERS):
                return None
            if any(marker in lower for marker in _SIGNIFICANT_MARKERS):
                return 0.001
            return None

    if le.p_value is not None and isinstance(le.p_value, str):
        original = le.p_value
        normalized = _normalize_p_like(le.p_value)
        if normalized is not None:
            le.p_value = normalized
            issues.append({
                "check": "normalize_p",
                "edge_id": edge.edge_id,
                "original": original,
                "normalized": le.p_value,
                "fix": "normalize_p",
            })
        else:
            issues.append({
                "check": "normalize_p_failed",
                "edge_id": edge.edge_id,
                "original": original,
                "fix": "nullify",
            })
            le.p_value = None

    # Also check reported_p
    efr = edge.equation_formula_reported
    if efr.reported_p is not None and isinstance(efr.reported_p, str):
        normalized = _normalize_p_like(efr.reported_p)
        if normalized is not None:
            efr.reported_p = normalized
        else:
            efr.reported_p = None

    return issues


def _audit_cross_edge_theta_duplication(
    edges: list[MinimalEdge],
) -> list[dict[str, Any]]:
    """Detect edges with identical theta_hat values (likely copy-paste)."""
    issues: list[dict[str, Any]] = []
    theta_map: dict[float, list[str]] = {}
    for e in edges:
        theta = e.literature_estimate.theta_hat
        if theta is not None:
            theta_map.setdefault(theta, []).append(e.edge_id)
    for theta, eids in theta_map.items():
        if len(eids) > 1:
            issues.append({
                "check": "cross_edge_theta_duplication",
                "theta_hat": theta,
                "edge_ids": eids,
                "message": f"theta_hat={theta} shared by {len(eids)} edges",
            })
    return issues


def _step1_edge_id(step1_edge: Any) -> str | None:
    """Read the persisted Step 1 edge_id from an extra-allowed model."""
    return getattr(step1_edge, "edge_id", None) or step1_edge.__dict__.get("edge_id")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@dataclass
class _EdgeAuditState:
    """Per-edge bookkeeping carried from Phase 1 → Phase 2 → Phase 3."""

    edge: MinimalEdge
    edge_issues: list[dict[str, Any]] = field(default_factory=list)
    status_before: str = "missing_theta"
    step1_edge: Any = None
    preval: Any = None
    reconstruction_result: dict[str, Any] | None = None
    # LLM bookkeeping — set in Phase 1 (skip path) or Phase 2 (eligible).
    llm_attempted: bool = False
    llm_skip_reason: str | None = None


def run_step4(
    *,
    edges: list[MinimalEdge],
    step1_output: Step1Output,
    step1_5_output: Step1_5Output,
    ocr_text: str,
    doc_dir: Path,
    enable_llm_audit: bool = False,
    config: CodexConfig | None = None,
    edge_workers: int = 1,
) -> tuple[list[MinimalEdge], dict[str, Any]]:
    """Run Step 4 reduced audit with auto-fix.

    Parameters
    ----------
    edges : list[MinimalEdge]
        The edges from Step 3.
    step1_output : Step1Output
        Step 1 output, used for OCR-grounded deterministic reconstruction.
    step1_5_output : Step1_5Output
        Step 1.5 output, used to align reconstruction with prevalidation.
    ocr_text : str
        Full OCR text for hallucination check.
    doc_dir : Path
        Per-document output directory.
    enable_llm_audit : bool
        If True, run optional Phase B LLM reconstruction for eligible
        missing-theta edges. The proposal must still pass deterministic
        validation before it is applied.

    Returns
    -------
    tuple[list[MinimalEdge], dict[str, Any]]
        (fixed_edges, audit_report)
    """
    logger.info("[Step 4] Auditing %d edge(s) …", len(edges))

    all_issues: list[dict[str, Any]] = []
    fixes_applied = 0
    kept_edges: list[MinimalEdge] = []
    dropped_edges: list[str] = []
    edge_decisions: list[dict[str, Any]] = []
    status_counts_before = {
        "missing_theta": 0,
        "theta_without_ci": 0,
        "quantified": 0,
    }
    status_counts_after = {
        "missing_theta": 0,
        "theta_without_ci": 0,
        "quantified": 0,
    }

    step1_by_edge_id = {
        edge_id: step1_edge
        for step1_edge in step1_output.edges
        if (edge_id := _step1_edge_id(step1_edge))
    }
    preval_by_index = {
        rec.edge_index: rec for rec in step1_5_output.records
    }

    # ── Phase 1 (serial): rule audit + rule reconstruction + LLM eligibility ──
    edge_states: list[_EdgeAuditState] = []
    eligible_for_llm: list[int] = []  # indices into edge_states

    for idx, edge in enumerate(edges):
        edge_issues: list[dict[str, Any]] = []
        status_before = quantitative_status(edge)
        status_counts_before[status_before] += 1
        step1_edge = step1_by_edge_id.get(edge.edge_id)
        edge_issues.extend(
            _audit_hallucination(edge, ocr_text, step1_edge=step1_edge)
        )
        edge_issues.extend(
            _audit_crude_ir_semantics(edge, step1_edge=step1_edge)
        )
        edge_issues.extend(_audit_scale_consistency(edge))
        edge_issues.extend(_audit_ci_logic(edge))
        edge_issues.extend(_audit_model_type_sync(edge))
        edge_issues.extend(_audit_equation_type_sync(edge))
        edge_issues.extend(_audit_normalize_p(edge))

        reconstruction_result: dict[str, Any] | None = None
        preval = None
        if step1_edge is not None:
            preval = preval_by_index.get(step1_edge.edge_index)
            reconstruction_result = reconstruct_difference_from_means(
                edge=edge,
                step1_edge=step1_edge,
                preval=preval,
            )
            if reconstruction_result is not None:
                edge_issues.append({
                    "check": "reconstruct_quantitative_effect",
                    "edge_id": edge.edge_id,
                    "fix": "reconstruct",
                    **reconstruction_result,
                })

        state = _EdgeAuditState(
            edge=edge,
            edge_issues=edge_issues,
            status_before=status_before,
            step1_edge=step1_edge,
            preval=preval,
            reconstruction_result=reconstruction_result,
        )
        edge_states.append(state)

        # LLM eligibility — decided now so Phase 2 only sees eligible edges.
        if quantitative_status(edge) != "missing_theta":
            continue
        if not enable_llm_audit:
            state.llm_skip_reason = "step4_llm_disabled"
            continue
        if config is None:
            state.llm_skip_reason = "codex_config_missing"
            continue
        if step1_edge is None:
            state.llm_skip_reason = "step1_edge_missing"
            continue
        attempt, skip_reason = should_attempt_llm_reconstruction(edge, step1_edge)
        if not attempt:
            state.llm_skip_reason = skip_reason or "trigger_not_met"
            continue
        state.llm_attempted = True
        eligible_for_llm.append(idx)

    # ── Phase 2 (parallel): LLM reconstruction calls for eligible edges ──
    proposals: dict[int, Step4ReconstructionOutput] = {}
    proposal_errors: dict[int, str] = {}

    if eligible_for_llm:
        workers = max(1, edge_workers)
        logger.info(
            "[Step 4B] Reconstructing %d edge(s) (edge_workers=%d) …",
            len(eligible_for_llm), workers,
        )

        def _llm_one(state_idx: int) -> tuple[int, Step4ReconstructionOutput | None, str | None]:
            state = edge_states[state_idx]
            proposal, error = run_step4_llm_reconstruction(
                edge=state.edge,
                step1_edge=state.step1_edge,
                preval=state.preval,
                ocr_text=ocr_text,
                doc_dir=doc_dir,
                config=config,
            )
            return state_idx, proposal, error

        with futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="step4b-edge",
        ) as pool:
            future_to_idx = {pool.submit(_llm_one, i): i for i in eligible_for_llm}
            for future in futures.as_completed(future_to_idx):
                state_idx = future_to_idx[future]
                try:
                    _, proposal, error = future.result()
                except Exception as exc:  # noqa: BLE001 — worker isolation
                    logger.exception(
                        "[Step 4B] Worker raised for edge %s: %s",
                        edge_states[state_idx].edge.edge_id, exc,
                    )
                    proposal_errors[state_idx] = (
                        f"worker_exception: {type(exc).__name__}"
                    )
                    continue
                if proposal is None:
                    proposal_errors[state_idx] = error or "codex_call_failed"
                else:
                    proposals[state_idx] = proposal

    # ── Phase 3 (serial): validate / apply / retention in original order ──
    for idx, state in enumerate(edge_states):
        edge = state.edge
        edge_issues = state.edge_issues

        llm_result_dict: dict[str, Any] | None = None
        llm_accepted = False
        llm_rejected_reasons: list[str] = []

        if not state.llm_attempted and state.llm_skip_reason:
            llm_rejected_reasons.append(state.llm_skip_reason)
        elif state.llm_attempted:
            if idx in proposals:
                proposal = proposals[idx]
                llm_result_dict = proposal.model_dump()
                accepted, reject_reasons = validate_llm_reconstruction(
                    edge, proposal, ocr_text,
                )
                if accepted:
                    updated = apply_llm_reconstruction(edge, proposal)
                    llm_accepted = True
                    edge_issues.append({
                        "check": "llm_reconstruction_applied",
                        "edge_id": edge.edge_id,
                        "fix": "llm_reconstruct",
                        "method": proposal.method,
                        "confidence": proposal.confidence,
                        "updated_fields": updated,
                    })
                else:
                    llm_rejected_reasons.extend(reject_reasons)
                    edge_issues.append({
                        "check": "llm_reconstruction_rejected",
                        "edge_id": edge.edge_id,
                        "rejected_reasons": reject_reasons,
                        "confidence": proposal.confidence,
                    })
            else:
                llm_rejected_reasons.append(
                    proposal_errors.get(idx, "codex_call_failed")
                )

        status_after = quantitative_status(edge)
        status_counts_after[status_after] += 1
        grade_adjustment: dict[str, str | None] | None = None
        final_decision = "keep"

        if status_after == "missing_theta":
            final_decision = "drop_missing_theta"
            dropped_edges.append(edge.edge_id)
            edge_issues.append({
                "check": "quantitative_retention",
                "edge_id": edge.edge_id,
                "quantitative_status_after": status_after,
                "fix": "drop_edge_missing_theta",
                "message": "Edge lacks theta_hat after deterministic reconstruction and is dropped",
            })
        else:
            if status_after == "theta_without_ci":
                original_grade = edge.literature_estimate.grade
                if original_grade != "C":
                    edge.literature_estimate.grade = "C"
                    grade_adjustment = {"from": original_grade, "to": "C"}
                    edge_issues.append({
                        "check": "quantitative_retention",
                        "edge_id": edge.edge_id,
                        "quantitative_status_after": status_after,
                        "fix": "force_grade_C_missing_ci",
                        "original_grade": original_grade,
                        "new_grade": "C",
                        "message": "theta_hat exists but CI is missing; downgrading grade to C",
                    })
                final_decision = "keep_grade_C_missing_ci"
            kept_edges.append(edge)

        fixes_applied += sum(1 for i in edge_issues if "fix" in i)
        all_issues.extend(edge_issues)
        edge_decisions.append({
            "edge_id": edge.edge_id,
            "quantitative_status_before": state.status_before,
            "quantitative_status_after": status_after,
            "reconstruction": state.reconstruction_result,
            "grade_adjustment": grade_adjustment,
            "final_decision": final_decision,
            "llm_reconstruction_attempted": state.llm_attempted,
            "llm_reconstruction_result": llm_result_dict,
            "llm_reconstruction_accepted": llm_accepted,
            "llm_reconstruction_rejected_reasons": llm_rejected_reasons,
        })

    # Cross-edge checks
    cross_issues = _audit_cross_edge_theta_duplication(kept_edges)
    all_issues.extend(cross_issues)

    # 4B summary (always present so the report is shape-stable)
    llm_attempted_count = sum(
        1 for d in edge_decisions if d["llm_reconstruction_attempted"]
    )
    llm_accepted_count = sum(
        1 for d in edge_decisions if d["llm_reconstruction_accepted"]
    )
    llm_audit_result: dict[str, Any] = {
        "enabled": enable_llm_audit,
        "attempted": llm_attempted_count,
        "accepted": llm_accepted_count,
        "rejected": llm_attempted_count - llm_accepted_count,
    }
    if enable_llm_audit and config is None:
        logger.warning(
            "[Step 4] --enable-step4-llm is set but no CodexConfig was "
            "passed; Step 4B will be skipped on every edge."
        )

    report = {
        "total_edges": len(edges),
        "kept_edges": len(kept_edges),
        "dropped_edges": len(dropped_edges),
        "dropped_edge_ids": dropped_edges,
        "quantitative_status_counts_before": status_counts_before,
        "quantitative_status_counts_after": status_counts_after,
        "total_issues": len(all_issues),
        "fixes_applied": fixes_applied,
        "issues": all_issues,
        "edge_decisions": edge_decisions,
        "llm_audit": llm_audit_result,
    }

    # Persist
    doc_dir.mkdir(parents=True, exist_ok=True)
    result_path = doc_dir / _RESULT_FILE
    result_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "[Step 4] Done: %d issue(s), %d auto-fix(es), kept=%d, dropped=%d",
        len(all_issues), fixes_applied, len(kept_edges), len(dropped_edges),
    )
    return kept_edges, report
