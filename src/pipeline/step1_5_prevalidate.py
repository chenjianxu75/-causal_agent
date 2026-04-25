"""Step 1.5 – deterministic prevalidation.

Ported from ``OLD/causal_agent/src/edge_prevalidator.py`` and adapted
to use the new project's Pydantic models.

This stage is **pure deterministic logic** — no LLM call.  For each
edge from Step 1 it derives:

- ``equation_type`` (E1–E6)
- ``model`` (Cox / logistic / linear / …)
- ``mu`` (family / type / scale)
- ``formula_skeleton``
- ``theta_hat`` and ``ci`` on the correct scale (log for ratios)
- ``hard_check`` results (numeric traceability to OCR text)

The output is the **deterministic truth source** that overrides Step 2's
model extraction for the listed fields (PLAN.md §Step 1.5 覆盖优先级).

Writes ``step1_5_prevalidation.json``.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.validation.models import (
    HardCheckResult,
    MuCore,
    PrevalidationRecord,
    Step1Edge,
    Step1Output,
    Step1_5Output,
)

logger = logging.getLogger(__name__)

_RESULT_FILE = "step1_5_prevalidation.json"

# ── Constants ─────────────────────────────────────────────────────────

MAX_VAL = 10_000_000

EFFECT_SCALE_TO_EQUATION_TYPE: Dict[str, str] = {
    "HR": "E2",
    "OR": "E1",
    "RR": "E1",
    "IR": "E1",
    "MD": "E1",
    "beta": "E1",
    "BETA": "E1",
    "SMD": "E1",
    "RD": "E1",
    "IRR": "E1",
}

EQUATION_TYPE_TO_MODEL: Dict[str, str] = {
    "E1_OR": "logistic",
    "E1_RR": "logistic",
    "E1_beta": "linear",
    "E1_BETA": "linear",
    "E1_MD": "linear",
    "E1_IR": "descriptive_rate",
    "E1_SMD": "linear",
    "E1_RD": "linear",
    "E1_IRR": "poisson",
    "E2_HR": "Cox",
    "E2_RR": "Cox",
}

EFFECT_SCALE_TO_MU: Dict[str, Dict[str, str]] = {
    "HR":   {"family": "ratio",      "type": "logHR",  "scale": "log"},
    "OR":   {"family": "ratio",      "type": "logOR",  "scale": "log"},
    "RR":   {"family": "ratio",      "type": "logRR",  "scale": "log"},
    "IR":   {"family": "difference", "type": "IR",     "scale": "identity"},
    "MD":   {"family": "difference", "type": "MD",     "scale": "identity"},
    "beta": {"family": "difference", "type": "BETA",   "scale": "identity"},
    "BETA": {"family": "difference", "type": "BETA",   "scale": "identity"},
    "SMD":  {"family": "difference", "type": "SMD",    "scale": "identity"},
    "RD":   {"family": "difference", "type": "RD",     "scale": "identity"},
    "IRR":  {"family": "ratio",      "type": "logRR",  "scale": "log"},
}

RATIO_SCALES = {"HR", "OR", "RR", "IRR"}

# Method → (equation_type, model)
METHOD_TO_EQ: Dict[str, Tuple[str, str]] = {
    "cox":       ("E2", "Cox"),
    "logistic":  ("E1", "logistic"),
    "linear":    ("E1", "linear"),
    "poisson":   ("E1", "poisson"),
    "lmm":       ("E3", "LMM"),
    "gee":       ("E3", "GEE"),
    "t-test":    ("E1", "linear"),
    "ancova":    ("E1", "ANCOVA"),
    "mr_ivw":    ("E1", "IVW"),
    "km":        ("E2", "KM"),
    "mediation": ("E4", "mediation"),
    "descriptive_rate": ("E1", "descriptive_rate"),
}

# Keyword sets for special equation type detection
MEDIATION_KEYWORDS = {
    "mediation", "indirect effect", "direct effect", "acme", "ade",
    "mediator", "mediating", "path analysis", "structural equation",
}

INTERACTION_KEYWORDS = {
    "interaction", "modifier", "factorial", "joint effect",
    "effect modification", "multiplicative", "additive interaction",
}

LONGITUDINAL_KEYWORDS = {
    "mixed model", "linear mixed", "lmm", "gee", "repeated measure",
    "longitudinal", "random effect", "random intercept", "random slope",
}

E3_MIN_KEYWORD_HITS = 2
METHODS_FALLBACK_RATIO = 0.4
METHODS_MAX_LENGTH = 15_000


def _is_crude_incidence_rate(edge: Step1Edge) -> bool:
    """Detect crude incidence-rate rows, not model-based rate ratios.

    A survival outcome may be summarized by a descriptive incidence rate
    such as "4.26 per 1000 person-years". That value is not a Cox HR and
    must stay on the identity scale. IRR/rate-ratio rows remain ratio-scale.
    """
    scale = (edge.effect_scale or "").strip().upper()
    if scale == "IR":
        return True
    if scale == "IRR":
        return False

    text = " ".join(
        part
        for part in (
            edge.effect_scale,
            edge.statistical_method,
            edge.Y,
            edge.source,
            edge.notes,
        )
        if part
    ).lower()

    if "incidence rate ratio" in text or "rate ratio" in text:
        return False

    has_rate = "incidence rate" in text or "incidence per" in text
    has_person_time = (
        "person-year" in text
        or "person year" in text
        or "per 1000" in text
        or "per 1,000" in text
    )
    return has_rate and has_person_time


# ── Hard check: numeric traceability ─────────────────────────────────

def _number_appears_in_text(val: Any, text: str) -> bool:
    """Check whether a numeric value appears in the OCR text."""
    if val is None:
        return True  # null values don't need verification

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
        num = MAX_VAL if num > 0 else -MAX_VAL
    if num == int(num) and abs(num) < 10_000:
        candidates.add(str(int(num)))
    if 0 < abs(num) < 1:
        candidates.add(f"{num:.2f}".lstrip("0"))
        candidates.add(f"{num:.3f}".lstrip("0"))
    if abs(num) >= 1:
        candidates.add(f"{num:g}")

    text_collapsed = text.replace(" ", "").replace("\n", "")
    return any(c in text_collapsed for c in candidates)


def _hard_check_edge(edge: Step1Edge, ocr_text: str) -> HardCheckResult:
    """Verify reported numeric values trace back to the OCR text."""
    checks: list[dict[str, Any]] = []
    missing: list[str] = []
    passed = True

    # estimate
    if edge.estimate is not None:
        found = _number_appears_in_text(edge.estimate, ocr_text)
        checks.append({"field": "estimate", "value": edge.estimate, "found": found})
        if not found:
            missing.append(f"estimate={edge.estimate}")
            passed = False

    # CI bounds
    ci = edge.ci or [None, None]
    for i, label in enumerate(("ci_lower", "ci_upper")):
        if i < len(ci) and ci[i] is not None:
            found = _number_appears_in_text(ci[i], ocr_text)
            checks.append({"field": label, "value": ci[i], "found": found})
            if not found:
                missing.append(f"{label}={ci[i]}")
                passed = False

    # p_value
    if edge.p_value is not None:
        found = _number_appears_in_text(edge.p_value, ocr_text)
        checks.append({"field": "p_value", "value": edge.p_value, "found": found})
        if not found:
            missing.append(f"p_value={edge.p_value}")
            passed = False

    return HardCheckResult(
        edge_index=edge.edge_index,
        checks=checks,
        passed=passed,
        missing_values=missing,
    )


# ── Special equation type detection ──────────────────────────────────

def _extract_methods_section(ocr_text: str) -> str:
    text_lower = ocr_text.lower()
    starts = []
    for header in (
        "methods", "statistical analysis", "statistical methods",
        "study design", "materials and methods",
    ):
        idx = text_lower.find(header)
        if idx != -1:
            starts.append(idx)

    if not starts:
        return ocr_text[: int(len(ocr_text) * METHODS_FALLBACK_RATIO)]

    start = min(starts)
    ends = []
    for header in ("results", "findings", "discussion"):
        idx = text_lower.find(header, start + 100)
        if idx != -1:
            ends.append(idx)

    end = min(ends) if ends else min(start + METHODS_MAX_LENGTH, len(ocr_text))
    return ocr_text[start:end]


def _detect_special_equation_type(
    edge: Step1Edge, evidence_type: str, ocr_text: str,
) -> Optional[str]:
    stat_method = (edge.statistical_method or "").lower().strip()

    # PRIMARY: statistical_method
    if stat_method == "mediation":
        return "E4"

    notes_text = (edge.notes or "").lower()

    if any(kw in notes_text for kw in MEDIATION_KEYWORDS):
        return "E4"

    x_str = edge.X.lower()
    if x_str.startswith("interaction:") or x_str.startswith("interaction "):
        return "E6"
    if any(kw in notes_text for kw in INTERACTION_KEYWORDS):
        return "E6"

    if stat_method in ("lmm", "gee"):
        return "E3"
    if any(kw in notes_text for kw in LONGITUDINAL_KEYWORDS):
        return "E3"

    if ocr_text:
        methods_text = _extract_methods_section(ocr_text)
        methods_lower = methods_text.lower()
        hits = sum(1 for kw in LONGITUDINAL_KEYWORDS if kw in methods_lower)
        if hits >= E3_MIN_KEYWORD_HITS:
            effect_scale = (edge.effect_scale or "").strip()
            if effect_scale not in ("HR", "OR", "RR"):
                return "E3"

    return None


# ── Equation metadata derivation ─────────────────────────────────────

def _derive_equation_metadata(
    edge: Step1Edge, evidence_type: str, ocr_text: str,
) -> dict[str, Any]:
    """Deterministically derive equation_type, model, mu, formula skeleton."""
    effect_scale = (edge.effect_scale or "").strip()
    outcome_type = (edge.outcome_type or "").strip()
    stat_method = (edge.statistical_method or "").strip().lower()
    issues: list[dict[str, Any]] = []
    reasoning: list[str] = []
    is_crude_ir = _is_crude_incidence_rate(edge)
    if is_crude_ir:
        effect_scale = "IR"
        stat_method = "descriptive_rate"
        reasoning.append(
            "[crude_ir] detected incidence rate per person-time; "
            "treat as descriptive rate, not Cox/HR"
        )

    # ── equation_type ─────────────────────────────────────────────
    special = _detect_special_equation_type(edge, evidence_type, ocr_text)

    if is_crude_ir:
        eq_type = "E1"
        reasoning.append("[eq_type] crude IR → 'E1'")
    elif special:
        eq_type = special
        reasoning.append(f"[eq_type] special detection → '{special}'")
    elif stat_method in METHOD_TO_EQ:
        eq_type = METHOD_TO_EQ[stat_method][0]
        reasoning.append(f"[eq_type] stat_method='{stat_method}' → '{eq_type}'")
    elif effect_scale in EFFECT_SCALE_TO_EQUATION_TYPE:
        eq_type = EFFECT_SCALE_TO_EQUATION_TYPE[effect_scale]
        reasoning.append(f"[eq_type] effect_scale='{effect_scale}' → '{eq_type}'")
    elif outcome_type == "survival":
        eq_type = "E2"
        if not effect_scale:
            effect_scale = "HR"
        reasoning.append("[eq_type] outcome_type='survival' → 'E2'")
    elif outcome_type == "binary":
        eq_type = "E1"
        if not effect_scale:
            effect_scale = "OR"
        reasoning.append("[eq_type] outcome_type='binary' → 'E1'")
    elif outcome_type == "continuous":
        eq_type = "E1"
        if not effect_scale:
            effect_scale = "beta"
        reasoning.append("[eq_type] outcome_type='continuous' → 'E1'")
    else:
        eq_type = "E1"
        reasoning.append("[eq_type] FALLBACK → 'E1'")
        issues.append({
            "check": "derive_eq_type_fallback",
            "severity": "warning",
            "message": (
                f"Could not derive equation_type from stat_method='{stat_method}', "
                f"effect_scale='{effect_scale}', outcome_type='{outcome_type}'. "
                "Defaulting to E1."
            ),
        })

    # ── model ─────────────────────────────────────────────────────
    if is_crude_ir:
        model = "descriptive_rate"
        reasoning.append("[model] crude IR → 'descriptive_rate'")
    elif stat_method in METHOD_TO_EQ:
        model = METHOD_TO_EQ[stat_method][1]
        reasoning.append(f"[model] stat_method='{stat_method}' → '{model}'")
    elif eq_type == "E2":
        model = "Cox"
        reasoning.append("[model] eq_type='E2' → 'Cox'")
    elif eq_type == "E3":
        model = "LMM"
        reasoning.append("[model] eq_type='E3' → 'LMM'")
    elif eq_type == "E4":
        model = "mediation"
        reasoning.append("[model] eq_type='E4' → 'mediation'")
    elif eq_type == "E6":
        model = "interaction_model"
        reasoning.append("[model] eq_type='E6' → 'interaction_model'")
    else:
        model_key = f"{eq_type}_{effect_scale}"
        if model_key in EQUATION_TYPE_TO_MODEL:
            model = EQUATION_TYPE_TO_MODEL[model_key]
            reasoning.append(f"[model] key '{model_key}' → '{model}'")
        elif outcome_type == "binary":
            model = "logistic"
            reasoning.append("[model] outcome_type='binary' → 'logistic'")
        elif outcome_type == "continuous":
            model = "linear"
            reasoning.append("[model] outcome_type='continuous' → 'linear'")
        else:
            model = "linear"
            reasoning.append("[model] FALLBACK → 'linear'")
            issues.append({
                "check": "derive_model_fallback",
                "severity": "warning",
                "message": f"Could not derive model for {eq_type}/{effect_scale}. Defaulting to 'linear'.",
            })

    # ── mu ────────────────────────────────────────────────────────
    if is_crude_ir:
        mu_dict = {"family": "difference", "type": "IR", "scale": "identity"}
        reasoning.append("[mu] crude IR → difference/IR/identity")
    elif effect_scale in EFFECT_SCALE_TO_MU:
        mu_dict = EFFECT_SCALE_TO_MU[effect_scale].copy()
        reasoning.append(f"[mu] effect_scale='{effect_scale}' → {mu_dict}")
    elif eq_type == "E2":
        mu_dict = {"family": "ratio", "type": "HR", "scale": "log"}
        reasoning.append("[mu] eq_type='E2' → ratio/HR/log")
    else:
        mu_dict = {"family": "difference", "type": "BETA", "scale": "identity"}
        reasoning.append("[mu] FALLBACK → difference/BETA/identity")
        issues.append({
            "check": "derive_mu_fallback",
            "severity": "warning",
            "message": f"Could not derive mu from effect_scale='{effect_scale}'. Defaulting to difference/BETA/identity.",
        })

    # ── id_strategy ───────────────────────────────────────────────
    if evidence_type == "interventional":
        id_strategy = "rct"
    else:
        id_strategy = "observational"
    reasoning.append(f"[id_strategy] evidence_type='{evidence_type}' → '{id_strategy}'")

    # ── formula skeleton ──────────────────────────────────────────
    x_name = edge.X.replace(" ", "_")[:30]
    y_name = edge.Y.replace(" ", "_")[:30]
    formula = _build_formula_skeleton(eq_type, model, x_name, y_name)
    reasoning.append(f"[formula] built skeleton for {eq_type}/{model}")

    return {
        "equation_type": eq_type,
        "model": model,
        "mu": mu_dict,
        "formula_skeleton": formula,
        "id_strategy": id_strategy,
        "issues": issues,
        "reasoning_chain": reasoning,
        "effect_scale": effect_scale,
    }


def _build_formula_skeleton(
    eq_type: str, model: str, x_name: str, y_name: str,
) -> str:
    if model == "descriptive_rate":
        return f"IR_{x_name} = events_{x_name} / person_years_{x_name} * 1000"
    if eq_type == "E2":
        return f"λ(t|do({x_name}),Z) = λ₀(t)·exp(β_{x_name}·{x_name} + γᵀ·Z)"
    elif eq_type == "E1" and model == "logistic":
        return f"logit(P({y_name}=1)) = α + β·{x_name} + γᵀ·Z"
    elif eq_type == "E1" and model in ("linear", "ANCOVA"):
        return f"E[{y_name} | do({x_name}), Z] = α + β·{x_name} + γᵀ·Z"
    elif eq_type == "E1" and model == "poisson":
        return f"log(E[{y_name}]) = α + β·{x_name} + γᵀ·Z"
    elif eq_type == "E3":
        return f"{y_name}_it = (α + u₀ᵢ) + (β₀ + u₁ᵢ)·t + β_{x_name}·{x_name} + γᵀ·Z + ε_it"
    elif eq_type == "E4":
        return f"M = f_M({x_name}, Z_M, ε_M); {y_name} = f_Y({x_name}, M, Z_Y, ε_Y)"
    elif eq_type == "E6":
        return f"η({x_name}, X2, Z) = α + β₁·{x_name} + β₂·X2 + β₁₂·{x_name}·X2 + γᵀ·Z"
    else:
        return f"E[{y_name}] = α + β·{x_name} + γᵀ·Z"


# ── Theta pre-computation ────────────────────────────────────────────

def _precompute_theta(edge: Step1Edge, mu_dict: dict[str, str]) -> dict[str, Any]:
    """Pre-compute theta_hat and CI on the correct scale."""
    result: dict[str, Any] = {
        "theta_hat": None,
        "ci": [None, None],
        "reported_value": None,
        "reported_ci": None,
    }

    if edge.estimate is None:
        return result

    est_str = str(edge.estimate).replace("\u2212", "-").replace("\u2013", "-")
    try:
        est_float = float(est_str)
    except (ValueError, TypeError):
        return result

    effect_scale = (edge.effect_scale or "").strip()
    is_ratio = effect_scale in RATIO_SCALES or mu_dict.get("family") == "ratio"
    ci = edge.ci or [None, None]
    result["reported_value"] = est_float

    if is_ratio:
        if est_float > 0:
            result["theta_hat"] = round(math.log(est_float), 4)
        # Convert CI to log scale
        if isinstance(ci, list) and len(ci) == 2:
            result["reported_ci"] = list(ci)
            log_ci: list[float | None] = [None, None]
            for i, bound in enumerate(ci):
                if bound is not None:
                    try:
                        b = float(bound)
                        if b > 0:
                            log_ci[i] = round(math.log(b), 4)
                    except (ValueError, TypeError):
                        pass
            result["ci"] = log_ci
    else:
        result["theta_hat"] = est_float
        if isinstance(ci, list) and len(ci) == 2:
            result["reported_ci"] = list(ci)
            parsed_ci: list[float | None] = [None, None]
            for i, bound in enumerate(ci):
                if bound is not None:
                    try:
                        parsed_ci[i] = float(bound)
                    except (ValueError, TypeError):
                        pass
            result["ci"] = parsed_ci

    return result


# ── RCT-specific within-group warning ────────────────────────────────

def _rct_within_group_check(edge: Step1Edge) -> list[dict[str, Any]]:
    """Warn if an RCT edge looks like a within-group comparison."""
    c_field = (edge.C or "").lower().strip()
    suspect_patterns = (
        "", "pre", "before", "baseline", "day 0", "week 0",
        "month 0", "time 0", "visit 1",
    )
    is_within = (
        any(c_field.startswith(p) for p in suspect_patterns if p)
        or c_field == ""
        or "baseline" in c_field
        or "pre-" in c_field
    )
    if is_within and c_field:
        return [{
            "check": "rct_within_group_warning",
            "severity": "warning",
            "message": (
                f"RCT edge has C='{edge.C}' which looks like a within-group "
                "comparison, not a between-group difference."
            ),
        }]
    return []


# ── Main entry point ─────────────────────────────────────────────────

def run_step1_5(
    *,
    step1_output: Step1Output,
    evidence_type: str,
    ocr_text: str,
    doc_dir: Path,
) -> Step1_5Output:
    """Run Step 1.5 deterministic prevalidation on all edges.

    Parameters
    ----------
    step1_output : Step1Output
        Validated output from Step 1.
    evidence_type : str
        The ``primary_category`` from Step 0.
    ocr_text : str
        Full OCR text (for hard-check and methods-section scanning).
    doc_dir : Path
        Per-document output directory.

    Returns
    -------
    Step1_5Output
        Prevalidation report with per-edge records.
    """
    logger.info(
        "[Step 1.5] Prevalidating %d edge(s) …", len(step1_output.edges),
    )

    records: list[PrevalidationRecord] = []
    eq_dist: dict[str, int] = {}
    hard_passed = 0
    hard_failed = 0

    for edge in step1_output.edges:
        # Hard check
        hc = _hard_check_edge(edge, ocr_text)
        if hc.passed:
            hard_passed += 1
        else:
            hard_failed += 1

        # Equation metadata derivation
        derived = _derive_equation_metadata(edge, evidence_type, ocr_text)
        eq_type: str = derived["equation_type"]
        eq_dist[eq_type] = eq_dist.get(eq_type, 0) + 1

        # Theta pre-computation
        theta = _precompute_theta(edge, derived["mu"])

        # RCT-specific checks
        soft_issues = list(derived["issues"])
        if evidence_type == "interventional":
            soft_issues.extend(_rct_within_group_check(edge))

        # Build record
        mu = MuCore(
            family=derived["mu"]["family"],
            type=derived["mu"]["type"],
            scale=derived["mu"]["scale"],
        )
        record = PrevalidationRecord(
            edge_index=edge.edge_index,
            equation_type=eq_type,
            model=derived["model"],
            mu=mu,
            formula_skeleton=derived["formula_skeleton"],
            id_strategy=derived["id_strategy"],
            theta_hat=theta["theta_hat"],
            ci=theta["ci"],
            reported_value=theta.get("reported_value"),
            reported_ci=theta.get("reported_ci"),
            hard_check=hc,
            soft_issues=soft_issues,
            reasoning_chain=derived.get("reasoning_chain", []),
            adjustment_variables=edge.adjustment_variables,
        )
        records.append(record)

        logger.debug(
            "[Step 1.5] Edge #%d: eq_type=%s, model=%s, theta=%s, hard=%s",
            edge.edge_index, eq_type, derived["model"],
            theta["theta_hat"], "PASS" if hc.passed else "FAIL",
        )

    output = Step1_5Output(
        total_edges=len(records),
        hard_check_passed=hard_passed,
        hard_check_failed=hard_failed,
        equation_type_distribution=eq_dist,
        records=records,
    )

    # ── Persist ────────────────────────────────────────────────────
    doc_dir.mkdir(parents=True, exist_ok=True)
    result_path = doc_dir / _RESULT_FILE
    result_path.write_text(
        json.dumps(output.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "[Step 1.5] Done: %d passed, %d failed hard-check, eq_dist=%s",
        hard_passed, hard_failed, eq_dist,
    )
    return output
