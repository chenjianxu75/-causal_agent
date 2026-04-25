"""Step 3 – reduced review (deterministic, no LLM).

Per PLAN.md §Step 3 the review checks:

1. ``paper_title`` consistency across edges
2. Duplicate / fuzzy-duplicate edge detection
3. ``model ↔ equation_type`` cross-edge consistency
4. ``theta_hat`` magnitude reasonability
5. Minimum required-field fill check
6. Fill-rate statistics
7. Review summary + action items

``spot-check`` (LLM re-verification) interface is retained but
disabled by default.

Writes ``step3_review.json``.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.pipeline.quant_reconstruct import quantitative_status
from src.validation.models import MinimalEdge

logger = logging.getLogger(__name__)

_RESULT_FILE = "step3_review.json"

# Theta magnitude bounds — values outside these are flagged
_THETA_RATIO_MAX = 5.0       # |log(HR/OR)| > 5 → HR > 148 or < 0.007
_THETA_DIFF_MAX = 500.0      # |MD/beta| > 500
_RATIO_EQ_TYPES = {"E2"}     # equation types where theta is on log scale

# Required non-null / non-empty fields for fill-rate
_REQUIRED_FIELDS = [
    "edge_id",
    "paper_title",
    "equation_type",
]
_DESIRED_FIELDS = [
    "equation_formula.formula",
    "equation_formula_reported.equation",
    "equation_formula_reported.model_type",
    "equation_formula_reported.effect_measure",
    "equation_formula_reported.X",
    "equation_formula_reported.Y",
    "literature_estimate.theta_hat",
    "literature_estimate.model",
    "literature_estimate.design",
    "literature_estimate.grade",
]


# ---------------------------------------------------------------------------
# Check helpers
# ---------------------------------------------------------------------------

def _get_nested(obj: Any, dotpath: str) -> Any:
    """Traverse a Pydantic model or dict via dot-separated path."""
    parts = dotpath.split(".")
    cur = obj
    for p in parts:
        if cur is None:
            return None
        if isinstance(cur, dict):
            cur = cur.get(p)
        else:
            cur = getattr(cur, p, None)
    return cur


def _check_title_consistency(edges: list[MinimalEdge]) -> dict[str, Any]:
    """All edges should have the same paper_title."""
    titles = {e.paper_title for e in edges}
    return {
        "check": "paper_title_consistency",
        "passed": len(titles) <= 1,
        "unique_titles": sorted(titles),
        "message": (
            "OK" if len(titles) <= 1
            else f"Found {len(titles)} distinct paper_title values"
        ),
    }


def _check_duplicates(edges: list[MinimalEdge]) -> dict[str, Any]:
    """Detect duplicate edge_ids and fuzzy-duplicate edges."""
    id_counts = Counter(e.edge_id for e in edges)
    duplicates = {eid: cnt for eid, cnt in id_counts.items() if cnt > 1}

    def _norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    # Fuzzy duplicate: same equation/model/effect value and near-identical X/Y.
    seen: dict[tuple, list[str]] = {}
    for e in edges:
        key = (
            e.equation_type,
            e.equation_formula_reported.reported_effect_value,
            e.literature_estimate.model,
            _norm(e.equation_formula_reported.X),
            _norm(e.equation_formula_reported.Y),
        )
        seen.setdefault(key, []).append(e.edge_id)
    fuzzy = {str(k): ids for k, ids in seen.items() if len(ids) > 1}

    return {
        "check": "duplicate_detection",
        "passed": len(duplicates) == 0,
        "exact_duplicates": duplicates,
        "fuzzy_duplicates": fuzzy,
        "message": (
            "OK" if not duplicates and not fuzzy
            else f"{len(duplicates)} exact, {len(fuzzy)} fuzzy duplicate(s)"
        ),
    }


def _check_model_equation_consistency(edges: list[MinimalEdge]) -> dict[str, Any]:
    """Verify model ↔ equation_type pairing is consistent."""
    issues: list[dict[str, str]] = []
    for e in edges:
        le = e.literature_estimate
        # Top-level equation_type must match literature_estimate.equation_type
        if e.equation_type != le.equation_type:
            issues.append({
                "edge_id": e.edge_id,
                "issue": (
                    f"equation_type mismatch: top-level={e.equation_type}, "
                    f"literature_estimate={le.equation_type}"
                ),
            })
        # model ↔ equation_type plausibility
        model_lower = (le.model or "").lower()
        if e.equation_type == "E2" and model_lower not in ("cox", "km", ""):
            issues.append({
                "edge_id": e.edge_id,
                "issue": f"E2 but model='{le.model}' (expected Cox or KM)",
            })
        if e.equation_type == "E3" and model_lower not in ("lmm", "gee", ""):
            issues.append({
                "edge_id": e.edge_id,
                "issue": f"E3 but model='{le.model}' (expected LMM or GEE)",
            })

    return {
        "check": "model_equation_consistency",
        "passed": len(issues) == 0,
        "issues": issues,
        "message": "OK" if not issues else f"{len(issues)} consistency issue(s)",
    }


def _check_theta_magnitude(edges: list[MinimalEdge]) -> dict[str, Any]:
    """Flag theta_hat values with implausible magnitude."""
    issues: list[dict[str, Any]] = []
    for e in edges:
        theta = e.literature_estimate.theta_hat
        if theta is None:
            continue
        is_ratio = e.equation_type in _RATIO_EQ_TYPES
        limit = _THETA_RATIO_MAX if is_ratio else _THETA_DIFF_MAX
        if abs(theta) > limit:
            issues.append({
                "edge_id": e.edge_id,
                "theta_hat": theta,
                "equation_type": e.equation_type,
                "limit": limit,
                "issue": (
                    f"|theta_hat|={abs(theta):.4f} exceeds "
                    f"{'log-scale' if is_ratio else 'diff-scale'} limit {limit}"
                ),
            })
    return {
        "check": "theta_magnitude",
        "passed": len(issues) == 0,
        "issues": issues,
        "message": "OK" if not issues else f"{len(issues)} implausible theta value(s)",
    }


def _check_required_fields(edges: list[MinimalEdge]) -> dict[str, Any]:
    """Verify required fields are non-null and non-empty."""
    missing: list[dict[str, str]] = []
    for e in edges:
        for field in _REQUIRED_FIELDS:
            val = _get_nested(e, field)
            if val is None or val == "":
                missing.append({"edge_id": e.edge_id, "field": field})
    return {
        "check": "required_fields",
        "passed": len(missing) == 0,
        "missing": missing,
        "message": "OK" if not missing else f"{len(missing)} missing required field(s)",
    }


def _check_quantitative_completeness(edges: list[MinimalEdge]) -> dict[str, Any]:
    """Classify edges by quantitative completeness without modifying them."""
    per_edge: list[dict[str, str]] = []
    counts = {
        "missing_theta": 0,
        "theta_without_ci": 0,
        "quantified": 0,
    }

    for edge in edges:
        status = quantitative_status(edge)
        counts[status] += 1
        per_edge.append({
            "edge_id": edge.edge_id,
            "status": status,
        })

    missing = counts["missing_theta"]
    return {
        "check": "quantitative_completeness",
        "passed": missing == 0,
        "status_counts": counts,
        "per_edge_status": per_edge,
        "message": (
            "OK"
            if missing == 0
            else f"{missing} edge(s) are missing theta_hat and need reconstruction or dropping"
        ),
    }


def _compute_fill_rate(edges: list[MinimalEdge]) -> dict[str, Any]:
    """Compute fill-rate across all desired fields."""
    all_fields = _REQUIRED_FIELDS + _DESIRED_FIELDS
    total = len(edges) * len(all_fields)
    filled = 0
    per_field: dict[str, dict[str, int]] = {}

    for field in all_fields:
        per_field[field] = {"filled": 0, "total": len(edges)}
        for e in edges:
            val = _get_nested(e, field)
            if val is not None and val != "" and val != []:
                filled += 1
                per_field[field]["filled"] += 1

    return {
        "check": "fill_rate",
        "overall": round(filled / total * 100, 1) if total else 0.0,
        "per_field": {
            f: f"{d['filled']}/{d['total']}"
            for f, d in per_field.items()
        },
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_step3(
    *,
    edges: list[MinimalEdge],
    doc_dir: Path,
    enable_spot_check: bool = False,
) -> dict[str, Any]:
    """Run Step 3 reduced review.

    Parameters
    ----------
    edges : list[MinimalEdge]
        The edges from Step 2 (post-override, post-Step 2.5).
    doc_dir : Path
        Per-document output directory.
    enable_spot_check : bool
        If True, would run LLM spot-check (v1: no-op).

    Returns
    -------
    dict[str, Any]
        The review report.
    """
    logger.info("[Step 3] Reviewing %d edge(s) …", len(edges))

    checks = [
        _check_title_consistency(edges),
        _check_duplicates(edges),
        _check_model_equation_consistency(edges),
        _check_theta_magnitude(edges),
        _check_required_fields(edges),
        _check_quantitative_completeness(edges),
    ]
    fill_rate = _compute_fill_rate(edges)

    # Build action items from failed checks
    action_items: list[str] = []
    for c in checks:
        if not c.get("passed", True):
            action_items.append(f"[{c['check']}] {c['message']}")

    # Spot-check stub
    spot_check_result: dict[str, Any] | None = None
    if enable_spot_check:
        logger.warning(
            "[Step 3] --enable-spot-check is set but LLM spot-check is not "
            "yet implemented. Skipping."
        )
        spot_check_result = {"status": "not_implemented"}

    report = {
        "total_edges": len(edges),
        "checks": checks,
        "fill_rate": fill_rate,
        "action_items": action_items,
        "all_passed": all(c.get("passed", True) for c in checks),
        "spot_check": spot_check_result,
    }

    # Persist
    doc_dir.mkdir(parents=True, exist_ok=True)
    result_path = doc_dir / _RESULT_FILE
    result_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "[Step 3] Done: %d check(s), %d action item(s), fill_rate=%.1f%%",
        len(checks),
        len(action_items),
        fill_rate["overall"],
    )
    return report
