"""Step 4B – LLM-suggested quantitative reconstruction.

This is the *suggester* layer. It only fires when:

* Step 4A's deterministic reconstruction left ``theta_hat`` empty, AND
* The edge has at least one positive numeric signal worth a Codex call.

The LLM never decides retention. Its proposal is returned to the caller,
which must then run ``validate_llm_reconstruction`` (in
``quant_reconstruct``) and only apply if validation passes.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import replace
from pathlib import Path

from src.executors.codex_runner import CodexConfig, CodexResult, run_codex_exec
from src.prompts import step4_reconstruct as step4_reconstruct_prompt
from src.validation.models import (
    MinimalEdge,
    PrevalidationRecord,
    Step1Edge,
    Step4ReconstructionOutput,
    step4_reconstruction_json_schema,
)

logger = logging.getLogger(__name__)

_STAGE = "step4_reconstruct"
_TRIGGER_EFFECT_SCALES = {"MD", "BETA", "HR", "OR", "RR"}
_NOTES_DIGIT_THRESHOLD = 2


def _safe_edge_id_for_path(edge_id: str) -> str:
    """Make ``edge_id`` safe for use as a directory or URL component.

    Replaces ``#`` and other path/URL-unsafe characters with ``_``.
    The original ``edge_id`` is preserved everywhere except the
    filesystem path.
    """
    return re.sub(r'[#/\\:*?<>|"]', "_", edge_id)


def _count_digits(text: str | None) -> int:
    if not text:
        return 0
    return len(re.findall(r"\d", text))


def should_attempt_llm_reconstruction(
    edge: MinimalEdge,
    step1_edge: Step1Edge,
) -> tuple[bool, str | None]:
    """Decide whether an edge is worth a Step 4B Codex call.

    Returns
    -------
    (attempt, reason_if_skipped)
        ``attempt=True`` when the edge has ``theta_hat is None`` AND at
        least one positive numeric signal. Otherwise ``attempt=False``
        and ``reason_if_skipped`` is one of:

        * ``"theta_already_present"`` – Step 4A already filled the value
        * ``"trigger_not_met"``       – no positive signals at all
    """
    if edge.literature_estimate.theta_hat is not None:
        return False, "theta_already_present"

    notes_digit_count = _count_digits(step1_edge.notes)
    effect_scale = (step1_edge.effect_scale or "").upper()

    has_positive_signal = (
        bool(step1_edge.has_numeric_estimate)
        or step1_edge.p_value is not None
        or effect_scale in _TRIGGER_EFFECT_SCALES
        or notes_digit_count >= _NOTES_DIGIT_THRESHOLD
    )

    if not has_positive_signal:
        return False, "trigger_not_met"

    return True, None


def run_step4_llm_reconstruction(
    *,
    edge: MinimalEdge,
    step1_edge: Step1Edge,
    preval: PrevalidationRecord | None,
    ocr_text: str,
    doc_dir: Path,
    config: CodexConfig,
) -> tuple[Step4ReconstructionOutput | None, str | None]:
    """Call Codex once to propose a quantitative reconstruction.

    Returns
    -------
    (proposal, error_reason)
        On success: ``(Step4ReconstructionOutput, None)``.
        On any failure (codex fails, JSON invalid, schema mismatch):
        ``(None, "<short reason>")`` so the caller can record it in
        ``llm_reconstruction_rejected_reasons`` and move on.
    """
    artifact_dir = (
        doc_dir / "artifacts" / _STAGE / _safe_edge_id_for_path(edge.edge_id)
    )

    if preval is None:
        preval_eq_type = ""
        preval_model = ""
        preval_mu_family = ""
        preval_mu_type = ""
        preval_mu_scale = ""
        preval_skeleton = ""
    else:
        preval_eq_type = preval.equation_type
        preval_model = preval.model
        preval_mu_family = preval.mu.family
        preval_mu_type = preval.mu.type
        preval_mu_scale = preval.mu.scale
        preval_skeleton = preval.formula_skeleton

    prompt = step4_reconstruct_prompt.render(
        ocr_text=ocr_text,
        edge_id=edge.edge_id,
        X=step1_edge.X,
        Y=step1_edge.Y,
        C=step1_edge.C,
        subgroup=step1_edge.subgroup,
        outcome_type=step1_edge.outcome_type,
        effect_scale=step1_edge.effect_scale,
        statistical_method=step1_edge.statistical_method,
        adjustment_variables=step1_edge.adjustment_variables,
        source=step1_edge.source,
        notes=step1_edge.notes,
        step1_estimate=step1_edge.estimate,
        step1_ci=step1_edge.ci,
        step1_p_value=step1_edge.p_value,
        step1_has_numeric_estimate=step1_edge.has_numeric_estimate,
        step1_significant=step1_edge.significant,
        prevalidated_equation_type=preval_eq_type,
        prevalidated_model=preval_model,
        prevalidated_mu_family=preval_mu_family,
        prevalidated_mu_type=preval_mu_type,
        prevalidated_mu_scale=preval_mu_scale,
        prevalidated_formula_skeleton=preval_skeleton,
    )

    schema = step4_reconstruction_json_schema()

    result: CodexResult = run_codex_exec(
        prompt=prompt,
        schema=schema,
        artifact_dir=artifact_dir,
        config=replace(config, stage=_STAGE),
        pydantic_model=Step4ReconstructionOutput,
        max_retries=2,
        status_extras={"edge_id": edge.edge_id},
    )

    if not result.success or result.validated is None:
        reason = f"codex_call_failed: {result.error or 'unknown error'}"
        logger.warning(
            "[Step 4B] Reconstruction call failed for %s: %s",
            edge.edge_id,
            reason,
        )
        return None, reason

    proposal: Step4ReconstructionOutput = result.validated  # type: ignore[assignment]
    logger.info(
        "[Step 4B] Reconstruction proposal for %s: can_reconstruct=%s confidence=%s",
        edge.edge_id,
        proposal.can_reconstruct,
        proposal.confidence,
    )
    # Persist the parsed proposal alongside other artifacts for traceability.
    (artifact_dir / "proposal.json").write_text(
        json.dumps(proposal.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return proposal, None
