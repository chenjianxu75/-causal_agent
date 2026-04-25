"""Step 2 – extract minimal edge for each edge enumerated in Step 1.

For **each** edge, calls ``codex exec`` with the Step 2 prompt and the
``MinimalEdge`` schema.  Step 1.5's prevalidated fields are injected into
the prompt and then **deterministically overridden** in the output per
PLAN.md §Step 1.5 覆盖优先级:

    equation_type, literature_estimate.model, theta_hat, ci,
    literature_estimate.equation_type, literature_estimate.equation_formula

On per-edge failure (both attempts exhausted), a **shell edge** is
emitted with the deterministically-available fields filled and the rest
null / empty (PLAN.md §失败行为).

Writes ``step2_edges.json`` (all edges, post-override, pre-review).
"""

from __future__ import annotations

import json
import logging
from concurrent import futures
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.executors.codex_runner import CodexConfig, CodexResult, run_codex_exec
from src.pipeline.run_state import RunStateTracker
from src.pipeline.resume import (
    compute_metadata,
    read_metadata,
    write_metadata,
)
from src.prompts.step2_extract import render as render_step2
from src.validation.models import (
    EquationFormula,
    EquationFormulaReported,
    LiteratureEstimate,
    MinimalEdge,
    PrevalidationRecord,
    Step1Edge,
    Step1Output,
    Step1_5Output,
    step2_json_schema,
)

logger = logging.getLogger(__name__)

_STAGE = "step2"
_RESULT_FILE = "step2_edges.json"
_META_FILE = "step2_edges._metadata.json"
_STEP2_REASONING_EFFORT = "xhigh"
_NON_SIGNIFICANT_MARKERS = (
    "not significant",
    "non-significant",
    "nonsignificant",
    "no significant",
)
_SIGNIFICANT_MARKERS = (
    "significant",
    "significantly",
    "bonferroni",
)


# ---------------------------------------------------------------------------
# Shell edge – minimal fallback when codex extraction fails
# ---------------------------------------------------------------------------

def _build_shell_edge(
    *,
    edge_id: str,
    paper_title: str,
    paper_abstract: str,
    preval: PrevalidationRecord,
    p_value: float | None = None,
) -> MinimalEdge:
    """Build a shell edge from deterministically-available fields.

    Used when Step 2 extraction fails for a particular edge.
    Per PLAN.md: use edge_id, paper_title, paper_abstract,
    equation_type, equation_formula (from skeleton), and
    literature_estimate fields that Step 1.5 can provide.
    Everything else is null / empty.
    """
    return MinimalEdge(
        edge_id=edge_id,
        paper_title=paper_title,
        paper_abstract=paper_abstract,
        equation_type=preval.equation_type,
        equation_formula=EquationFormula(formula=""),
        equation_formula_reported=EquationFormulaReported(),
        literature_estimate=LiteratureEstimate(
            theta_hat=preval.theta_hat,
            ci=list(preval.ci),
            p_value=p_value,
            model=preval.model,
            equation_type=preval.equation_type,
            equation_formula="",
        ),
    )


# ---------------------------------------------------------------------------
# Deterministic override – Step 1.5 wins over Step 2 model output
# ---------------------------------------------------------------------------

def _apply_deterministic_override(
    edge: MinimalEdge,
    preval: PrevalidationRecord,
) -> MinimalEdge:
    """Override Step 2 model output with Step 1.5 deterministic values.

    Fields overridden per PLAN.md §Step 1.5 覆盖优先级:
    - equation_type (top-level)
    - literature_estimate.model
    - literature_estimate.theta_hat
    - literature_estimate.ci
    - literature_estimate.equation_type
    - literature_estimate.equation_formula
    """
    # Top-level equation_type
    edge.equation_type = preval.equation_type

    # literature_estimate fields
    le = edge.literature_estimate
    le.model = preval.model
    le.theta_hat = preval.theta_hat
    le.ci = list(preval.ci)
    le.equation_type = preval.equation_type
    if preval.model == "descriptive_rate":
        edge.equation_formula.formula = preval.formula_skeleton
        le.equation_formula = preval.formula_skeleton
        edge.equation_formula_reported.equation = preval.formula_skeleton
        edge.equation_formula_reported.model_type = "descriptive_rate"
        edge.equation_formula_reported.link_function = "identity"
        edge.equation_formula_reported.effect_measure = "IR"
    elif not edge.equation_formula.formula:
        edge.equation_formula.formula = preval.formula_skeleton
    # Keep the model's formula if it's non-empty, otherwise use skeleton.
    # Descriptive-rate rows are forced above to avoid Cox/HR wrapping.
    if not le.equation_formula:
        le.equation_formula = preval.formula_skeleton

    return edge


def _resolve_edge_p_value(raw_p_value: float | str | None, significant: bool | None) -> float | None:
    """Normalize Step 1 p-value signal to the final numeric-or-null rule."""
    if isinstance(raw_p_value, (int, float)):
        return float(raw_p_value)

    if isinstance(raw_p_value, str):
        text = raw_p_value.strip()
        cleaned = text.lstrip("<>≤≥ ").strip()
        try:
            return float(cleaned)
        except ValueError:
            lower = text.lower()
            if any(marker in lower for marker in _NON_SIGNIFICANT_MARKERS):
                return None
            if any(marker in lower for marker in _SIGNIFICANT_MARKERS):
                return 0.001

    if significant is True:
        return 0.001
    return None


def _apply_p_value_fallback(edge: MinimalEdge, step1_edge: Step1Edge) -> MinimalEdge:
    """Backfill reported_p / p_value from Step 1 significance signal."""
    normalized = _resolve_edge_p_value(step1_edge.p_value, step1_edge.significant)
    if edge.equation_formula_reported.reported_p is None:
        edge.equation_formula_reported.reported_p = normalized
    if edge.literature_estimate.p_value is None:
        edge.literature_estimate.p_value = normalized
    return edge


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_step2(
    *,
    ocr_text: str,
    step1_output: Step1Output,
    step1_5_output: Step1_5Output,
    evidence_type: str,
    doc_dir: Path,
    config: CodexConfig,
    resume: bool = False,
    run_state: RunStateTracker | None = None,
    edge_workers: int = 1,
) -> list[MinimalEdge]:
    """Extract minimal edges for all Step 1 edges.

    Parameters
    ----------
    ocr_text : str
        Full OCR text of the document.
    step1_output : Step1Output
        Validated Step 1 output (paper_info + edges).
    step1_5_output : Step1_5Output
        Prevalidation output with per-edge records.
    evidence_type : str
        The ``primary_category`` from Step 0.
    doc_dir : Path
        Per-document output directory.
    config : CodexConfig
        Executor configuration.
    resume : bool
        If True, check for cached result before calling codex.
    edge_workers : int
        Maximum edges processed in parallel. Default ``1`` (serial).
        Each worker grabs one global codex permit
        (see ``configure_codex_limiter`` in ``src.executors.codex_runner``)
        so true peak concurrency is bounded by
        ``min(doc_workers * edge_workers, max_codex_concurrent)``.

    Returns
    -------
    list[MinimalEdge]
        One ``MinimalEdge`` per Step 1 edge in **input order** (sorted by
        ``edge_index``), including shell edges for extraction failures.
    """
    stage_config = replace(config, reasoning_effort=_STEP2_REASONING_EFFORT)
    schema = step2_json_schema()
    result_path = doc_dir / _RESULT_FILE
    meta_path = doc_dir / _META_FILE

    # Build a combined input hash from the full upstream structured inputs.
    combined_input = json.dumps(
        {
            "ocr_text": ocr_text,
            "step1_output": step1_output.model_dump(mode="json"),
            "step1_5_output": step1_5_output.model_dump(mode="json"),
            "evidence_type": evidence_type,
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    # For resume metadata, we use a representative prompt (first edge)
    # since prompt template is the same for all edges.
    first_preval = step1_5_output.records[0] if step1_5_output.records else None
    first_edge = step1_output.edges[0] if step1_output.edges else None
    representative_prompt = ""
    if first_edge and first_preval:
        representative_prompt = render_step2(
            ocr_text="<OCR_PLACEHOLDER>",
            edge_id=first_edge.__dict__.get("edge_id", ""),
            edge_index=first_edge.edge_index,
            X=first_edge.X,
            Y=first_edge.Y,
            C=first_edge.C,
            subgroup=first_edge.subgroup,
            outcome_type=first_edge.outcome_type,
            effect_scale=first_edge.effect_scale,
            estimate=first_edge.estimate,
            ci=first_edge.ci,
            p_value=first_edge.p_value,
            source=first_edge.source,
            statistical_method=first_edge.statistical_method,
            adjustment_variables=first_edge.adjustment_variables,
            paper_title=step1_output.paper_info.paper_title,
            paper_abstract=step1_output.paper_info.paper_abstract,
            first_author=step1_output.paper_info.first_author,
            year=step1_output.paper_info.year,
            doi=step1_output.paper_info.doi,
            evidence_type=evidence_type,
            prevalidated_equation_type=first_preval.equation_type,
            prevalidated_model=first_preval.model,
            prevalidated_theta_hat=first_preval.theta_hat,
            prevalidated_ci=list(first_preval.ci),
            prevalidated_formula_skeleton=first_preval.formula_skeleton,
        )

    current_meta = compute_metadata(
        stage=_STAGE,
        input_text=combined_input,
        prompt_text=representative_prompt,
        schema_dict=schema,
        model=stage_config.model or "default",
        reasoning_effort=stage_config.reasoning_effort,
    )

    # ── Resume check ──────────────────────────────────────────────
    if resume and result_path.exists():
        existing_meta = read_metadata(meta_path)
        if existing_meta == current_meta:
            try:
                data = json.loads(result_path.read_text(encoding="utf-8"))
                edges = [MinimalEdge.model_validate(d) for d in data]
                logger.info("[Step 2] Cache hit – reusing %s", result_path)
                return edges
            except Exception as exc:
                logger.warning("[Step 2] Cache invalid, will rerun: %s", exc)

    # ── Build prevalidation lookup by edge_index ──────────────────
    preval_by_idx: dict[int, PrevalidationRecord] = {
        rec.edge_index: rec for rec in step1_5_output.records
    }

    # ── Per-edge extraction (parallel) ────────────────────────────
    paper_title = step1_output.paper_info.paper_title
    paper_abstract = step1_output.paper_info.paper_abstract
    first_author = step1_output.paper_info.first_author
    year = step1_output.paper_info.year
    doi = step1_output.paper_info.doi
    edges_in: list[Step1Edge] = list(step1_output.edges)
    total_edges = len(edges_in)
    workers = max(1, edge_workers)

    logger.info(
        "[Step 2] Extracting %d edge(s) (edge_workers=%d) …",
        total_edges, workers,
    )

    if run_state is not None:
        run_state.update_stage(
            _STAGE,
            total_edges=total_edges,
            completed_edges=0,
            current_edge_id=None,
            current_edge_index=None,
        )

    def _edge_id_for(edge: Step1Edge) -> str:
        return edge.__dict__.get(
            "edge_id", f"EV-YYYY-AUTHOR#{edge.edge_index}",
        )

    def _build_shell_for(edge: Step1Edge, edge_id: str) -> MinimalEdge:
        """Shell edge fallback when preval is missing or worker raised."""
        preval = preval_by_idx.get(edge.edge_index)
        if preval is not None:
            return _build_shell_edge(
                edge_id=edge_id,
                paper_title=paper_title,
                paper_abstract=paper_abstract,
                preval=preval,
                p_value=_resolve_edge_p_value(edge.p_value, edge.significant),
            )
        return MinimalEdge(
            edge_id=edge_id,
            paper_title=paper_title,
            paper_abstract=paper_abstract,
            equation_type="E1",
            equation_formula=EquationFormula(),
            equation_formula_reported=EquationFormulaReported(),
            literature_estimate=LiteratureEstimate(
                equation_type="E1",
                p_value=_resolve_edge_p_value(edge.p_value, edge.significant),
            ),
        )

    def _extract_one(edge: Step1Edge) -> tuple[int, str, MinimalEdge, bool]:
        """Worker — runs in a pool thread. Returns
        ``(edge_index, edge_id, MinimalEdge, success)``.
        ``success=False`` means the returned edge is a shell."""
        edge_id = _edge_id_for(edge)
        if run_state is not None:
            run_state.mark_edge_started(_STAGE, edge_id, edge.edge_index)

        preval = preval_by_idx.get(edge.edge_index)
        if preval is None:
            logger.error(
                "[Step 2] No prevalidation record for edge #%d, emitting shell edge",
                edge.edge_index,
            )
            return edge.edge_index, edge_id, _build_shell_for(edge, edge_id), False

        prompt = render_step2(
            ocr_text=ocr_text,
            edge_id=edge_id,
            edge_index=edge.edge_index,
            X=edge.X,
            Y=edge.Y,
            C=edge.C,
            subgroup=edge.subgroup,
            outcome_type=edge.outcome_type,
            effect_scale=edge.effect_scale,
            estimate=edge.estimate,
            ci=edge.ci,
            p_value=edge.p_value,
            source=edge.source,
            statistical_method=edge.statistical_method,
            adjustment_variables=edge.adjustment_variables,
            paper_title=paper_title,
            paper_abstract=paper_abstract,
            first_author=first_author,
            year=year,
            doi=doi,
            evidence_type=evidence_type,
            prevalidated_equation_type=preval.equation_type,
            prevalidated_model=preval.model,
            prevalidated_theta_hat=preval.theta_hat,
            prevalidated_ci=list(preval.ci),
            prevalidated_formula_skeleton=preval.formula_skeleton,
        )

        artifact_dir = doc_dir / "artifacts" / _STAGE / f"edge_{edge.edge_index}"
        result: CodexResult = run_codex_exec(
            prompt=prompt,
            schema=schema,
            artifact_dir=artifact_dir,
            config=replace(stage_config, stage=_STAGE),
            pydantic_model=MinimalEdge,
            max_retries=2,
            status_extras={
                "edge_id": edge_id,
                "edge_index": edge.edge_index,
            },
        )

        if result.success and result.validated is not None:
            extracted: MinimalEdge = result.validated  # type: ignore[assignment]
            extracted.edge_id = edge_id
            extracted.paper_title = paper_title
            extracted.paper_abstract = paper_abstract
            extracted = _apply_deterministic_override(extracted, preval)
            extracted = _apply_p_value_fallback(extracted, edge)
            return edge.edge_index, edge_id, extracted, True

        logger.warning(
            "[Step 2] Edge #%d (%s) extraction failed: %s → shell edge",
            edge.edge_index, edge_id, result.error,
        )
        return (
            edge.edge_index,
            edge_id,
            _build_shell_for(edge, edge_id),
            False,
        )

    # Submit all edges; main thread collects in completion order, sorts
    # by edge_index for deterministic on-disk ordering.
    results_by_index: dict[int, MinimalEdge] = {}
    failures: list[int] = []
    completed = 0

    with futures.ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="step2-edge",
    ) as pool:
        future_to_edge: dict[futures.Future, Step1Edge] = {
            pool.submit(_extract_one, edge): edge for edge in edges_in
        }
        for future in futures.as_completed(future_to_edge):
            edge = future_to_edge[future]
            try:
                idx, edge_id, edge_out, success = future.result()
            except Exception as exc:  # noqa: BLE001 — worker isolation
                logger.exception(
                    "[Step 2] Worker raised for edge #%d: %s",
                    edge.edge_index, exc,
                )
                idx = edge.edge_index
                edge_id = _edge_id_for(edge)
                edge_out = _build_shell_for(edge, edge_id)
                success = False

            results_by_index[idx] = edge_out
            if not success:
                failures.append(idx)
            completed += 1
            if run_state is not None:
                run_state.mark_edge_finished(
                    _STAGE, edge_id, idx, success=success,
                )
            logger.info(
                "[Step 2] Edge %d/%d finished: %s%s",
                completed, total_edges, edge_id,
                "" if success else " (shell)",
            )

    # Sort by input edge order so step2_edges.json is deterministic.
    extracted_edges: list[MinimalEdge] = [
        results_by_index[edge.edge_index] for edge in edges_in
    ]

    # ── Persist result + metadata ─────────────────────────────────
    doc_dir.mkdir(parents=True, exist_ok=True)
    persist_data = [e.model_dump(mode="json") for e in extracted_edges]
    result_path.write_text(
        json.dumps(persist_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_metadata(current_meta, meta_path)

    logger.info(
        "[Step 2] Done: %d extracted, %d shell edge(s) (failures: %s)",
        len(extracted_edges) - len(failures),
        len(failures),
        sorted(failures) or "none",
    )
    if run_state is not None:
        run_state.update_stage(
            _STAGE,
            total_edges=total_edges,
            completed_edges=completed,
            current_edge_id=None,
            current_edge_index=None,
        )
    return extracted_edges
