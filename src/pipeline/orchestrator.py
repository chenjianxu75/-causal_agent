"""Single-document orchestrator — Todo #18.

Wires all stages into a single ``run_document`` function:

    Step 0  classify
    Step 1  enumerate edges
    Step 1.5  deterministic prevalidation
    Step 1.6  research-value semantic selection
    Step 2  extract minimal edges (per-edge codex calls)
    Step 2.5  re-extraction (v1 no-op)
    Step 3  reduced review
    Step 4  reduced audit + auto-fix
    Final   schema enforcement → edges.json

Each document runs inside a ``doc_logging`` context that captures a
per-document ``pipeline.log``.  If Step 0 or Step 1 fail fatally the
document is marked as failed and the pipeline moves to the next one.

Usage (single doc)::

    result = run_document(
        doc_path=Path("..."),
        output_dir=Path("..."),
        codex_config=CodexConfig(),
    )

Usage (batch)::

    results = run_batch(
        input_dir=Path("..."),
        output_dir=Path("..."),
        codex_config=CodexConfig(),
    )
"""

from __future__ import annotations

import json
import logging
import time
from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.executors.codex_runner import CodexConfig, configure_codex_limiter
from src.pipeline.doc_logger import doc_logging
from src.pipeline.run_state import RunStateTracker
from src.pipeline.step0_classify import Step0Error, run_step0
from src.pipeline.step1_edges import Step1Error, run_step1
from src.pipeline.step1_5_prevalidate import run_step1_5
from src.pipeline.step1_6_select import run_step1_6
from src.pipeline.step2_extract import run_step2
from src.pipeline.step2_5_reextract import run_step2_5
from src.pipeline.step3_review import run_step3
from src.pipeline.step4_audit import run_step4
from src.pipeline.step17_final import FinalEnforcementError, run_final_enforcement

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class DocumentResult:
    """Outcome of processing one document."""

    doc_name: str
    doc_path: str
    doc_dir: str
    success: bool = False
    error: str | None = None
    num_edges: int = 0
    elapsed_seconds: float = 0.0
    stage_reached: str = ""
    step3_action_items: list[str] = field(default_factory=list)
    step4_issues: int = 0
    step4_fixes: int = 0


@dataclass
class BatchResult:
    """Outcome of processing a batch of documents."""

    total: int = 0
    succeeded: int = 0
    failed: int = 0
    elapsed_seconds: float = 0.0
    documents: list[DocumentResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Single-document pipeline
# ---------------------------------------------------------------------------

def _safe_doc_stem(path: Path) -> str:
    """Return a Windows-safe output directory stem for an OCR file."""
    stem = path.stem.rstrip(" .")
    return stem or "document"

def run_document(
    *,
    doc_path: Path,
    output_dir: Path,
    codex_config: CodexConfig,
    resume: bool = False,
    enable_step2_5: bool = False,
    retry_config: CodexConfig | None = None,
    enable_spot_check: bool = False,
    enable_step4_llm: bool = False,
    max_edges: int | None = None,
    include_exploratory: bool = False,
    include_mechanistic: bool = True,
    include_negative_key_results: bool = True,
    edge_workers: int = 1,
) -> DocumentResult:
    """Run the full extraction pipeline on a single OCR document.

    Parameters
    ----------
    doc_path : Path
        Path to the ``.md`` or ``.txt`` OCR file.
    output_dir : Path
        Root output directory.  A per-document subdirectory is created
        as ``<output_dir>/<doc_stem>/``.
    codex_config : CodexConfig
        Configuration for ``codex exec`` calls.
    resume : bool
        If True, skip stages whose hash-matched results already exist.
    enable_step2_5 : bool
        Enable Step 2.5 re-extraction (v1: no-op).
    retry_config : CodexConfig | None
        Override config for Step 2.5 retries.
    enable_spot_check : bool
        Enable Step 3 LLM spot-check (v1: no-op).
    enable_step4_llm : bool
        Enable Step 4B LLM-suggested quantitative reconstruction.
    max_edges : int | None
        If set, only the first N Step-1.6 selected edges continue into
        Step 2 and downstream stages. Step 1 itself still enumerates the
        full OCR-supported candidate set.
    include_exploratory : bool
        Step 1.6 switch. If True, retain otherwise-eligible exploratory
        edges instead of dropping them by default.
    include_mechanistic : bool
        Step 1.6 switch. If True, retain mechanistic/explanatory edges
        such as energy intake.
    include_negative_key_results : bool
        Step 1.6 switch. If True, retain key negative-result edges.

    Returns
    -------
    DocumentResult
        Structured result with success/failure info.
    """
    doc_stem = _safe_doc_stem(doc_path)
    doc_dir = output_dir / doc_stem
    doc_dir.mkdir(parents=True, exist_ok=True)

    result = DocumentResult(
        doc_name=doc_path.name,
        doc_path=str(doc_path),
        doc_dir=str(doc_dir),
    )

    t0 = time.monotonic()
    run_state = RunStateTracker(
        doc_dir=doc_dir,
        doc_name=doc_path.name,
        doc_path=str(doc_path),
    )

    with doc_logging(doc_dir) as doc_log:
        run_state.start_document()
        try:
            def _total_elapsed() -> float:
                return time.monotonic() - t0

            # ── Read OCR text ─────────────────────────────────────
            doc_log.info("Reading OCR text from %s", doc_path.name)
            ocr_text = doc_path.read_text(encoding="utf-8-sig")
            if not ocr_text.strip():
                raise Step0Error(f"Empty OCR file: {doc_path}")
            doc_log.info("OCR text length: %d chars", len(ocr_text))

            # ── Step 0: classify ──────────────────────────────────
            result.stage_reached = "step0"
            doc_log.info("── Step 0: Classification ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("step0", total_elapsed_seconds=_total_elapsed())
            step0_out = run_step0(
                ocr_text=ocr_text,
                doc_dir=doc_dir,
                config=codex_config,
                resume=resume,
            )
            run_state.finish_stage(
                "step0",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
            )
            evidence_type = step0_out.primary_category
            doc_log.info(
                "Step 0 result: %s (confidence=%s)",
                evidence_type, step0_out.confidence,
            )

            if evidence_type == "review":
                doc_log.warning("Review article detected — skipping extraction")
                result.success = True
                result.num_edges = 0
                result.stage_reached = "final"
                stage_t0 = time.monotonic()
                run_state.start_stage("final", total_elapsed_seconds=_total_elapsed())
                (doc_dir / "edges.json").write_text("[]", encoding="utf-8")
                run_state.finish_stage(
                    "final",
                    elapsed_seconds=time.monotonic() - stage_t0,
                    total_elapsed_seconds=_total_elapsed(),
                    skipped_reason="review_article",
                )
                result.elapsed_seconds = time.monotonic() - t0
                run_state.finish_document(
                    success=True,
                    error=None,
                    stage_reached=result.stage_reached,
                    elapsed_seconds=result.elapsed_seconds,
                    num_edges=0,
                )
                return result

            # ── Step 1: enumerate edges ───────────────────────────
            result.stage_reached = "step1"
            doc_log.info("── Step 1: Edge enumeration ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("step1", total_elapsed_seconds=_total_elapsed())
            step1_out = run_step1(
                ocr_text=ocr_text,
                evidence_type=evidence_type,
                doc_dir=doc_dir,
                config=codex_config,
                resume=resume,
            )
            run_state.finish_stage(
                "step1",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
            )
            doc_log.info(
                "Step 1 result: %d edge(s), paper='%s'",
                len(step1_out.edges),
                step1_out.paper_info.paper_title[:60],
            )

            if not step1_out.edges:
                doc_log.warning("Step 1 found 0 edges — skipping extraction")
                result.success = True
                result.num_edges = 0
                result.stage_reached = "final"
                stage_t0 = time.monotonic()
                run_state.start_stage("final", total_elapsed_seconds=_total_elapsed())
                # Write empty edges.json
                (doc_dir / "edges.json").write_text("[]", encoding="utf-8")
                run_state.finish_stage(
                    "final",
                    elapsed_seconds=time.monotonic() - stage_t0,
                    total_elapsed_seconds=_total_elapsed(),
                )
                result.elapsed_seconds = time.monotonic() - t0
                run_state.finish_document(
                    success=True,
                    error=None,
                    stage_reached=result.stage_reached,
                    elapsed_seconds=result.elapsed_seconds,
                    num_edges=0,
                )
                return result

            # ── Step 1.5: deterministic prevalidation ─────────────
            result.stage_reached = "step1_5"
            doc_log.info("── Step 1.5: Prevalidation ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("step1_5", total_elapsed_seconds=_total_elapsed())
            step1_5_out = run_step1_5(
                step1_output=step1_out,
                evidence_type=evidence_type,
                ocr_text=ocr_text,
                doc_dir=doc_dir,
            )
            run_state.finish_stage(
                "step1_5",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
            )
            doc_log.info(
                "Step 1.5 result: %d passed, %d failed hard-check",
                step1_5_out.hard_check_passed,
                step1_5_out.hard_check_failed,
            )

            # ── Step 1.6: research-value selection ───────────────
            result.stage_reached = "step1_6"
            doc_log.info("── Step 1.6: Research-value selection ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("step1_6", total_elapsed_seconds=_total_elapsed())
            selection = run_step1_6(
                step1_output=step1_out,
                step1_5_output=step1_5_out,
                doc_dir=doc_dir,
                include_exploratory=include_exploratory,
                include_mechanistic=include_mechanistic,
                include_negative_key_results=include_negative_key_results,
            )
            step1_selected = selection.step1_output
            step1_5_selected = selection.step1_5_output

            if max_edges is not None:
                if max_edges <= 0:
                    raise ValueError("--max-edges must be a positive integer")
                original_edges = len(step1_selected.edges)
                if original_edges > max_edges:
                    selected_indices = {
                        edge.edge_index for edge in step1_selected.edges[:max_edges]
                    }
                    step1_selected = step1_selected.model_copy(
                        update={"edges": step1_selected.edges[:max_edges]}
                    )
                    step1_5_selected = step1_5_selected.model_copy(
                        update={
                            "records": [
                                rec for rec in step1_5_selected.records
                                if rec.edge_index in selected_indices
                            ],
                            "total_edges": len(selected_indices),
                        }
                    )
                    doc_log.warning(
                        "Limiting downstream processing to first %d/%d selected edge(s)",
                        len(step1_selected.edges),
                        original_edges,
                    )

            run_state.finish_stage(
                "step1_6",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
                total_candidates=selection.report.get("total_candidates", 0),
                selected_edges=len(step1_selected.edges),
                dropped_edges=selection.report.get("dropped_edges", 0),
            )
            doc_log.info(
                "Step 1.6 result: selected %d/%d edge(s) for Step 2",
                len(step1_selected.edges),
                selection.report.get("total_candidates", 0),
            )

            if not step1_selected.edges:
                doc_log.warning("Step 1.6 selected 0 edges — skipping extraction")
                result.success = True
                result.num_edges = 0
                result.stage_reached = "final"
                stage_t0 = time.monotonic()
                run_state.start_stage("final", total_elapsed_seconds=_total_elapsed())
                (doc_dir / "edges.json").write_text("[]", encoding="utf-8")
                run_state.finish_stage(
                    "final",
                    elapsed_seconds=time.monotonic() - stage_t0,
                    total_elapsed_seconds=_total_elapsed(),
                )
                result.elapsed_seconds = time.monotonic() - t0
                run_state.finish_document(
                    success=True,
                    error=None,
                    stage_reached=result.stage_reached,
                    elapsed_seconds=result.elapsed_seconds,
                    num_edges=0,
                )
                return result

            # ── Step 2: extract minimal edges ─────────────────────
            result.stage_reached = "step2"
            doc_log.info("── Step 2: Edge extraction ──")
            stage_t0 = time.monotonic()
            run_state.start_stage(
                "step2",
                total_elapsed_seconds=_total_elapsed(),
                total_edges=len(step1_selected.edges),
                completed_edges=0,
                current_edge_id=None,
                current_edge_index=None,
            )
            step2_edges = run_step2(
                ocr_text=ocr_text,
                step1_output=step1_selected,
                step1_5_output=step1_5_selected,
                evidence_type=evidence_type,
                doc_dir=doc_dir,
                config=codex_config,
                resume=resume,
                run_state=run_state,
                edge_workers=edge_workers,
            )
            run_state.finish_stage(
                "step2",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
                total_edges=len(step1_selected.edges),
                completed_edges=len(step2_edges),
                current_edge_id=None,
                current_edge_index=None,
            )
            doc_log.info("Step 2 result: %d edge(s)", len(step2_edges))

            # ── Step 2.5: re-extraction (v1 no-op) ───────────────
            result.stage_reached = "step2_5"
            doc_log.info("── Step 2.5: Re-extraction ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("step2_5", total_elapsed_seconds=_total_elapsed())
            step2_5_edges = run_step2_5(
                edges=step2_edges,
                ocr_text=ocr_text,
                doc_dir=doc_dir,
                config=codex_config,
                retry_config=retry_config,
                enabled=enable_step2_5,
            )
            run_state.finish_stage(
                "step2_5",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
            )

            # ── Step 3: reduced review ────────────────────────────
            result.stage_reached = "step3"
            doc_log.info("── Step 3: Review ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("step3", total_elapsed_seconds=_total_elapsed())
            step3_report = run_step3(
                edges=step2_5_edges,
                doc_dir=doc_dir,
                enable_spot_check=enable_spot_check,
            )
            run_state.finish_stage(
                "step3",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
                action_items=len(step3_report.get("action_items", [])),
            )
            result.step3_action_items = step3_report.get("action_items", [])
            doc_log.info(
                "Step 3 result: %d action item(s), fill_rate=%.1f%%",
                len(result.step3_action_items),
                step3_report.get("fill_rate", {}).get("overall", 0.0),
            )

            # ── Step 4: reduced audit + auto-fix ──────────────────
            result.stage_reached = "step4"
            doc_log.info("── Step 4: Audit ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("step4", total_elapsed_seconds=_total_elapsed())
            step4_edges, step4_report = run_step4(
                edges=step2_5_edges,
                step1_output=step1_selected,
                step1_5_output=step1_5_selected,
                ocr_text=ocr_text,
                doc_dir=doc_dir,
                enable_llm_audit=enable_step4_llm,
                config=codex_config,
                edge_workers=edge_workers,
            )
            run_state.finish_stage(
                "step4",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
                total_issues=step4_report.get("total_issues", 0),
                fixes_applied=step4_report.get("fixes_applied", 0),
                kept_edges=step4_report.get("kept_edges", 0),
                dropped_edges=step4_report.get("dropped_edges", 0),
            )
            result.step4_issues = step4_report.get("total_issues", 0)
            result.step4_fixes = step4_report.get("fixes_applied", 0)
            doc_log.info(
                "Step 4 result: %d issue(s), %d auto-fix(es), kept=%d, dropped=%d",
                result.step4_issues,
                result.step4_fixes,
                step4_report.get("kept_edges", 0),
                step4_report.get("dropped_edges", 0),
            )

            # ── Final: schema enforcement → edges.json ────────────
            result.stage_reached = "final"
            doc_log.info("── Final: Schema enforcement ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("final", total_elapsed_seconds=_total_elapsed())
            final_edges = run_final_enforcement(
                edges=step4_edges,
                doc_dir=doc_dir,
            )
            run_state.finish_stage(
                "final",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
            )
            result.num_edges = len(final_edges)
            result.success = True
            doc_log.info(
                "Pipeline complete: %d edge(s) → edges.json",
                result.num_edges,
            )

        except (Step0Error, Step1Error) as exc:
            # Fatal: document processing cannot continue
            result.error = str(exc)
            result.success = False
            if result.stage_reached:
                run_state.finish_stage(
                    result.stage_reached,
                    state="failed",
                    total_elapsed_seconds=_total_elapsed(),
                    error=result.error,
                )
            doc_log.error("Fatal stage error: %s", exc)

        except FinalEnforcementError as exc:
            result.error = str(exc)
            result.success = False
            if result.stage_reached:
                run_state.finish_stage(
                    result.stage_reached,
                    state="failed",
                    total_elapsed_seconds=_total_elapsed(),
                    error=result.error,
                )
            doc_log.error("Final enforcement error: %s", exc)

        except Exception as exc:
            result.error = f"Unexpected error: {exc}"
            result.success = False
            if result.stage_reached:
                run_state.finish_stage(
                    result.stage_reached,
                    state="failed",
                    total_elapsed_seconds=_total_elapsed(),
                    error=result.error,
                )
            doc_log.exception("Unexpected error in pipeline")

    result.elapsed_seconds = round(time.monotonic() - t0, 2)
    run_state.finish_document(
        success=result.success,
        error=result.error,
        stage_reached=result.stage_reached,
        elapsed_seconds=result.elapsed_seconds,
        num_edges=result.num_edges,
    )
    return result


# ---------------------------------------------------------------------------
# Batch pipeline
# ---------------------------------------------------------------------------

def run_batch(
    *,
    input_dir: Path,
    output_dir: Path,
    codex_config: CodexConfig,
    doc_workers: int = 1,
    edge_workers: int = 1,
    max_codex_concurrent: int = 0,
    resume: bool = False,
    enable_step2_5: bool = False,
    retry_config: CodexConfig | None = None,
    enable_spot_check: bool = False,
    enable_step4_llm: bool = False,
    max_edges: int | None = None,
    single_file: str | None = None,
    include_exploratory: bool = False,
    include_mechanistic: bool = True,
    include_negative_key_results: bool = True,
) -> BatchResult:
    """Run the full pipeline on all documents in a directory.

    Parameters
    ----------
    input_dir : Path
        Directory containing ``.md`` / ``.txt`` OCR documents.
    output_dir : Path
        Root output directory.
    codex_config : CodexConfig
        Configuration for ``codex exec`` calls.
    doc_workers : int
        Documents processed in parallel via ``ThreadPoolExecutor``.
        Default ``1`` (serial). Each doc has its own ``doc_dir``,
        ``RunStateTracker``, and named logger so they are isolated.
    edge_workers : int
        Edges processed in parallel within Step 2 / Step 4B per document.
        Default ``1``. Total in-flight codex calls = doc_workers × edge_workers,
        further capped by ``max_codex_concurrent``.
    max_codex_concurrent : int
        Global cap on simultaneously-running ``codex exec`` invocations.
        ``0`` (default) means unlimited. Local MinimalEdge stress tests with
        gpt-5.5/xhigh/45KB prompts found 140 conservative, 150 aggressive, and
        158+ near the rate-limit / long-tail timeout boundary.
    resume : bool
        If True, skip stages whose hash-matched results already exist.
    enable_step2_5 : bool
        Enable Step 2.5 re-extraction (v1: no-op).
    retry_config : CodexConfig | None
        Override config for Step 2.5 retries.
    enable_spot_check : bool
        Enable Step 3 LLM spot-check (v1: no-op).
    enable_step4_llm : bool
        Enable Step 4B LLM-suggested quantitative reconstruction.
    max_edges : int | None
        If set, only the first N selected Step-1.6 edges per document
        continue downstream.
    single_file : str | None
        If set, only process this filename (basename) from input_dir.
    include_exploratory : bool
        Step 1.6 switch. If True, retain otherwise-eligible exploratory edges.
    include_mechanistic : bool
        Step 1.6 switch. If True, retain mechanistic/explanatory edges.
    include_negative_key_results : bool
        Step 1.6 switch. If True, retain key negative-result edges.

    Returns
    -------
    BatchResult
        Aggregated results for all documents. ``BatchResult.documents`` is
        ordered by **input** position (not completion order).
    """
    t0 = time.monotonic()

    # Configure global codex limiter once before any worker is spawned.
    configure_codex_limiter(max_codex_concurrent)

    # Discover documents
    if single_file:
        target = input_dir / single_file
        if not target.exists():
            raise FileNotFoundError(f"Specified file not found: {target}")
        targets = [target]
    else:
        targets = sorted(
            f for f in input_dir.iterdir()
            if f.is_file() and f.suffix.lower() in (".md", ".txt")
        )

    logger.info(
        "Batch: found %d document(s) in %s (doc_workers=%d, edge_workers=%d, max_codex_concurrent=%s)",
        len(targets), input_dir,
        doc_workers, edge_workers,
        "∞" if max_codex_concurrent <= 0 else max_codex_concurrent,
    )

    # Stem-collision check: two OCR inputs that sanitize to the same
    # ``doc_dir`` would race the same output dir under doc_workers > 1.
    # Fail fast before launching anything.
    stems_seen: dict[str, Path] = {}
    for path in targets:
        stem = _safe_doc_stem(path)
        if stem in stems_seen:
            other = stems_seen[stem]
            raise ValueError(
                f"Output directory collision: '{path.name}' and "
                f"'{other.name}' both sanitize to '{stem}'. "
                f"Rename one of the inputs before re-running."
            )
        stems_seen[stem] = path

    batch = BatchResult(total=len(targets))
    workers = max(1, doc_workers)

    def _process_one(idx: int, doc_path: Path) -> tuple[int, DocumentResult]:
        logger.info(
            "━━━ [%d/%d] Processing: %s ━━━",
            idx + 1, batch.total, doc_path.name,
        )
        try:
            doc_result = run_document(
                doc_path=doc_path,
                output_dir=output_dir,
                codex_config=codex_config,
                resume=resume,
                enable_step2_5=enable_step2_5,
                retry_config=retry_config,
                enable_spot_check=enable_spot_check,
                enable_step4_llm=enable_step4_llm,
                max_edges=max_edges,
                include_exploratory=include_exploratory,
                include_mechanistic=include_mechanistic,
                include_negative_key_results=include_negative_key_results,
                edge_workers=edge_workers,
            )
        except Exception as exc:  # noqa: BLE001 — doc isolation
            logger.exception(
                "[doc=%s] uncaught exception in run_document: %s",
                _safe_doc_stem(doc_path), exc,
            )
            doc_result = DocumentResult(
                doc_name=doc_path.name,
                doc_path=str(doc_path),
                doc_dir=str(output_dir / _safe_doc_stem(doc_path)),
                success=False,
                error=f"Uncaught exception: {type(exc).__name__}: {exc}",
            )
        return idx, doc_result

    # Preallocated results list keyed by input position so on-disk /
    # in-memory ordering is always input order, never completion order.
    results: list[DocumentResult | None] = [None] * batch.total

    with futures.ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="batch-doc",
    ) as pool:
        future_to_idx = {
            pool.submit(_process_one, idx, path): idx
            for idx, path in enumerate(targets)
        }
        for future in futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                _, doc_result = future.result()
            except Exception as exc:  # noqa: BLE001 — paranoia; _process_one already wraps
                logger.exception(
                    "[doc=%s] unexpected future error: %s",
                    _safe_doc_stem(targets[idx]), exc,
                )
                doc_result = DocumentResult(
                    doc_name=targets[idx].name,
                    doc_path=str(targets[idx]),
                    doc_dir=str(output_dir / _safe_doc_stem(targets[idx])),
                    success=False,
                    error=f"Future error: {type(exc).__name__}: {exc}",
                )
            results[idx] = doc_result
            if doc_result.success:
                logger.info(
                    "  ✓ [doc=%s] %d edge(s) in %.1fs",
                    _safe_doc_stem(targets[idx]),
                    doc_result.num_edges, doc_result.elapsed_seconds,
                )
            else:
                logger.error(
                    "  ✗ [doc=%s] failed at %s: %s",
                    _safe_doc_stem(targets[idx]),
                    doc_result.stage_reached, doc_result.error,
                )

    # Walk results in input order so BatchResult.documents is deterministic.
    for doc_result in results:
        assert doc_result is not None  # every slot filled
        batch.documents.append(doc_result)
        if doc_result.success:
            batch.succeeded += 1
        else:
            batch.failed += 1

    batch.elapsed_seconds = round(time.monotonic() - t0, 2)

    # Write batch summary
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "total": batch.total,
        "succeeded": batch.succeeded,
        "failed": batch.failed,
        "elapsed_seconds": batch.elapsed_seconds,
        "documents": [
            {
                "doc_name": d.doc_name,
                "success": d.success,
                "num_edges": d.num_edges,
                "elapsed_seconds": d.elapsed_seconds,
                "stage_reached": d.stage_reached,
                "error": d.error,
            }
            for d in batch.documents
        ],
    }
    summary_path = output_dir / "batch_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Batch complete: %d/%d succeeded in %.1fs → %s",
        batch.succeeded, batch.total, batch.elapsed_seconds, summary_path,
    )

    return batch
