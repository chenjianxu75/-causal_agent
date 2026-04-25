"""Run a dynamic edge-budget batch over OCR cache directories.

This tool is intentionally separate from the standard ``batch_run.py`` path.
It is used to pressure-test the scheduling model where documents first run
through Step 1.6, then Step 2+ downstream stages are admitted only when their
selected edge count fits inside a global edge budget.

Expected input shapes:

* a flat directory containing ``.md`` / ``.txt`` OCR files, or
* a cache directory whose children are paper folders containing ``combined.md``.

Example::

    .venv\\Scripts\\python.exe tools\\run_dynamic_edge_budget.py ^
      C:\\Users\\17811\\Desktop\\MM_out\\cache_ocr\\cache_ocr ^
      --output-dir C:\\Users\\17811\\Desktop\\pipeline\\TEST_DYNAMIC_EDGE_BUDGET ^
      --limit 10 --model gpt-5.5 --edge-budget 100 --prep-workers 3 -v
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from concurrent import futures
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.executors.codex_runner import CodexConfig, configure_codex_limiter
from src.pipeline.doc_logger import doc_logging
from src.pipeline.orchestrator import DocumentResult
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
from src.validation.models import Step1Output, Step1_5Output

logger = logging.getLogger("dynamic_edge_budget")


def _safe_name(name: str) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).rstrip(" .")
    return value or "document"


def discover_ocr_documents(input_root: Path, *, limit: int | None = None) -> list[tuple[str, Path]]:
    """Discover OCR documents in stable order.

    Returns ``[(doc_id, path_to_ocr_text), ...]``. For cache folders,
    ``doc_id`` is the child directory name and the OCR file is
    ``<child>/combined.md``.
    """
    docs: list[tuple[str, Path]] = []

    flat_files = sorted(
        p for p in input_root.iterdir()
        if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    for path in flat_files:
        docs.append((path.stem, path))

    child_dirs = sorted(p for p in input_root.iterdir() if p.is_dir())
    for child in child_dirs:
        combined = child / "combined.md"
        if combined.exists():
            docs.append((child.name, combined))

    if limit is not None:
        docs = docs[:limit]
    return docs


@dataclass
class PreparedDocument:
    idx: int
    doc_id: str
    doc_path: Path
    doc_dir: Path
    result: DocumentResult
    run_state: RunStateTracker
    started_at: float
    ocr_text: str
    evidence_type: str
    step1_output: Step1Output
    step1_5_output: Step1_5Output
    selected_edges: int
    needs_downstream: bool = True


def _finish_empty_document(
    *,
    result: DocumentResult,
    run_state: RunStateTracker,
    doc_dir: Path,
    started_at: float,
    skipped_reason: str | None = None,
) -> DocumentResult:
    stage_t0 = time.monotonic()
    run_state.start_stage("final", total_elapsed_seconds=time.monotonic() - started_at)
    (doc_dir / "edges.json").write_text("[]", encoding="utf-8")
    extra: dict[str, Any] = {}
    if skipped_reason:
        extra["skipped_reason"] = skipped_reason
    run_state.finish_stage(
        "final",
        elapsed_seconds=time.monotonic() - stage_t0,
        total_elapsed_seconds=time.monotonic() - started_at,
        **extra,
    )
    result.success = True
    result.num_edges = 0
    result.stage_reached = "final"
    result.elapsed_seconds = round(time.monotonic() - started_at, 2)
    run_state.finish_document(
        success=True,
        error=None,
        stage_reached=result.stage_reached,
        elapsed_seconds=result.elapsed_seconds,
        num_edges=0,
    )
    return result


def prepare_document(
    *,
    idx: int,
    total: int,
    doc_id: str,
    doc_path: Path,
    output_dir: Path,
    codex_config: CodexConfig,
    resume: bool,
    include_exploratory: bool,
    include_mechanistic: bool,
    include_negative_key_results: bool,
) -> PreparedDocument | DocumentResult:
    """Run Step 0 -> Step 1.6 for one document."""
    doc_stem = _safe_name(doc_id)
    doc_dir = output_dir / doc_stem
    doc_dir.mkdir(parents=True, exist_ok=True)

    result = DocumentResult(
        doc_name=doc_id,
        doc_path=str(doc_path),
        doc_dir=str(doc_dir),
    )
    started_at = time.monotonic()
    run_state = RunStateTracker(
        doc_dir=doc_dir,
        doc_name=doc_id,
        doc_path=str(doc_path),
    )

    with doc_logging(doc_dir) as doc_log:
        run_state.start_document()
        try:
            def _total_elapsed() -> float:
                return time.monotonic() - started_at

            logger.info("[prep %d/%d] %s", idx + 1, total, doc_id)
            doc_log.info("Reading OCR text from %s", doc_path)
            ocr_text = doc_path.read_text(encoding="utf-8-sig")
            if not ocr_text.strip():
                raise Step0Error(f"Empty OCR file: {doc_path}")
            doc_log.info("OCR text length: %d chars", len(ocr_text))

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
                return _finish_empty_document(
                    result=result,
                    run_state=run_state,
                    doc_dir=doc_dir,
                    started_at=started_at,
                    skipped_reason="review_article",
                )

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
                return _finish_empty_document(
                    result=result,
                    run_state=run_state,
                    doc_dir=doc_dir,
                    started_at=started_at,
                )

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
            selected_step1 = selection.step1_output
            selected_step1_5 = selection.step1_5_output
            selected_count = len(selected_step1.edges)
            run_state.finish_stage(
                "step1_6",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
                total_candidates=selection.report.get("total_candidates", 0),
                selected_edges=selected_count,
                dropped_edges=selection.report.get("dropped_edges", 0),
            )
            doc_log.info(
                "Step 1.6 result: selected %d/%d edge(s) for Step 2",
                selected_count,
                selection.report.get("total_candidates", 0),
            )

            if selected_count == 0:
                doc_log.warning("Step 1.6 selected 0 edges — skipping extraction")
                return _finish_empty_document(
                    result=result,
                    run_state=run_state,
                    doc_dir=doc_dir,
                    started_at=started_at,
                )

            logger.info(
                "[prepared %d/%d] %s selected_edges=%d",
                idx + 1, total, doc_id, selected_count,
            )
            return PreparedDocument(
                idx=idx,
                doc_id=doc_id,
                doc_path=doc_path,
                doc_dir=doc_dir,
                result=result,
                run_state=run_state,
                started_at=started_at,
                ocr_text=ocr_text,
                evidence_type=evidence_type,
                step1_output=selected_step1,
                step1_5_output=selected_step1_5,
                selected_edges=selected_count,
            )

        except (Step0Error, Step1Error) as exc:
            result.error = str(exc)
            result.success = False
            if result.stage_reached:
                run_state.finish_stage(
                    result.stage_reached,
                    state="failed",
                    total_elapsed_seconds=time.monotonic() - started_at,
                    error=result.error,
                )
            doc_log.error("Fatal preparation error: %s", exc)

        except Exception as exc:  # noqa: BLE001
            result.error = f"Unexpected error: {exc}"
            result.success = False
            if result.stage_reached:
                run_state.finish_stage(
                    result.stage_reached,
                    state="failed",
                    total_elapsed_seconds=time.monotonic() - started_at,
                    error=result.error,
                )
            doc_log.exception("Unexpected preparation error")

    result.elapsed_seconds = round(time.monotonic() - started_at, 2)
    run_state.finish_document(
        success=False,
        error=result.error,
        stage_reached=result.stage_reached,
        elapsed_seconds=result.elapsed_seconds,
        num_edges=0,
    )
    return result


def finish_prepared_document(
    *,
    prepared: PreparedDocument,
    codex_config: CodexConfig,
    resume: bool,
    edge_workers: int,
    enable_step2_5: bool,
    enable_spot_check: bool,
    enable_step4_llm: bool,
) -> DocumentResult:
    """Run Step 2 -> Final for a prepared document."""
    result = prepared.result
    run_state = prepared.run_state
    t0 = prepared.started_at

    with doc_logging(prepared.doc_dir) as doc_log:
        try:
            def _total_elapsed() -> float:
                return time.monotonic() - t0

            result.stage_reached = "step2"
            doc_log.info("── Step 2: Edge extraction ──")
            stage_t0 = time.monotonic()
            run_state.start_stage(
                "step2",
                total_elapsed_seconds=_total_elapsed(),
                total_edges=prepared.selected_edges,
                completed_edges=0,
                current_edge_id=None,
                current_edge_index=None,
            )
            step2_edges = run_step2(
                ocr_text=prepared.ocr_text,
                step1_output=prepared.step1_output,
                step1_5_output=prepared.step1_5_output,
                evidence_type=prepared.evidence_type,
                doc_dir=prepared.doc_dir,
                config=codex_config,
                resume=resume,
                run_state=run_state,
                edge_workers=edge_workers,
            )
            run_state.finish_stage(
                "step2",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
                total_edges=prepared.selected_edges,
                completed_edges=len(step2_edges),
                current_edge_id=None,
                current_edge_index=None,
            )
            doc_log.info("Step 2 result: %d edge(s)", len(step2_edges))

            result.stage_reached = "step2_5"
            doc_log.info("── Step 2.5: Re-extraction ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("step2_5", total_elapsed_seconds=_total_elapsed())
            step2_5_edges = run_step2_5(
                edges=step2_edges,
                ocr_text=prepared.ocr_text,
                doc_dir=prepared.doc_dir,
                config=codex_config,
                retry_config=None,
                enabled=enable_step2_5,
            )
            run_state.finish_stage(
                "step2_5",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
            )

            result.stage_reached = "step3"
            doc_log.info("── Step 3: Review ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("step3", total_elapsed_seconds=_total_elapsed())
            step3_report = run_step3(
                edges=step2_5_edges,
                doc_dir=prepared.doc_dir,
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

            result.stage_reached = "step4"
            doc_log.info("── Step 4: Audit ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("step4", total_elapsed_seconds=_total_elapsed())
            step4_edges, step4_report = run_step4(
                edges=step2_5_edges,
                step1_output=prepared.step1_output,
                step1_5_output=prepared.step1_5_output,
                ocr_text=prepared.ocr_text,
                doc_dir=prepared.doc_dir,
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

            result.stage_reached = "final"
            doc_log.info("── Final: Schema enforcement ──")
            stage_t0 = time.monotonic()
            run_state.start_stage("final", total_elapsed_seconds=_total_elapsed())
            final_edges = run_final_enforcement(
                edges=step4_edges,
                doc_dir=prepared.doc_dir,
            )
            run_state.finish_stage(
                "final",
                elapsed_seconds=time.monotonic() - stage_t0,
                total_elapsed_seconds=_total_elapsed(),
            )
            result.num_edges = len(final_edges)
            result.success = True
            result.elapsed_seconds = round(time.monotonic() - t0, 2)
            run_state.finish_document(
                success=True,
                error=None,
                stage_reached=result.stage_reached,
                elapsed_seconds=result.elapsed_seconds,
                num_edges=result.num_edges,
            )
            doc_log.info("Pipeline complete: %d edge(s) → edges.json", result.num_edges)
            return result

        except FinalEnforcementError as exc:
            result.error = str(exc)
            result.success = False
            doc_log.error("Final enforcement error: %s", exc)
        except Exception as exc:  # noqa: BLE001
            result.error = f"Unexpected error: {exc}"
            result.success = False
            doc_log.exception("Unexpected downstream error")

    if result.stage_reached:
        run_state.finish_stage(
            result.stage_reached,
            state="failed",
            total_elapsed_seconds=time.monotonic() - t0,
            error=result.error,
        )
    result.elapsed_seconds = round(time.monotonic() - t0, 2)
    run_state.finish_document(
        success=False,
        error=result.error,
        stage_reached=result.stage_reached,
        elapsed_seconds=result.elapsed_seconds,
        num_edges=result.num_edges,
    )
    return result


def _write_summary(
    *,
    output_dir: Path,
    docs: list[tuple[str, Path]],
    results: list[DocumentResult | None],
    started_at: float,
    args: argparse.Namespace,
    mode: str,
) -> int:
    final_results = [r for r in results if r is not None]
    summary = {
        "total": len(docs),
        "succeeded": sum(1 for r in final_results if r.success),
        "failed": sum(1 for r in final_results if not r.success),
        "elapsed_seconds": round(time.monotonic() - started_at, 2),
        "settings": {
            "mode": mode,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "prep_workers": args.prep_workers,
            "edge_budget": args.edge_budget,
            "max_active_docs": args.max_active_docs,
            "schedule_policy": args.schedule_policy,
        },
        "documents": [
            {
                "doc_name": r.doc_name,
                "success": r.success,
                "num_edges": r.num_edges,
                "elapsed_seconds": r.elapsed_seconds,
                "stage_reached": r.stage_reached,
                "error": r.error,
            }
            for r in final_results
        ],
    }
    (output_dir / "dynamic_batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["failed"] == 0 else 1


def _choose_pending_document(
    pending: list[PreparedDocument],
    *,
    available_budget: int,
    edge_budget: int,
    schedule_policy: str,
) -> tuple[PreparedDocument | None, int]:
    """Choose the next whole document to admit.

    ``input_order`` preserves the original FIFO behavior. ``largest_fit`` is
    the pressure-test default: among documents that fit the currently available
    slot budget, pick the one consuming the most slots. Repeating this in the
    admission loop implements "largest first, then fill holes".
    """
    candidates: list[tuple[int, int, PreparedDocument]] = []
    for order, prep in enumerate(pending):
        slots = max(1, min(prep.selected_edges, edge_budget))
        if slots <= available_budget:
            candidates.append((slots, order, prep))

    if not candidates:
        return None, 0

    if schedule_policy == "input_order":
        slots, _order, prep = min(candidates, key=lambda item: item[1])
        return prep, slots

    if schedule_policy == "largest_fit":
        slots, _order, prep = max(candidates, key=lambda item: (item[0], -item[1]))
        return prep, slots

    raise ValueError(f"Unknown schedule_policy: {schedule_policy}")


def _schedule_prepared_documents(
    *,
    pending: list[PreparedDocument],
    results: list[DocumentResult | None],
    args: argparse.Namespace,
    codex_config: CodexConfig,
) -> None:
    """Run Step 2+ using document-level edge-budget admission.

    A document consumes ``min(selected_edges, edge_budget)`` slots for its whole
    downstream lifetime. If the remaining budget cannot fit any pending
    document, the scheduler intentionally leaves the unused slots idle until an
    active document completes and releases its slots.
    """
    active_finishes: dict[futures.Future[DocumentResult], tuple[PreparedDocument, int]] = {}
    available_budget = args.edge_budget

    with futures.ThreadPoolExecutor(
        max_workers=max(1, args.max_active_docs),
        thread_name_prefix="dynamic-finish",
    ) as finish_pool:
        while pending or active_finishes:
            admitted = False
            while True:
                chosen, chosen_slots = _choose_pending_document(
                    pending,
                    available_budget=available_budget,
                    edge_budget=args.edge_budget,
                    schedule_policy=args.schedule_policy,
                )
                if chosen is None:
                    break

                pending.remove(chosen)
                available_budget -= chosen_slots
                admitted = True
                logger.info(
                    "[admit] %s selected_edges=%d slots=%d available_after=%d",
                    chosen.doc_id, chosen.selected_edges, chosen_slots, available_budget,
                )
                fut = finish_pool.submit(
                    finish_prepared_document,
                    prepared=chosen,
                    codex_config=codex_config,
                    resume=args.resume,
                    edge_workers=chosen_slots,
                    enable_step2_5=args.enable_step2_5,
                    enable_spot_check=args.enable_spot_check,
                    enable_step4_llm=args.enable_step4_llm,
                )
                active_finishes[fut] = (chosen, chosen_slots)

            done = [fut for fut in active_finishes if fut.done()]
            if not done and active_finishes and not admitted:
                done, _ = futures.wait(
                    set(active_finishes),
                    timeout=5,
                    return_when=futures.FIRST_COMPLETED,
                )

            for fut in list(done):
                prep, slots = active_finishes.pop(fut)
                available_budget += slots
                try:
                    doc_result = fut.result()
                except Exception as exc:  # noqa: BLE001
                    logger.exception("[finish failed] %s: %s", prep.doc_id, exc)
                    doc_result = prep.result
                    doc_result.success = False
                    doc_result.error = f"Downstream future error: {type(exc).__name__}: {exc}"
                results[prep.idx] = doc_result
                logger.info(
                    "[release] %s slots=%d available_after=%d success=%s final_edges=%d",
                    prep.doc_id, slots, available_budget, doc_result.success, doc_result.num_edges,
                )


def run_dynamic_batch_prepare_all_first(args: argparse.Namespace) -> int:
    """Two-phase scheduler requested for edge-budget testing.

    Phase 1:
        Run all documents through Step 1.6 with ``prep_workers``.
    Phase 2:
        Admit whole documents into Step 2+ only if their selected edge count
        fits the remaining ``edge_budget``.
    """
    configure_logging(args.verbose, args.quiet)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    docs = discover_ocr_documents(args.input_root, limit=args.limit)
    if not docs:
        raise FileNotFoundError(f"No OCR documents found under {args.input_root}")

    codex_config = CodexConfig(
        codex_command=args.codex_command,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        sandbox=args.sandbox,
        timeout_seconds=args.timeout,
    )
    configure_codex_limiter(args.edge_budget)

    logger.info(
        "Dynamic batch two-phase: docs=%d prep_workers=%d edge_budget=%d model=%s reasoning=%s",
        len(docs), args.prep_workers, args.edge_budget, args.model, args.reasoning_effort,
    )

    started_at = time.monotonic()
    results: list[DocumentResult | None] = [None] * len(docs)
    pending: list[PreparedDocument] = []

    with futures.ThreadPoolExecutor(
        max_workers=max(1, args.prep_workers),
        thread_name_prefix="dynamic-prep",
    ) as prep_pool:
        prep_futures = {
            prep_pool.submit(
                prepare_document,
                idx=idx,
                total=len(docs),
                doc_id=doc_id,
                doc_path=doc_path,
                output_dir=output_dir,
                codex_config=codex_config,
                resume=args.resume,
                include_exploratory=args.include_exploratory,
                include_mechanistic=not args.exclude_mechanistic,
                include_negative_key_results=not args.exclude_negative_key_results,
            ): idx
            for idx, (doc_id, doc_path) in enumerate(docs)
        }

        for fut in futures.as_completed(prep_futures):
            idx = prep_futures[fut]
            doc_id, doc_path = docs[idx]
            try:
                prep_result = fut.result()
            except Exception as exc:  # noqa: BLE001
                logger.exception("[prep failed] %s: %s", doc_id, exc)
                results[idx] = DocumentResult(
                    doc_name=doc_id,
                    doc_path=str(doc_path),
                    doc_dir=str(output_dir / _safe_name(doc_id)),
                    success=False,
                    error=f"Preparation future error: {type(exc).__name__}: {exc}",
                    stage_reached="step1_6",
                )
                continue
            if isinstance(prep_result, PreparedDocument):
                pending.append(prep_result)
            else:
                results[idx] = prep_result

    pending.sort(key=lambda item: item.idx)
    logger.info(
        "Preparation complete: pending_downstream=%d selected_edge_counts=%s",
        len(pending),
        {prep.doc_id: prep.selected_edges for prep in pending},
    )

    _schedule_prepared_documents(
        pending=pending,
        results=results,
        args=args,
        codex_config=codex_config,
    )

    return _write_summary(
        output_dir=output_dir,
        docs=docs,
        results=results,
        started_at=started_at,
        args=args,
        mode="prepare_all_first",
    )


def run_dynamic_batch(args: argparse.Namespace) -> int:
    if not args.rolling_admission:
        return run_dynamic_batch_prepare_all_first(args)

    configure_logging(args.verbose, args.quiet)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    docs = discover_ocr_documents(args.input_root, limit=args.limit)
    if not docs:
        raise FileNotFoundError(f"No OCR documents found under {args.input_root}")

    codex_config = CodexConfig(
        codex_command=args.codex_command,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        sandbox=args.sandbox,
        timeout_seconds=args.timeout,
    )
    configure_codex_limiter(args.edge_budget)

    logger.info(
        "Dynamic batch: docs=%d prep_workers=%d edge_budget=%d model=%s reasoning=%s",
        len(docs), args.prep_workers, args.edge_budget, args.model, args.reasoning_effort,
    )

    started_at = time.monotonic()
    results: list[DocumentResult | None] = [None] * len(docs)
    pending: list[PreparedDocument] = []
    active_finishes: dict[futures.Future[DocumentResult], tuple[PreparedDocument, int]] = {}
    available_budget = args.edge_budget

    def _admit_ready(finish_pool: futures.ThreadPoolExecutor) -> bool:
        nonlocal available_budget
        admitted = False
        while True:
            chosen, chosen_slots = _choose_pending_document(
                pending,
                available_budget=available_budget,
                edge_budget=args.edge_budget,
                schedule_policy=args.schedule_policy,
            )
            if chosen is None:
                return admitted
            pending.remove(chosen)
            available_budget -= chosen_slots
            logger.info(
                "[admit] %s selected_edges=%d slots=%d available_after=%d",
                chosen.doc_id, chosen.selected_edges, chosen_slots, available_budget,
            )
            fut = finish_pool.submit(
                finish_prepared_document,
                prepared=chosen,
                codex_config=codex_config,
                resume=args.resume,
                edge_workers=chosen_slots,
                enable_step2_5=args.enable_step2_5,
                enable_spot_check=args.enable_spot_check,
                enable_step4_llm=args.enable_step4_llm,
            )
            active_finishes[fut] = (chosen, chosen_slots)
            admitted = True

    with futures.ThreadPoolExecutor(
        max_workers=max(1, args.prep_workers),
        thread_name_prefix="dynamic-prep",
    ) as prep_pool, futures.ThreadPoolExecutor(
        max_workers=max(1, args.max_active_docs),
        thread_name_prefix="dynamic-finish",
    ) as finish_pool:
        prep_futures: dict[futures.Future[PreparedDocument | DocumentResult], int] = {}
        for idx, (doc_id, doc_path) in enumerate(docs):
            prep_futures[prep_pool.submit(
                prepare_document,
                idx=idx,
                total=len(docs),
                doc_id=doc_id,
                doc_path=doc_path,
                output_dir=output_dir,
                codex_config=codex_config,
                resume=args.resume,
                include_exploratory=args.include_exploratory,
                include_mechanistic=not args.exclude_mechanistic,
                include_negative_key_results=not args.exclude_negative_key_results,
            )] = idx

        while prep_futures or pending or active_finishes:
            progress = False

            for fut in list(prep_futures):
                if not fut.done():
                    continue
                idx = prep_futures.pop(fut)
                progress = True
                try:
                    prep_result = fut.result()
                except Exception as exc:  # noqa: BLE001
                    doc_id, doc_path = docs[idx]
                    logger.exception("[prep failed] %s: %s", doc_id, exc)
                    results[idx] = DocumentResult(
                        doc_name=doc_id,
                        doc_path=str(doc_path),
                        doc_dir=str(output_dir / _safe_name(doc_id)),
                        success=False,
                        error=f"Preparation future error: {type(exc).__name__}: {exc}",
                        stage_reached="step1_6",
                    )
                    continue
                if isinstance(prep_result, PreparedDocument):
                    pending.append(prep_result)
                else:
                    results[idx] = prep_result

            if _admit_ready(finish_pool):
                progress = True

            for fut in list(active_finishes):
                if not fut.done():
                    continue
                prep, slots = active_finishes.pop(fut)
                available_budget += slots
                progress = True
                try:
                    doc_result = fut.result()
                except Exception as exc:  # noqa: BLE001
                    logger.exception("[finish failed] %s: %s", prep.doc_id, exc)
                    doc_result = prep.result
                    doc_result.success = False
                    doc_result.error = f"Downstream future error: {type(exc).__name__}: {exc}"
                results[prep.idx] = doc_result
                logger.info(
                    "[release] %s slots=%d available_after=%d success=%s final_edges=%d",
                    prep.doc_id, slots, available_budget, doc_result.success, doc_result.num_edges,
                )

            if not progress:
                wait_set: set[futures.Future[Any]] = set(prep_futures) | set(active_finishes)
                if wait_set:
                    futures.wait(wait_set, timeout=5, return_when=futures.FIRST_COMPLETED)

    return _write_summary(
        output_dir=output_dir,
        docs=docs,
        results=results,
        started_at=started_at,
        args=args,
        mode="rolling_admission",
    )


def configure_logging(verbose: int, quiet: bool) -> None:
    if quiet:
        level = logging.ERROR
    elif verbose >= 2:
        level = logging.DEBUG
    elif verbose >= 1:
        level = logging.INFO
    else:
        level = logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dynamic edge-budget batch runner")
    parser.add_argument("input_root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--codex-command", default="codex")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--reasoning-effort", default="xhigh", choices=["low", "medium", "high", "xhigh"])
    parser.add_argument("--sandbox", default="read-only", choices=["read-only", "workspace-write", "danger-full-access"])
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--prep-workers", type=int, default=3)
    parser.add_argument("--edge-budget", type=int, default=100)
    parser.add_argument("--max-active-docs", type=int, default=10)
    parser.add_argument(
        "--schedule-policy",
        default="largest_fit",
        choices=["input_order", "largest_fit"],
        help=(
            "Document admission policy after Step 1.6. input_order preserves "
            "the original FIFO behavior; largest_fit admits the largest whole "
            "document that fits the remaining edge budget, then repeats to fill holes."
        ),
    )
    parser.add_argument(
        "--rolling-admission",
        action="store_true",
        default=False,
        help=(
            "Start downstream processing as soon as each document reaches Step 1.6. "
            "Default is the stricter two-phase mode: prepare all documents first, "
            "then schedule Step 2+ by whole-document edge-budget admission."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--enable-step2-5", action="store_true")
    parser.add_argument("--enable-spot-check", action="store_true")
    parser.add_argument("--enable-step4-llm", action="store_true")
    parser.add_argument("--include-exploratory", action="store_true")
    parser.add_argument("--exclude-mechanistic", action="store_true")
    parser.add_argument("--exclude-negative-key-results", action="store_true")
    parser.add_argument("-v", "--verbose", action="count", default=0)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_dynamic_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
