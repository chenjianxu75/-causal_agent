"""Run pipeline stages Step 0 -> Step 1.6 only.

This utility is for auditing Step 1.6 selection behavior without
entering the expensive per-edge Step 2 extraction stage.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.executors.codex_runner import CodexConfig
from src.pipeline.doc_logger import doc_logging
from src.pipeline.step0_classify import run_step0
from src.pipeline.step1_edges import run_step1
from src.pipeline.step1_5_prevalidate import run_step1_5
from src.pipeline.step1_6_select import run_step1_6

DEFAULT_INPUT_DIR = Path("input")
DEFAULT_OUTPUT_DIR = Path("output_step1_6")

logger = logging.getLogger("step1_6_only")


def _safe_doc_stem(path: Path) -> str:
    stem = path.stem.rstrip(" .")
    return stem or "document"


def _ocr_files(input_dir: Path) -> list[Path]:
    return sorted(
        [
            p for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".md", ".txt"}
        ],
        key=lambda p: p.name,
    )


def _write_summary(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "total": len(rows),
        "succeeded": sum(1 for row in rows if row.get("success")),
        "failed": sum(1 for row in rows if not row.get("success")),
        "documents": rows,
    }
    (output_dir / "step1_6_batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Step 0 -> Step 1.6 only for OCR documents.",
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--start-index",
        type=int,
        default=5,
        help="1-based inclusive index after sorting OCR filenames.",
    )
    parser.add_argument(
        "--end-index",
        type=int,
        default=10,
        help="1-based inclusive index after sorting OCR filenames.",
    )
    parser.add_argument("--codex-command", default="codex")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high", "xhigh"],
        default="xhigh",
    )
    parser.add_argument(
        "--sandbox",
        choices=["read-only", "workspace-write", "danger-full-access"],
        default="read-only",
    )
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--include-exploratory", action="store_true", default=False)
    parser.add_argument("--exclude-mechanistic", action="store_true", default=False)
    parser.add_argument(
        "--exclude-negative-key-results",
        action="store_true",
        default=False,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    files = _ocr_files(args.input_dir)
    if args.start_index < 1 or args.end_index < args.start_index:
        parser.error("--start-index/--end-index must be valid 1-based bounds")
    selected = files[args.start_index - 1: args.end_index]
    if not selected:
        parser.error("No OCR files selected")

    config = CodexConfig(
        codex_command=args.codex_command,
        reasoning_effort=args.reasoning_effort,
        model=args.model,
        sandbox=args.sandbox,
        timeout_seconds=args.timeout,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    logger.info(
        "Selected %d document(s), sorted index %d-%d, output=%s",
        len(selected),
        args.start_index,
        args.end_index,
        args.output_dir,
    )

    for offset, doc_path in enumerate(selected, start=args.start_index):
        doc_dir = args.output_dir / _safe_doc_stem(doc_path)
        t0 = time.monotonic()
        row: dict[str, Any] = {
            "index": offset,
            "ocr_filename": doc_path.name,
            "doc_dir": str(doc_dir),
            "success": False,
            "error": None,
        }
        logger.info("[%d] Starting %s", offset, doc_path.name)

        try:
            with doc_logging(doc_dir) as doc_log:
                ocr_text = doc_path.read_text(encoding="utf-8-sig")
                doc_log.info("Step1.6-only run: %s", doc_path.name)
                doc_log.info("OCR text length: %d chars", len(ocr_text))

                doc_log.info("Step 0")
                step0 = run_step0(
                    ocr_text=ocr_text,
                    doc_dir=doc_dir,
                    config=config,
                    resume=args.resume,
                )
                evidence_type = step0.primary_category

                if evidence_type == "review":
                    doc_log.warning("Review article detected — skipping Step 1/1.5/1.6")
                    row.update(
                        {
                            "success": True,
                            "evidence_type": evidence_type,
                            "step1_edges": 0,
                            "selected_edges": 0,
                            "dropped_edges": 0,
                            "dropped_by_reason": {"review_article_skipped": 1},
                            "counts_by_research_value_tier": {},
                            "selection_file": None,
                            "elapsed_seconds": round(time.monotonic() - t0, 2),
                        }
                    )
                    logger.info("[%d] Skipped review article", offset)
                    rows.append(row)
                    _write_summary(args.output_dir, rows)
                    continue

                doc_log.info("Step 1")
                step1 = run_step1(
                    ocr_text=ocr_text,
                    evidence_type=evidence_type,
                    doc_dir=doc_dir,
                    config=config,
                    resume=args.resume,
                )

                doc_log.info("Step 1.5")
                step1_5 = run_step1_5(
                    step1_output=step1,
                    evidence_type=evidence_type,
                    ocr_text=ocr_text,
                    doc_dir=doc_dir,
                )

                doc_log.info("Step 1.6")
                selection = run_step1_6(
                    step1_output=step1,
                    step1_5_output=step1_5,
                    doc_dir=doc_dir,
                    include_exploratory=args.include_exploratory,
                    include_mechanistic=not args.exclude_mechanistic,
                    include_negative_key_results=not args.exclude_negative_key_results,
                )

            report = selection.report
            row.update(
                {
                    "success": True,
                    "evidence_type": evidence_type,
                    "step1_edges": len(step1.edges),
                    "selected_edges": report.get("kept_edges"),
                    "dropped_edges": report.get("dropped_edges"),
                    "dropped_by_reason": report.get("dropped_by_reason", {}),
                    "counts_by_research_value_tier": report.get(
                        "counts_by_research_value_tier",
                        {},
                    ),
                    "selection_file": str(doc_dir / "step1_6_selection.json"),
                    "elapsed_seconds": round(time.monotonic() - t0, 2),
                }
            )
            logger.info(
                "[%d] Done: selected %s/%s edge(s) in %.1fs",
                offset,
                row["selected_edges"],
                row["step1_edges"],
                row["elapsed_seconds"],
            )
        except Exception as exc:
            row.update(
                {
                    "success": False,
                    "error": repr(exc),
                    "elapsed_seconds": round(time.monotonic() - t0, 2),
                }
            )
            logger.exception("[%d] Failed: %s", offset, doc_path.name)

        rows.append(row)
        _write_summary(args.output_dir, rows)

    _write_summary(args.output_dir, rows)
    logger.info("Summary written to %s", args.output_dir / "step1_6_batch_summary.json")
    return 0 if all(row.get("success") for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
