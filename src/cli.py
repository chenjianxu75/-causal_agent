"""CLI entrypoint for causal_agent_codex.

Fixed flags per PLAN.md:
  - reasoning-effort = xhigh
  - enable_step2_5 = false
  - enable_spot_check = false
  - enable_step4_llm = false

Step 2.5 CLI switches are exposed but default to no-op.

Usage
-----
    python -m src.cli [OPTIONS] [INPUT_DIR]

or via the project entrypoint (once wired in pyproject.toml):

    causal-extract [OPTIONS] [INPUT_DIR]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Portable defaults for repository use. Local projects should normally pass
# explicit paths, for example: ``python batch_run.py ./input -o ./output``.
_DEFAULT_INPUT_DIR = Path("input")
_DEFAULT_OUTPUT_DIR = Path("output")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="causal-extract",
        description=(
            "OCR-text → minimal-edge causal extraction pipeline "
            "driven by codex exec."
        ),
    )

    # ── Positional ────────────────────────────────────────────────
    p.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=_DEFAULT_INPUT_DIR,
        help=(
            "Directory containing .md/.txt OCR documents. "
            f"Default: {_DEFAULT_INPUT_DIR}"
        ),
    )

    # ── Output ────────────────────────────────────────────────────
    p.add_argument(
        "-o", "--output-dir",
        type=Path,
        default=_DEFAULT_OUTPUT_DIR,
        help=f"Root output directory. Default: {_DEFAULT_OUTPUT_DIR}",
    )

    # ── codex configuration ───────────────────────────────────────
    p.add_argument(
        "--codex-command",
        default="codex",
        help="Path or name of the codex executable. Default: codex",
    )
    p.add_argument(
        "--model",
        default="gpt-5.5",
        help="Model used by codex exec. Default: gpt-5.5",
    )
    p.add_argument(
        "--sandbox",
        default="read-only",
        choices=["read-only", "workspace-write", "danger-full-access"],
        help="Codex sandbox mode for model-generated shell commands. Default: read-only",
    )
    p.add_argument(
        "--reasoning-effort",
        default="xhigh",
        choices=["low", "medium", "high", "xhigh"],
        help="Reasoning effort level. Default: xhigh",
    )
    p.add_argument(
        "--codex-timeout", "--timeout",
        type=int,
        dest="timeout",
        default=600,
        help="Per-call timeout in seconds. Default: 600",
    )

    # ── Step 2.5 switches (exposed but default off) ───────────────
    p.add_argument(
        "--enable-step2-5",
        action="store_true",
        default=False,
        help="Enable Step 2.5 re-extraction (v1: no-op). Default: disabled",
    )
    p.add_argument(
        "--retry-reasoning-effort",
        default="xhigh",
        choices=["low", "medium", "high", "xhigh"],
        help="Reasoning effort for Step 2.5 retries. Default: xhigh",
    )
    p.add_argument(
        "--retry-model",
        default=None,
        help="Model override for Step 2.5 retries.",
    )

    # ── Optional feature switches (all default off per PLAN.md) ───
    p.add_argument(
        "--enable-spot-check",
        action="store_true",
        default=False,
        help="Enable Step 3 spot-check via codex. Default: disabled",
    )
    p.add_argument(
        "--enable-step4-llm",
        action="store_true",
        default=False,
        help="Enable Step 4B LLM-suggested quantitative reconstruction. Default: disabled",
    )

    # ── Resume ────────────────────────────────────────────────────
    p.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume: skip stages whose hash-matched results exist.",
    )

    # ── Document selection ────────────────────────────────────────
    p.add_argument(
        "--file",
        type=str,
        default=None,
        help="Process only this filename (basename) from input_dir.",
    )
    # ── Parallelism ───────────────────────────────────────────────
    p.add_argument(
        "--doc-workers",
        type=int,
        default=1,
        help=(
            "Documents processed in parallel via ThreadPoolExecutor. "
            "Default 1 (serial). Each document has its own doc_dir, "
            "RunStateTracker, and named logger."
        ),
    )
    p.add_argument(
        "--edge-workers",
        type=int,
        default=1,
        help=(
            "Edges processed in parallel within Step 2 / Step 4B per "
            "document. Default 1 (serial). Total in-flight codex calls "
            "= doc_workers * edge_workers, further capped by "
            "--max-codex-concurrent."
        ),
    )
    p.add_argument(
        "--max-codex-concurrent",
        type=int,
        default=0,
        help=(
            "Global cap on simultaneously-running codex exec invocations. "
            "0 (default) means unlimited. In local MinimalEdge stress tests "
            "with gpt-5.5/xhigh/45KB prompts, 140 was conservative, 150 "
            "passed as an aggressive cap, and 158+ showed rate-limit/timeout risk."
        ),
    )
    p.add_argument(
        "--max-edges",
        type=int,
        default=None,
        help=(
            "Process only the first N Step-1 edges downstream of Step 1. "
            "Useful for smoke tests; default processes all edges."
        ),
    )
    p.add_argument(
        "--include-exploratory",
        action="store_true",
        default=False,
        help=(
            "Step 1.6: keep exploratory/sensitivity candidate edges when they "
            "are otherwise eligible. Default: disabled"
        ),
    )
    p.add_argument(
        "--exclude-mechanistic",
        action="store_true",
        default=False,
        help=(
            "Step 1.6: drop mechanistic/explanatory edges such as energy intake. "
            "Default keeps mechanistic edges"
        ),
    )
    p.add_argument(
        "--exclude-negative-key-results",
        action="store_true",
        default=False,
        help=(
            "Step 1.6: drop key negative-result edges. Default keeps them"
        ),
    )

    # ── Logging ───────────────────────────────────────────────────
    p.add_argument(
        "-v", "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v = INFO, -vv = DEBUG).",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress all output except errors.",
    )

    # ── Preflight only ────────────────────────────────────────────
    p.add_argument(
        "--preflight-only",
        action="store_true",
        default=False,
        help="Run preflight checks and exit.",
    )

    return p


def configure_logging(verbose: int, quiet: bool) -> None:
    """Set up root logger based on CLI flags."""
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


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint. Returns 0 on success, non-zero on error."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose, args.quiet)

    logger = logging.getLogger("cli")
    logger.debug("Parsed args: %s", args)

    # Build CodexConfig
    from src.executors.codex_runner import CodexConfig
    codex_cfg = CodexConfig(
        codex_command=args.codex_command,
        reasoning_effort=args.reasoning_effort,
        model=args.model,
        sandbox=args.sandbox,
        timeout_seconds=args.timeout,
    )

    # ── Preflight ─────────────────────────────────────────────────
    from src.executors.preflight import run_preflight

    pf = run_preflight(
        config=codex_cfg,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
    )
    print(pf.summary())

    if not pf.ok:
        logger.error("Aborting due to preflight failure.")
        return 1

    if args.preflight_only:
        return 0

    # ── Build retry config for Step 2.5 (if applicable) ─────────
    retry_cfg = None
    if args.enable_step2_5:
        retry_cfg = CodexConfig(
            codex_command=args.codex_command,
            reasoning_effort=args.retry_reasoning_effort,
            model=args.retry_model or args.model,
            sandbox=args.sandbox,
            timeout_seconds=args.timeout,
        )

    # ── Run batch pipeline ────────────────────────────────────────
    from src.pipeline.orchestrator import run_batch

    try:
        batch_result = run_batch(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            codex_config=codex_cfg,
            doc_workers=args.doc_workers,
            edge_workers=args.edge_workers,
            max_codex_concurrent=args.max_codex_concurrent,
            resume=args.resume,
            enable_step2_5=args.enable_step2_5,
            retry_config=retry_cfg,
            enable_spot_check=args.enable_spot_check,
            enable_step4_llm=args.enable_step4_llm,
            max_edges=args.max_edges,
            single_file=args.file,
            include_exploratory=args.include_exploratory,
            include_mechanistic=not args.exclude_mechanistic,
            include_negative_key_results=not args.exclude_negative_key_results,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    # ── Print summary ─────────────────────────────────────────────
    print()
    print("=" * 60)
    print(f"  Batch complete: {batch_result.succeeded}/{batch_result.total} "
          f"succeeded in {batch_result.elapsed_seconds:.1f}s")
    print("=" * 60)
    for doc in batch_result.documents:
        status = "✓" if doc.success else "✗"
        detail = f"{doc.num_edges} edge(s)" if doc.success else f"FAILED at {doc.stage_reached}"
        print(f"  {status} {doc.doc_name:<60s}  {detail}")
        if doc.error:
            print(f"      error: {doc.error[:120]}")
    print()

    return 0 if batch_result.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
