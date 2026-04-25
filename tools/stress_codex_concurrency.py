r"""Synthetic codex exec concurrency stress test.

This intentionally does *not* run the extraction pipeline. It launches many
tiny ``codex exec`` calls concurrently so we can probe the practical account /
CLI / process-tree concurrency limit without spending minutes on real OCR
documents.

Example:

    .venv\Scripts\python.exe tools\stress_codex_concurrency.py ^
      --concurrent 100 --total 100 --model gpt-5.5 --reasoning-effort xhigh ^
      --output-dir .\stress_synth\slot_100
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
import time
from concurrent import futures
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.executors.codex_runner import CodexConfig, run_codex_exec

logger = logging.getLogger("stress_codex_concurrency")


class StressReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool
    task_id: int
    message: str


def _schema() -> dict[str, Any]:
    return StressReply.model_json_schema()


def _classify_failure(error: str | None, stderr: str) -> str:
    text = f"{error or ''}\n{stderr or ''}".lower()
    if "429" in text or "rate limit" in text or "too many requests" in text:
        return "rate_limit"
    if "timed out" in text or "timeoutexpired" in text or "timeout" in text:
        return "timeout"
    if "json" in text or "validation" in text or "schema" in text:
        return "parse_or_schema"
    if not text.strip():
        return "unknown"
    return "other"


def _run_one(
    *,
    task_id: int,
    start_barrier: threading.Barrier | None,
    output_dir: Path,
    config: CodexConfig,
    max_retries: int,
) -> dict[str, Any]:
    if start_barrier is not None:
        start_barrier.wait()

    prompt = (
        "Return a JSON object only. "
        f"Use exactly task_id={task_id}, ok=true, and message=\"pong\". "
        "Do not run tools. Do not inspect files."
    )
    artifact_dir = output_dir / "artifacts" / f"task_{task_id:04d}"
    t0 = time.monotonic()
    result = run_codex_exec(
        prompt=prompt,
        schema=_schema(),
        artifact_dir=artifact_dir,
        config=config,
        pydantic_model=StressReply,
        max_retries=max_retries,
        status_extras={"task_id": task_id, "synthetic_stress": True},
    )
    elapsed = round(time.monotonic() - t0, 3)
    parsed_task_id = None
    if result.validated is not None:
        parsed_task_id = getattr(result.validated, "task_id", None)

    success = bool(result.success and parsed_task_id == task_id)
    failure_type = None if success else _classify_failure(result.error, result.raw_stderr)
    return {
        "task_id": task_id,
        "success": success,
        "elapsed_seconds": elapsed,
        "returncode": result.returncode,
        "attempt": result.attempt,
        "parsed_task_id": parsed_task_id,
        "failure_type": failure_type,
        "error": result.error,
        "stderr_tail": (result.raw_stderr or "")[-1200:],
    }


def run_stress(args: argparse.Namespace) -> int:
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    config = CodexConfig(
        codex_command=args.codex_command,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        sandbox=args.sandbox,
        timeout_seconds=args.timeout,
        stage="synthetic_stress",
    )

    started_at = time.monotonic()
    total = args.total or args.concurrent
    start_barrier = threading.Barrier(args.concurrent) if total >= args.concurrent else None
    results: list[dict[str, Any] | None] = [None] * total

    logger.info(
        "Synthetic stress start: concurrent=%d total=%d model=%s reasoning=%s timeout=%d",
        args.concurrent,
        total,
        args.model,
        args.reasoning_effort,
        args.timeout,
    )

    with futures.ThreadPoolExecutor(max_workers=args.concurrent, thread_name_prefix="codex-stress") as pool:
        future_to_id = {
            pool.submit(
                _run_one,
                task_id=i + 1,
                start_barrier=start_barrier if i < args.concurrent else None,
                output_dir=output_dir,
                config=config,
                max_retries=args.max_retries,
            ): i
            for i in range(total)
        }
        for fut in futures.as_completed(future_to_id):
            idx = future_to_id[fut]
            try:
                item = fut.result()
            except Exception as exc:  # noqa: BLE001
                item = {
                    "task_id": idx + 1,
                    "success": False,
                    "elapsed_seconds": None,
                    "returncode": None,
                    "attempt": None,
                    "parsed_task_id": None,
                    "failure_type": "worker_exception",
                    "error": f"{type(exc).__name__}: {exc}",
                    "stderr_tail": "",
                }
            results[idx] = item
            logger.info(
                "[%d/%d] task=%d success=%s elapsed=%s failure=%s",
                sum(1 for r in results if r is not None),
                total,
                item["task_id"],
                item["success"],
                item["elapsed_seconds"],
                item["failure_type"],
            )

    completed = [r for r in results if r is not None]
    failure_counts: dict[str, int] = {}
    for item in completed:
        if item["success"]:
            continue
        key = item["failure_type"] or "unknown"
        failure_counts[key] = failure_counts.get(key, 0) + 1

    elapsed_values = sorted(
        float(item["elapsed_seconds"])
        for item in completed
        if item["elapsed_seconds"] is not None
    )

    def percentile(p: float) -> float | None:
        if not elapsed_values:
            return None
        idx = min(len(elapsed_values) - 1, max(0, round((len(elapsed_values) - 1) * p)))
        return elapsed_values[idx]

    summary = {
        "settings": {
            "concurrent": args.concurrent,
            "total": total,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "timeout": args.timeout,
            "max_retries": args.max_retries,
        },
        "succeeded": sum(1 for item in completed if item["success"]),
        "failed": sum(1 for item in completed if not item["success"]),
        "failure_counts": failure_counts,
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "latency": {
            "min": elapsed_values[0] if elapsed_values else None,
            "p50": percentile(0.50),
            "p90": percentile(0.90),
            "p95": percentile(0.95),
            "max": elapsed_values[-1] if elapsed_values else None,
        },
        "results": completed,
    }
    (output_dir / "stress_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["failed"] == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthetic codex exec concurrency stress test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concurrent", type=int, required=True)
    parser.add_argument("--total", type=int, default=None)
    parser.add_argument("--codex-command", default="codex")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--reasoning-effort", default="xhigh", choices=["low", "medium", "high", "xhigh"])
    parser.add_argument("--sandbox", default="read-only", choices=["read-only", "workspace-write", "danger-full-access"])
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> int:
    return run_stress(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
