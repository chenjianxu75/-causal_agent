r"""Synthetic MinimalEdge concurrency stress test.

This is closer to real Step 2 than ``stress_codex_concurrency.py``:

* prompt size is configurable and defaults to ~45 KB;
* output schema is the real ``MinimalEdge`` schema;
* the response is validated by the real ``MinimalEdge`` Pydantic model;
* each task asks Codex to extract one edge from an OCR-like synthetic paper.

It still avoids real OCR/PDF inputs so we can test concurrency quickly.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from concurrent import futures
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.executors.codex_runner import CodexConfig, run_codex_exec
from src.validation.models import MinimalEdge, minimal_edge_json_schema

logger = logging.getLogger("stress_minimal_edge_concurrency")


def _build_synthetic_ocr(*, task_id: int, target_chars: int) -> str:
    """Build OCR-like text with one clear extractable edge.

    The repeated filler intentionally resembles biomedical paper text and
    tables, but the target result is unambiguous and stable.
    """
    filler = (
        "Methods: This randomized crossover metabolic study evaluated a "
        "standardized dextrose infusion after a fasting baseline period. "
        "All measurements were obtained from OCR text. Results were reported "
        "as mean differences, confidence intervals, and P values. The text "
        "contains repeated table captions, abbreviations, and noisy OCR tokens "
        "to emulate extracted PDF text without using real patient data.\n"
        "Table note: Values are shown for the analysis cohort. Adjustment "
        "variables include age, sex, baseline BMI, and study period. "
        "Statistical significance was accepted at P < 0.05. "
        "This paragraph is synthetic filler for concurrency testing only.\n"
    )
    chunks: list[str] = [
        "<!-- Page 1 -->\n",
        "# Synthetic metabolic response paper\n\n",
        "Abstract: The study estimates the effect of dextrose infusion on "
        "plasma glucose concentration using a linear model.\n\n",
    ]
    while sum(len(x) for x in chunks) < max(0, target_chars - 1200):
        chunks.append(filler)
    chunks.append(
        "\n<!-- Page 6 -->\n"
        "Table 2. Primary endpoint results.\n"
        "| Exposure | Outcome | Model | Effect measure | Estimate | 95% CI | P value |\n"
        "| Dextrose infusion vs fasting | Plasma glucose concentration | linear regression | mean difference | 2.60 mmol/L | 1.90 to 3.30 | P < 0.001 |\n\n"
        "The primary analysis showed that dextrose infusion increased plasma "
        "glucose concentration by 2.60 mmol/L compared with fasting "
        "(95% CI 1.90 to 3.30; P < 0.001). The model adjusted for age, sex, "
        "baseline BMI, and study period. The sample size was n=120.\n"
        f"Task marker: SYNTHETIC_TASK_ID={task_id}.\n"
    )
    return "".join(chunks)


def _build_prompt(*, task_id: int, prompt_chars: int) -> str:
    edge_id = f"EV-SYNTH-{task_id:04d}#1"
    ocr_text = _build_synthetic_ocr(task_id=task_id, target_chars=prompt_chars)
    return f"""# Synthetic Step 2 MinimalEdge extraction

You are extracting exactly one quantitative edge from OCR text.

Rules:
1. Use only the OCR text below.
2. Return JSON only.
3. The JSON must match the provided MinimalEdge schema exactly.
4. Use edge_id "{edge_id}" exactly.
5. Extract the primary endpoint: dextrose infusion vs fasting -> plasma glucose concentration.
6. Use equation_type "E1".
7. Because the effect measure is a mean difference, reported_effect_value and theta_hat must both be 2.60.
8. reported_ci and literature_estimate.ci must both be [1.90, 3.30].
9. reported_p and p_value must both be 0.001 because OCR says P < 0.001.
10. Use model/model_type "linear regression", design "randomized crossover", grade "A", n=120.

Required semantic values:
- paper_title: "Synthetic metabolic response paper"
- paper_abstract: summarize the synthetic abstract in one sentence.
- equation_formula.formula: "E[Y|X,Z] = beta0 + beta1*X + betaZ*Z"
- equation_formula_reported.equation: same as formula.
- equation_formula_reported.source: "Table 2 / primary endpoint sentence"
- equation_formula_reported.link_function: "identity"
- equation_formula_reported.effect_measure: "MD"
- equation_formula_reported.X: "Dextrose infusion vs fasting"
- equation_formula_reported.Y: "Plasma glucose concentration"
- equation_formula_reported.Z: ["age", "sex", "baseline BMI", "study period"]
- literature_estimate.adjustment_set: ["age", "sex", "baseline BMI", "study period"]

OCR TEXT:
{ocr_text}
"""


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
    prompt_chars: int,
) -> dict[str, Any]:
    if start_barrier is not None:
        start_barrier.wait()

    prompt = _build_prompt(task_id=task_id, prompt_chars=prompt_chars)
    artifact_dir = output_dir / "artifacts" / f"task_{task_id:04d}"
    t0 = time.monotonic()
    result = run_codex_exec(
        prompt=prompt,
        schema=minimal_edge_json_schema(),
        artifact_dir=artifact_dir,
        config=config,
        pydantic_model=MinimalEdge,
        max_retries=max_retries,
        status_extras={
            "task_id": task_id,
            "synthetic_minimal_edge_stress": True,
            "prompt_chars": len(prompt),
        },
    )
    elapsed = round(time.monotonic() - t0, 3)
    edge_id = None
    if result.validated is not None:
        edge_id = getattr(result.validated, "edge_id", None)
    expected_edge_id = f"EV-SYNTH-{task_id:04d}#1"
    success = bool(result.success and edge_id == expected_edge_id)
    return {
        "task_id": task_id,
        "success": success,
        "elapsed_seconds": elapsed,
        "returncode": result.returncode,
        "attempt": result.attempt,
        "edge_id": edge_id,
        "expected_edge_id": expected_edge_id,
        "failure_type": None if success else _classify_failure(result.error, result.raw_stderr),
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
        stage="synthetic_minimal_edge",
    )

    total = args.total or args.concurrent
    started_at = time.monotonic()
    start_barrier = threading.Barrier(args.concurrent) if total >= args.concurrent else None
    results: list[dict[str, Any] | None] = [None] * total

    logger.info(
        "MinimalEdge stress start: concurrent=%d total=%d model=%s reasoning=%s prompt_chars=%d",
        args.concurrent,
        total,
        args.model,
        args.reasoning_effort,
        args.prompt_chars,
    )

    with futures.ThreadPoolExecutor(max_workers=args.concurrent, thread_name_prefix="minimal-edge-stress") as pool:
        future_to_id = {
            pool.submit(
                _run_one,
                task_id=i + 1,
                start_barrier=start_barrier if i < args.concurrent else None,
                output_dir=output_dir,
                config=config,
                max_retries=args.max_retries,
                prompt_chars=args.prompt_chars,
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
                    "edge_id": None,
                    "expected_edge_id": f"EV-SYNTH-{idx + 1:04d}#1",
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
            "prompt_chars": args.prompt_chars,
            "schema": "MinimalEdge",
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
    parser = argparse.ArgumentParser(description="Synthetic MinimalEdge concurrency stress test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--concurrent", type=int, required=True)
    parser.add_argument("--total", type=int, default=None)
    parser.add_argument("--prompt-chars", type=int, default=45_000)
    parser.add_argument("--codex-command", default="codex")
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--reasoning-effort", default="xhigh", choices=["low", "medium", "high", "xhigh"])
    parser.add_argument("--sandbox", default="read-only", choices=["read-only", "workspace-write", "danger-full-access"])
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> int:
    return run_stress(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
