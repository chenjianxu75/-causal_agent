"""Step 0 – classify paper evidence type.

Calls ``codex exec`` with the Step 0 prompt and ``ClassificationOutput``
schema.  On success writes ``step0_classification.json`` + metadata.
On total failure (both attempts exhausted), raises ``Step0Error``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.executors.codex_runner import CodexConfig, CodexResult, run_codex_exec
from src.pipeline.resume import (
    StageMetadata,
    compute_metadata,
    is_stage_cached,
    write_metadata,
)
from src.prompts.step0_classify import render as render_step0
from src.validation.models import ClassificationOutput, step0_json_schema

logger = logging.getLogger(__name__)

_STAGE = "step0"
_RESULT_FILE = "step0_classification.json"
_META_FILE = "step0_classification._metadata.json"


class Step0Error(RuntimeError):
    """Step 0 failed after exhausting all retries."""


def run_step0(
    *,
    ocr_text: str,
    doc_dir: Path,
    config: CodexConfig,
    resume: bool = False,
) -> ClassificationOutput:
    """Execute Step 0 classification and return the validated output.

    Parameters
    ----------
    ocr_text : str
        Full OCR text of the document.
    doc_dir : Path
        Per-document output directory.
    config : CodexConfig
        Executor configuration.
    resume : bool
        If True, check for cached result before calling codex.

    Returns
    -------
    ClassificationOutput
        Validated classification result.

    Raises
    ------
    Step0Error
        If codex exec fails after all retries.
    """
    schema = step0_json_schema()
    prompt = render_step0(ocr_text=ocr_text)

    result_path = doc_dir / _RESULT_FILE
    meta_path = doc_dir / _META_FILE

    current_meta = compute_metadata(
        stage=_STAGE,
        input_text=ocr_text,
        prompt_text=prompt,
        schema_dict=schema,
        model=config.model or "default",
        reasoning_effort=config.reasoning_effort,
    )

    # ── Resume check ──────────────────────────────────────────────
    if resume and is_stage_cached(
        result_path=result_path,
        metadata_path=meta_path,
        current_meta=current_meta,
        result_validator=ClassificationOutput,
    ):
        logger.info("[Step 0] Cache hit – reusing %s", result_path)
        data = json.loads(result_path.read_text(encoding="utf-8"))
        return ClassificationOutput.model_validate(data)

    # ── Run codex exec ────────────────────────────────────────────
    logger.info("[Step 0] Running classification …")
    artifact_dir = doc_dir / "artifacts" / _STAGE

    result: CodexResult = run_codex_exec(
        prompt=prompt,
        schema=schema,
        artifact_dir=artifact_dir,
        config=replace(config, stage=_STAGE),
        pydantic_model=ClassificationOutput,
        max_retries=2,
    )

    if not result.success or result.validated is None:
        raise Step0Error(
            f"Step 0 classification failed after {result.attempt} attempt(s): "
            f"{result.error}"
        )

    output: ClassificationOutput = result.validated  # type: ignore[assignment]

    # ── Persist result + metadata ─────────────────────────────────
    doc_dir.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(result.parsed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_metadata(current_meta, meta_path)

    logger.info(
        "[Step 0] Classification: %s (confidence=%s)",
        output.primary_category,
        output.confidence,
    )
    return output
