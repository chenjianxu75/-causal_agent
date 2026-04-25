"""Step 1 – enumerate all statistical-effect edges.

Calls ``codex exec`` with the Step 1 prompt, injecting the evidence type
from Step 0.  On success writes ``step1_edges.json`` + metadata,
and deterministically assigns ``edge_id`` per PLAN.md rules:

    EV-{YEAR}-{FirstAuthor}#{EDGE_NUM}

On total failure (both attempts exhausted), raises ``Step1Error``.
``paper_title`` and ``paper_abstract`` are finalized here and never
rewritten downstream.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.executors.codex_runner import CodexConfig, CodexResult, run_codex_exec
from src.pipeline.resume import (
    compute_metadata,
    read_metadata,
    write_metadata,
)
from src.prompts.step1_edges import render as render_step1
from src.validation.models import Step1Output, step1_json_schema

logger = logging.getLogger(__name__)

_STAGE = "step1"
_RESULT_FILE = "step1_edges.json"
_META_FILE = "step1_edges._metadata.json"
_STEP1_REASONING_EFFORT = "high"


class Step1Error(RuntimeError):
    """Step 1 failed after exhausting all retries."""


# ---------------------------------------------------------------------------
# edge_id generation (deterministic, per PLAN.md §edge_id 规则)
# ---------------------------------------------------------------------------

def _sanitize_author(name: str | None) -> str:
    """Normalize author surname to ASCII-ish alphanumerics per PLAN.md."""
    if not name:
        return "AUTHOR"
    normalized = unicodedata.normalize("NFKD", name)
    asciiish = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^A-Za-z0-9]", "", asciiish)
    return cleaned or "AUTHOR"


def _make_edge_id(year: int | None, first_author: str | None, edge_num: int) -> str:
    """Build ``EV-{YEAR}-{FirstAuthor}#{EDGE_NUM}``."""
    y = str(year) if year else "YYYY"
    a = _sanitize_author(first_author)
    return f"EV-{y}-{a}#{edge_num}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_step1(
    *,
    ocr_text: str,
    evidence_type: str,
    doc_dir: Path,
    config: CodexConfig,
    resume: bool = False,
) -> Step1Output:
    """Execute Step 1 edge enumeration and return the validated output.

    Parameters
    ----------
    ocr_text : str
        Full OCR text of the document.
    evidence_type : str
        The ``primary_category`` from Step 0.
    doc_dir : Path
        Per-document output directory.
    config : CodexConfig
        Executor configuration.
    resume : bool
        If True, check for cached result before calling codex.

    Returns
    -------
    Step1Output
        Validated Step 1 output with ``paper_info`` and ``edges``.

    Raises
    ------
    Step1Error
        If codex exec fails after all retries.
    """
    schema = step1_json_schema()
    prompt = render_step1(ocr_text=ocr_text, evidence_type=evidence_type)

    result_path = doc_dir / _RESULT_FILE
    meta_path = doc_dir / _META_FILE

    current_meta = compute_metadata(
        stage=_STAGE,
        input_text=ocr_text,
        prompt_text=prompt,
        schema_dict=schema,
        model=config.model or "default",
        reasoning_effort=_STEP1_REASONING_EFFORT,
    )

    # ── Resume check ──────────────────────────────────────────────
    if resume and result_path.exists():
        existing_meta = read_metadata(meta_path)
        if existing_meta == current_meta:
            try:
                data = json.loads(result_path.read_text(encoding="utf-8"))
                for edge_data in data.get("edges", []):
                    edge_data.pop("edge_id", None)
                output = Step1Output.model_validate(data)

                year = output.paper_info.year
                first_author = output.paper_info.first_author
                edge_num_offset = 1 if output.edges and min(edge.edge_index for edge in output.edges) == 0 else 0
                for edge in output.edges:
                    edge_num = edge.edge_index + edge_num_offset
                    edge.__dict__["edge_id"] = _make_edge_id(year, first_author, edge_num)

                logger.info("[Step 1] Cache hit – reusing %s", result_path)
                return output
            except Exception as exc:
                logger.warning("[Step 1] Cache invalid, will rerun: %s", exc)

    # ── Run codex exec ────────────────────────────────────────────
    logger.info("[Step 1] Enumerating edges …")
    artifact_dir = doc_dir / "artifacts" / _STAGE

    result: CodexResult = run_codex_exec(
        prompt=prompt,
        schema=schema,
        artifact_dir=artifact_dir,
        config=replace(
            config,
            stage=_STAGE,
            reasoning_effort=_STEP1_REASONING_EFFORT,
        ),
        pydantic_model=Step1Output,
        max_retries=2,
    )

    if not result.success or result.validated is None:
        raise Step1Error(
            f"Step 1 edge enumeration failed after {result.attempt} attempt(s): "
            f"{result.error}"
        )

    output: Step1Output = result.validated  # type: ignore[assignment]

    # ── Deterministic edge_id assignment ──────────────────────────
    year = output.paper_info.year
    first_author = output.paper_info.first_author
    # Normalize to 1-based numbering if the model emitted 0-based indices.
    edge_num_offset = 1 if output.edges and min(edge.edge_index for edge in output.edges) == 0 else 0
    for edge in output.edges:
        edge_num = edge.edge_index + edge_num_offset
        edge_id = _make_edge_id(year, first_author, edge_num)
        # Store edge_id as extra field (extra="allow" on Step1Edge)
        edge.__dict__["edge_id"] = edge_id

    # ── Persist result + metadata ─────────────────────────────────
    # Re-serialize from validated model to include edge_id
    persist_data = output.model_dump(mode="json")
    # Inject edge_ids into the serialized edges
    for i, edge in enumerate(output.edges):
        persist_data["edges"][i]["edge_id"] = edge.__dict__.get("edge_id", "")

    doc_dir.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(persist_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_metadata(current_meta, meta_path)

    logger.info(
        "[Step 1] Found %d edge(s), paper='%s', year=%s, author='%s', reasoning=%s",
        len(output.edges),
        output.paper_info.paper_title[:60],
        year,
        first_author,
        _STEP1_REASONING_EFFORT,
    )
    return output
