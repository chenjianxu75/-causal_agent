"""Step 17 – final schema enforcement.

Produces ``edges.json``, the **official** output for each document.

Per PLAN.md:
- ``step2_edges.json`` is the extraction snapshot
- ``edges.json`` is the reviewed + audited + enforced final result

This module takes the fixed edges from Step 4 and:

1. Re-validates each edge against ``MinimalEdge`` (extra="forbid")
2. Strips any fields that somehow leaked past the schema
3. Writes the final ``edges.json``
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.validation.models import MinimalEdge

logger = logging.getLogger(__name__)

_RESULT_FILE = "edges.json"


class FinalEnforcementError(RuntimeError):
    """Raised when an audited edge still fails the final MinimalEdge schema."""


def run_final_enforcement(
    *,
    edges: list[MinimalEdge],
    doc_dir: Path,
) -> list[dict[str, Any]]:
    """Enforce the 7-field MinimalEdge schema and write ``edges.json``.

    Parameters
    ----------
    edges : list[MinimalEdge]
        The audited edges from Step 4.
    doc_dir : Path
        Per-document output directory.

    Returns
    -------
    list[dict[str, Any]]
        The final edge dicts (JSON-serializable).
    """
    logger.info("[Final] Enforcing schema on %d edge(s) …", len(edges))

    enforced: list[dict[str, Any]] = []
    for edge in edges:
        # Re-serialize through model_dump to strip any extra attributes
        dumped = edge.model_dump(mode="json")

        # Re-validate to ensure strict compliance
        try:
            validated = MinimalEdge.model_validate(dumped)
            enforced.append(validated.model_dump(mode="json"))
        except ValidationError as exc:
            raise FinalEnforcementError(
                f"Edge {edge.edge_id} failed final re-validation "
                f"with {exc.error_count()} error(s): {exc}"
            ) from exc

    expected = {
        "edge_id", "paper_title", "paper_abstract",
        "equation_type", "equation_formula",
        "equation_formula_reported", "literature_estimate",
    }

    # Verify field count strictly before writing.
    for i, d in enumerate(enforced):
        top_keys = set(d.keys())
        if top_keys != expected:
            raise FinalEnforcementError(
                f"Edge index {i} has unexpected top-level keys: "
                f"missing={sorted(expected - top_keys)}, extra={sorted(top_keys - expected)}"
            )

    # Persist
    doc_dir.mkdir(parents=True, exist_ok=True)
    result_path = doc_dir / _RESULT_FILE
    result_path.write_text(
        json.dumps(enforced, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "[Final] Done: %d edge(s) written to %s",
        len(enforced), result_path,
    )
    return enforced
