"""Step 2.5 – re-extraction (no-op stub for v1).

Per PLAN.md, Step 2.5 is an **optional** re-extraction stage that
re-runs edges graded 'C' with higher reasoning effort or a different
model.  In v1 this is a **no-op**: the function returns its input
unchanged.

The CLI exposes ``--enable-step2-5``, ``--retry-reasoning-effort``, and
``--retry-model`` switches so the interface is stable.  Future
implementation would:

1. Identify edges with ``literature_estimate.grade == 'C'``.
2. Rebuild the Step 2 prompt with corrections from Step 3 spot-check.
3. Re-call ``codex exec`` with the retry configuration.
4. Merge results back into the edge list.
"""

from __future__ import annotations

import logging
from pathlib import Path

from src.executors.codex_runner import CodexConfig
from src.validation.models import MinimalEdge

logger = logging.getLogger(__name__)


def run_step2_5(
    *,
    edges: list[MinimalEdge],
    ocr_text: str,
    doc_dir: Path,
    config: CodexConfig,
    retry_config: CodexConfig | None = None,
    enabled: bool = False,
) -> list[MinimalEdge]:
    """Step 2.5 re-extraction — v1 no-op.

    Parameters
    ----------
    edges : list[MinimalEdge]
        The edges from Step 2 (post-override).
    ocr_text : str
        Full OCR text (unused in v1).
    doc_dir : Path
        Per-document output directory (unused in v1).
    config : CodexConfig
        Primary executor configuration (unused in v1).
    retry_config : CodexConfig | None
        Override config for retry calls (unused in v1).
    enabled : bool
        If False (default), this is a no-op. CLI flag ``--enable-step2-5``
        sets this to True.

    Returns
    -------
    list[MinimalEdge]
        Unchanged input edges (v1 no-op).
    """
    if not enabled:
        logger.debug("[Step 2.5] Disabled (v1 no-op) – passing through %d edge(s)", len(edges))
        return edges

    # When enabled in future versions, this is where re-extraction logic goes.
    # For now, just log a warning that the feature is not yet implemented.
    logger.warning(
        "[Step 2.5] --enable-step2-5 is set but the feature is not yet "
        "implemented. Passing through %d edge(s) unchanged.",
        len(edges),
    )
    return edges
