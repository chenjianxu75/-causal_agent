"""Stage-level resume metadata and hash-based cache check.

Each stage writes a lightweight ``_metadata.json`` alongside its result
file.  The ``is_stage_cached`` function checks whether the existing
result can be reused based on hash comparison of:

- input content
- prompt template
- JSON schema
- model name
- reasoning effort

See PLAN.md §``--resume`` 规则 for the full specification.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageMetadata:
    """Immutable record of the configuration used for a stage run."""

    stage: str
    input_hash: str
    prompt_hash: str
    schema_hash: str
    model: str
    reasoning_effort: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StageMetadata:
        return cls(
            stage=d["stage"],
            input_hash=d["input_hash"],
            prompt_hash=d["prompt_hash"],
            schema_hash=d["schema_hash"],
            model=d["model"],
            reasoning_effort=d["reasoning_effort"],
        )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_metadata(
    *,
    stage: str,
    input_text: str,
    prompt_text: str,
    schema_dict: dict[str, Any],
    model: str,
    reasoning_effort: str,
) -> StageMetadata:
    """Build a ``StageMetadata`` from the current run configuration."""
    return StageMetadata(
        stage=stage,
        input_hash=_sha256(input_text),
        prompt_hash=_sha256(prompt_text),
        schema_hash=_sha256(json.dumps(schema_dict, sort_keys=True)),
        model=model,
        reasoning_effort=reasoning_effort,
    )


def write_metadata(meta: StageMetadata, path: Path) -> None:
    """Persist metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(meta.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.debug("Wrote stage metadata to %s", path)


def read_metadata(path: Path) -> StageMetadata | None:
    """Read metadata from disk, returning ``None`` on any failure."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return StageMetadata.from_dict(data)
    except Exception as exc:
        logger.debug("Could not read metadata from %s: %s", path, exc)
        return None


def is_stage_cached(
    *,
    result_path: Path,
    metadata_path: Path,
    current_meta: StageMetadata,
    result_validator: Any | None = None,
) -> bool:
    """Determine whether a stage result can be reused.

    All four conditions from PLAN.md must hold:
    1. Result file exists
    2. Result file is parseable JSON
    3. Result file passes schema validation (if validator provided)
    4. Metadata hashes match the current run configuration

    Parameters
    ----------
    result_path : Path
        Path to the stage's result JSON file.
    metadata_path : Path
        Path to the stage's ``_metadata.json``.
    current_meta : StageMetadata
        Metadata computed for the *current* run.
    result_validator : pydantic BaseModel subclass, optional
        If provided, the result JSON is validated against this model.
    """
    # 1. result file exists
    if not result_path.exists():
        logger.debug("Cache miss: %s does not exist", result_path)
        return False

    # 2. result file is parseable
    try:
        result_data = json.loads(result_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.debug("Cache miss: %s is not valid JSON: %s", result_path, exc)
        return False

    # 3. schema validation
    if result_validator is not None:
        try:
            result_validator.model_validate(result_data)
        except Exception as exc:
            logger.debug(
                "Cache miss: %s failed validation: %s", result_path, exc,
            )
            return False

    # 4. metadata hash match
    existing_meta = read_metadata(metadata_path)
    if existing_meta is None:
        logger.debug("Cache miss: no metadata at %s", metadata_path)
        return False

    if existing_meta != current_meta:
        logger.debug(
            "Cache miss: metadata mismatch for %s (stage=%s)",
            result_path, current_meta.stage,
        )
        return False

    logger.info("Cache hit: reusing %s (stage=%s)", result_path, current_meta.stage)
    return True
