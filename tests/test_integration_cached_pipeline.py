from __future__ import annotations

import json
from pathlib import Path

from src.executors.codex_runner import CodexConfig
from src.pipeline.orchestrator import run_document


def _count_command_artifacts(root: Path) -> int:
    return sum(1 for _ in root.rglob("command_attempt*.json"))


def test_run_document_resume_reuses_cached_outputs(copied_cached_output: dict[str, Path]) -> None:
    output_dir = copied_cached_output["output_dir"]
    doc_dir = copied_cached_output["doc_dir"]
    doc_path = copied_cached_output["doc_path"]

    before = _count_command_artifacts(doc_dir)

    result = run_document(
        doc_path=doc_path,
        output_dir=output_dir,
        codex_config=CodexConfig(timeout_seconds=5),
        resume=True,
    )

    after = _count_command_artifacts(doc_dir)
    assert result.success is True
    assert result.num_edges == 2
    assert result.stage_reached == "final"
    assert after == before

    edges = json.loads((doc_dir / "edges.json").read_text(encoding="utf-8"))
    assert len(edges) == 2
    assert [edge["edge_id"] for edge in edges] == [
        "EV-2020-Jaiswal#3",
        "EV-2020-Jaiswal#4",
    ]
    assert set(edges[0].keys()) == {
        "edge_id",
        "paper_title",
        "paper_abstract",
        "equation_type",
        "equation_formula",
        "equation_formula_reported",
        "literature_estimate",
    }
