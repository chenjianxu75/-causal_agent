from __future__ import annotations

import io
import json
from pathlib import Path

from pydantic import BaseModel

from src.cli import build_parser
from src.executors.codex_runner import CodexConfig, _extract_json, run_codex_exec
from src.pipeline.resume import compute_metadata, is_stage_cached, write_metadata
from src.pipeline.step1_edges import _STEP1_REASONING_EFFORT
from src.pipeline.step2_extract import _STEP2_REASONING_EFFORT
from src.validation.models import ClassificationOutput, step0_json_schema, step1_json_schema, step2_json_schema


def test_cli_defaults_and_flags() -> None:
    parser = build_parser()
    args = parser.parse_args([])
    assert args.codex_command == "codex"
    assert args.model == "gpt-5.5"
    assert args.reasoning_effort == "xhigh"
    assert args.sandbox == "read-only"
    assert args.timeout == 600
    # Parallelism defaults are serial (PLAN3 §CLI / API Changes).
    assert args.doc_workers == 1
    assert args.edge_workers == 1
    assert args.max_codex_concurrent == 0
    assert args.max_edges is None
    assert args.enable_step2_5 is False

    limited = parser.parse_args(["--max-edges", "10"])
    assert limited.max_edges == 10


def test_stage_reasoning_policy() -> None:
    """Step 1 is intentionally cheaper; all later Codex stages default xhigh."""
    assert _STEP1_REASONING_EFFORT == "high"
    assert _STEP2_REASONING_EFFORT == "xhigh"


def test_strict_schemas_have_additional_properties_false() -> None:
    for schema in (step0_json_schema(), step1_json_schema(), step2_json_schema()):
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"].keys())
        for defn in schema.get("$defs", {}).values():
            if defn.get("type") == "object" and "properties" in defn:
                assert defn["additionalProperties"] is False
                assert set(defn["required"]) == set(defn["properties"].keys())


def test_extract_json_handles_direct_fenced_and_substring() -> None:
    assert _extract_json('{"ok": true}') == {"ok": True}
    assert _extract_json("```json\n{\"ok\": true}\n```") == {"ok": True}
    assert _extract_json("noise\n{\"ok\": true}\nnoise") == {"ok": True}


def test_run_codex_exec_salvages_valid_json_on_nonzero_rc(monkeypatch, tmp_path: Path) -> None:
    class TempModel(BaseModel):
        ok: bool
        message: str

    class FakePopen:
        def __init__(self, *args, **kwargs) -> None:
            self.pid = 12345
            self.returncode = 1
            self.stdin = io.StringIO()
            self.stdout = io.StringIO('{"ok": true, "message": "salvaged"}')
            self.stderr = io.StringIO("internal shell command failed")

        def wait(self, timeout=None) -> int:
            return self.returncode

    monkeypatch.setattr("src.executors.codex_runner.shutil.which", lambda _: r"C:\fake\codex.cmd")
    monkeypatch.setattr("src.executors.codex_runner.subprocess.Popen", FakePopen)

    result = run_codex_exec(
        prompt="ping",
        schema=TempModel.model_json_schema(),
        artifact_dir=tmp_path / "artifacts",
        config=CodexConfig(codex_command="codex", timeout_seconds=1),
        pydantic_model=TempModel,
        max_retries=2,
    )

    assert result.success is True
    assert result.returncode == 1
    assert result.validated is not None
    assert result.validated.message == "salvaged"
    assert (tmp_path / "artifacts" / "parsed_output.json").exists()


def test_resume_metadata_cache_hit_and_miss(tmp_path: Path) -> None:
    result_path = tmp_path / "step0.json"
    meta_path = tmp_path / "step0._metadata.json"

    payload = {
        "primary_category": "associational",
        "secondary_tags": [],
        "category_signals": [],
        "confidence": "high",
        "rationale": "",
    }
    result_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    meta = compute_metadata(
        stage="step0",
        input_text="ocr",
        prompt_text="prompt",
        schema_dict=step0_json_schema(),
        model="default",
        reasoning_effort="xhigh",
    )
    write_metadata(meta, meta_path)

    assert is_stage_cached(
        result_path=result_path,
        metadata_path=meta_path,
        current_meta=meta,
        result_validator=ClassificationOutput,
    )

    changed = compute_metadata(
        stage="step0",
        input_text="ocr changed",
        prompt_text="prompt",
        schema_dict=step0_json_schema(),
        model="default",
        reasoning_effort="xhigh",
    )
    assert not is_stage_cached(
        result_path=result_path,
        metadata_path=meta_path,
        current_meta=changed,
        result_validator=ClassificationOutput,
    )
