from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GT_ROOT = Path(os.environ.get("CAUSAL_AGENT_GT_ROOT", PROJECT_ROOT / "gt" / "output"))
OCR_ROOT = GT_ROOT / "OCR"
REAL_SMOKE_ROOT = PROJECT_ROOT / "output" / "_stage_tests" / "real_doc_smoke"
CACHED_DOC_BASENAME = "Association of Sleep Duration and Variability With Body Mass Index"
CACHED_DOC_DIR = REAL_SMOKE_ROOT / CACHED_DOC_BASENAME
CACHED_OCR_PATH = OCR_ROOT / f"{CACHED_DOC_BASENAME}.md"
GT_MANIFEST_PATH = PROJECT_ROOT / "tests" / "fixtures" / "gt_manifest.json"


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def gt_root() -> Path:
    return GT_ROOT


@pytest.fixture(scope="session")
def ocr_root() -> Path:
    return OCR_ROOT


@pytest.fixture(scope="session")
def real_smoke_root() -> Path:
    return REAL_SMOKE_ROOT


@pytest.fixture(scope="session")
def cached_doc_path() -> Path:
    return CACHED_OCR_PATH


@pytest.fixture(scope="session")
def gt_manifest_path() -> Path:
    return GT_MANIFEST_PATH


@pytest.fixture
def copied_cached_output(tmp_path: Path) -> dict[str, Path]:
    if not CACHED_DOC_DIR.exists() or not CACHED_OCR_PATH.exists():
        pytest.skip(
            "cached real-doc integration fixture not available; set "
            "CAUSAL_AGENT_GT_ROOT and prepare output/_stage_tests/real_doc_smoke "
            "to run this test"
        )

    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    copied_doc_dir = output_dir / CACHED_DOC_BASENAME
    shutil.copytree(CACHED_DOC_DIR, copied_doc_dir)

    summary_src = REAL_SMOKE_ROOT / "batch_summary.json"
    if summary_src.exists():
        shutil.copy2(summary_src, output_dir / "batch_summary.json")

    ocr_text = CACHED_OCR_PATH.read_text(encoding="utf-8-sig")

    from src.pipeline.resume import compute_metadata, write_metadata
    from src.prompts.step0_classify import render as render_step0
    from src.prompts.step1_edges import render as render_step1
    from src.prompts.step2_extract import render as render_step2
    from src.pipeline.step1_5_prevalidate import run_step1_5
    from src.pipeline.step1_6_select import run_step1_6
    from src.pipeline.step1_edges import _STEP1_REASONING_EFFORT, _make_edge_id
    from src.validation.models import (
        ClassificationOutput,
        Step1Output,
        step0_json_schema,
        step1_json_schema,
        step2_json_schema,
    )

    step0_path = copied_doc_dir / "step0_classification.json"
    step1_path = copied_doc_dir / "step1_edges.json"
    step0_data = json.loads(step0_path.read_text(encoding="utf-8"))
    step0 = ClassificationOutput.model_validate(step0_data)

    step1_data = json.loads(step1_path.read_text(encoding="utf-8"))
    persisted_edge_ids = [edge_data.get("edge_id") for edge_data in step1_data.get("edges", [])]
    for edge_data in step1_data.get("edges", []):
        edge_data.pop("edge_id", None)
    step1 = Step1Output.model_validate(step1_data)
    edge_num_offset = 1 if step1.edges and min(edge.edge_index for edge in step1.edges) == 0 else 0
    for idx, edge in enumerate(step1.edges):
        edge_num = edge.edge_index + edge_num_offset
        edge.__dict__["edge_id"] = persisted_edge_ids[idx] or _make_edge_id(
            step1.paper_info.year,
            step1.paper_info.first_author,
            edge_num,
        )

    step1_5 = run_step1_5(
        step1_output=step1,
        evidence_type=step0.primary_category,
        ocr_text=ocr_text,
        doc_dir=copied_doc_dir,
    )
    selection = run_step1_6(
        step1_output=step1,
        step1_5_output=step1_5,
        doc_dir=copied_doc_dir,
    )
    step1 = selection.step1_output
    step1_5 = selection.step1_5_output

    step0_meta = compute_metadata(
        stage="step0",
        input_text=ocr_text,
        prompt_text=render_step0(ocr_text=ocr_text),
        schema_dict=step0_json_schema(),
        model="default",
        reasoning_effort="xhigh",
    )
    write_metadata(step0_meta, copied_doc_dir / "step0_classification._metadata.json")

    step1_meta = compute_metadata(
        stage="step1",
        input_text=ocr_text,
        prompt_text=render_step1(
            ocr_text=ocr_text,
            evidence_type=step0.primary_category,
        ),
        schema_dict=step1_json_schema(),
        model="default",
        reasoning_effort=_STEP1_REASONING_EFFORT,
    )
    write_metadata(step1_meta, copied_doc_dir / "step1_edges._metadata.json")

    first_edge = step1.edges[0]
    first_preval = step1_5.records[0]
    representative_prompt = render_step2(
        ocr_text="<OCR_PLACEHOLDER>",
        edge_id=first_edge.__dict__.get("edge_id", ""),
        edge_index=first_edge.edge_index,
        X=first_edge.X,
        Y=first_edge.Y,
        C=first_edge.C,
        subgroup=first_edge.subgroup,
        outcome_type=first_edge.outcome_type,
        effect_scale=first_edge.effect_scale,
        estimate=first_edge.estimate,
        ci=first_edge.ci,
        p_value=first_edge.p_value,
        source=first_edge.source,
        statistical_method=first_edge.statistical_method,
        adjustment_variables=first_edge.adjustment_variables,
        paper_title=step1.paper_info.paper_title,
        paper_abstract=step1.paper_info.paper_abstract,
        first_author=step1.paper_info.first_author,
        year=step1.paper_info.year,
        doi=step1.paper_info.doi,
        evidence_type=step0.primary_category,
        prevalidated_equation_type=first_preval.equation_type,
        prevalidated_model=first_preval.model,
        prevalidated_theta_hat=first_preval.theta_hat,
        prevalidated_ci=list(first_preval.ci),
        prevalidated_formula_skeleton=first_preval.formula_skeleton,
    )
    combined_input = json.dumps(
        {
            "ocr_text": ocr_text,
            "step1_output": step1.model_dump(mode="json"),
            "step1_5_output": step1_5.model_dump(mode="json"),
            "evidence_type": step0.primary_category,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    step2_meta = compute_metadata(
        stage="step2",
        input_text=combined_input,
        prompt_text=representative_prompt,
        schema_dict=step2_json_schema(),
        model="default",
        reasoning_effort="xhigh",
    )
    write_metadata(step2_meta, copied_doc_dir / "step2_edges._metadata.json")

    return {
        "output_dir": output_dir,
        "doc_dir": copied_doc_dir,
        "doc_path": CACHED_OCR_PATH,
    }
