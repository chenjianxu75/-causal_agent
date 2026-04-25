"""Smoke tests for Todo #13 (Step 2) and #14 (Step 2.5 no-op)."""
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main():
    print("=" * 60)
    print("  SMOKE TESTS: #13 (Step 2) & #14 (Step 2.5)")
    print("=" * 60)
    print()

    # ── Import tests ──────────────────────────────────────────
    print("=== Import Tests ===")
    from src.pipeline.step2_extract import run_step2, _build_shell_edge, _apply_deterministic_override
    print("  step2_extract OK")
    from src.pipeline.step2_5_reextract import run_step2_5
    print("  step2_5_reextract OK")
    from src.pipeline import run_step2, run_step2_5
    print("  pipeline __init__ OK")
    from src.validation.models import (
        MinimalEdge, EquationFormula, EquationFormulaReported,
        LiteratureEstimate, PrevalidationRecord, HardCheckResult,
        MuCore, Step1Edge, Step1Output, PaperInfo, Step1_5Output,
        step2_json_schema,
    )
    print("  models OK")
    print()

    # ── Schema generation test ────────────────────────────────
    print("=== Step 2 Schema Tests ===")
    s2 = step2_json_schema()
    assert "edge_id" in json.dumps(s2)
    assert s2.get("additionalProperties") is False, "top-level must have additionalProperties: false"
    # Check nested objects also have additionalProperties: false
    defs = s2.get("$defs", {})
    for name, defn in defs.items():
        if defn.get("type") == "object" and "properties" in defn:
            assert defn.get("additionalProperties") is False, \
                f"$defs/{name} missing additionalProperties: false"
            assert "required" in defn, f"$defs/{name} missing required"
    print(f"  schema OK ({len(defs)} $defs, all strict)")
    print()

    # ── Shell edge test ───────────────────────────────────────
    print("=== Shell Edge Tests ===")
    from src.pipeline.step2_extract import _build_shell_edge
    preval = PrevalidationRecord(
        edge_index=1,
        equation_type="E2",
        model="Cox",
        mu=MuCore(family="ratio", type="logHR", scale="log"),
        formula_skeleton="λ(t|X) = λ₀(t)·exp(β·X)",
        id_strategy="observational",
        theta_hat=-0.1744,
        ci=[-0.3285, -0.0202],
        hard_check=HardCheckResult(edge_index=1, passed=True),
    )
    shell = _build_shell_edge(
        edge_id="EV-2020-Test#1",
        paper_title="Test Paper",
        paper_abstract="Test abstract.",
        preval=preval,
    )
    assert shell.edge_id == "EV-2020-Test#1"
    assert shell.equation_type == "E2"
    assert shell.literature_estimate.model == "Cox"
    assert shell.literature_estimate.theta_hat == -0.1744
    assert shell.equation_formula.formula == ""
    # Verify it serializes cleanly
    shell_json = shell.model_dump(mode="json")
    assert len(shell_json) == 7, f"expected 7 top-level fields, got {len(shell_json)}"
    print("  shell edge construction OK")
    print("  shell edge serialization OK (7 fields)")
    print()

    # ── Deterministic override test ───────────────────────────
    print("=== Deterministic Override Tests ===")
    from src.pipeline.step2_extract import _apply_deterministic_override
    # Simulate a model output with wrong equation_type
    model_output = MinimalEdge(
        edge_id="EV-2020-Test#1",
        paper_title="Test Paper",
        paper_abstract="Test abstract.",
        equation_type="E1",  # WRONG — should be E2
        equation_formula=EquationFormula(formula="some formula"),
        equation_formula_reported=EquationFormulaReported(
            equation="some eq", source="reconstructed", model_type="logistic",
        ),
        literature_estimate=LiteratureEstimate(
            theta_hat=0.5,  # WRONG — should be -0.1744
            ci=[0.1, 0.9],  # WRONG
            model="logistic",  # WRONG — should be Cox
            equation_type="E1",  # WRONG
            equation_formula="wrong formula",
        ),
    )
    overridden = _apply_deterministic_override(model_output, preval)
    assert overridden.equation_type == "E2", f"expected E2, got {overridden.equation_type}"
    assert overridden.literature_estimate.model == "Cox"
    assert overridden.literature_estimate.theta_hat == -0.1744
    assert overridden.literature_estimate.ci == [-0.3285, -0.0202]
    assert overridden.literature_estimate.equation_type == "E2"
    # formula from model should be kept since it's non-empty
    assert overridden.literature_estimate.equation_formula == "wrong formula"
    print("  equation_type: E1 → E2 overridden OK")
    print("  model: logistic → Cox overridden OK")
    print("  theta_hat: 0.5 → -0.1744 overridden OK")
    print("  ci overridden OK")
    print("  model's non-empty formula preserved OK")

    # Test override when model formula is empty → use skeleton
    model_output2 = MinimalEdge(
        edge_id="EV-2020-Test#2",
        paper_title="Test",
        paper_abstract="Abstract",
        equation_type="E1",
        equation_formula=EquationFormula(),
        equation_formula_reported=EquationFormulaReported(),
        literature_estimate=LiteratureEstimate(
            equation_type="E1",
            equation_formula="",  # empty
        ),
    )
    overridden2 = _apply_deterministic_override(model_output2, preval)
    assert overridden2.literature_estimate.equation_formula == preval.formula_skeleton
    print("  empty formula → skeleton fallback OK")
    print()

    # ── Step 2.5 no-op test ───────────────────────────────────
    print("=== Step 2.5 No-op Tests ===")
    edges_in = [shell]
    td = Path(tempfile.mkdtemp(dir="output"))
    try:
        from src.executors.codex_runner import CodexConfig
        cfg = CodexConfig()

        # disabled (default)
        result = run_step2_5(
            edges=edges_in,
            ocr_text="test",
            doc_dir=td,
            config=cfg,
            enabled=False,
        )
        assert result is edges_in, "disabled: must return same list object"
        assert len(result) == 1
        print("  disabled → pass-through OK")

        # enabled (still no-op in v1)
        result2 = run_step2_5(
            edges=edges_in,
            ocr_text="test",
            doc_dir=td,
            config=cfg,
            enabled=True,
        )
        assert result2 is edges_in, "enabled v1: must return same list object"
        print("  enabled (v1 no-op) → pass-through OK")
    finally:
        shutil.rmtree(td)
    print()

    # ── Prompt render test ────────────────────────────────────
    print("=== Step 2 Prompt Render Test ===")
    from src.prompts.step2_extract import render as render_step2
    prompt = render_step2(
        ocr_text="Sample paper text about HR 0.84",
        edge_id="EV-2020-Test#1",
        edge_index=1,
        X="Sleep duration ≥10h vs 7h",
        Y="All-cause mortality",
        C="7h reference",
        subgroup="overall",
        outcome_type="survival",
        effect_scale="HR",
        estimate=0.84,
        ci=[0.72, 0.98],
        p_value=0.025,
        source="Table 2",
        statistical_method="Cox",
        adjustment_variables=["age", "sex", "BMI"],
        paper_title="Sleep and Mortality",
        paper_abstract="We studied sleep and death.",
        first_author="Jaiswal",
        year=2020,
        doi="10.1234/test",
        evidence_type="associational",
        prevalidated_equation_type="E2",
        prevalidated_model="Cox",
        prevalidated_theta_hat=-0.1744,
        prevalidated_ci=[-0.3285, -0.0202],
        prevalidated_formula_skeleton="λ(t|X) = λ₀(t)·exp(β·X + γᵀ·Z)",
    )
    assert "EV-2020-Test#1" in prompt
    assert "Sleep duration" in prompt
    assert "E2" in prompt
    assert "Cox" in prompt
    assert "-0.1744" in prompt
    assert "Sample paper text" in prompt
    print(f"  prompt rendered OK ({len(prompt)} chars)")
    print()

    # ── MinimalEdge round-trip serialization test ─────────────
    print("=== MinimalEdge Serialization Round-trip ===")
    full_edge = MinimalEdge(
        edge_id="EV-2020-Jaiswal#1",
        paper_title="Sleep and Mortality",
        paper_abstract="We studied sleep and death.",
        equation_type="E2",
        equation_formula=EquationFormula(
            formula="λ(t|do(X),Z) = λ₀(t)·exp(β·X + γᵀ·Z)"
        ),
        equation_formula_reported=EquationFormulaReported(
            equation="λ(t|X) = λ₀(t)·exp(β·Sleep + γᵀ·Z)",
            source="reconstructed",
            model_type="Cox",
            link_function="log",
            effect_measure="HR",
            reported_effect_value=0.84,
            reported_ci=[0.72, 0.98],
            reported_p=0.025,
            X="Sleep duration ≥10h vs 7h",
            Y="All-cause mortality",
            Z=["age", "sex", "BMI"],
        ),
        literature_estimate=LiteratureEstimate(
            theta_hat=-0.1744,
            ci=[-0.3285, -0.0202],
            ci_level=0.95,
            p_value=0.025,
            n=15000,
            design="cohort",
            grade="A",
            model="Cox",
            adjustment_set=["age", "sex", "BMI"],
            equation_type="E2",
            equation_formula="λ(t|do(X),Z) = λ₀(t)·exp(β·X + γᵀ·Z)",
        ),
    )
    dumped = full_edge.model_dump(mode="json")
    assert len(dumped) == 7
    # Round-trip
    restored = MinimalEdge.model_validate(dumped)
    assert restored.edge_id == full_edge.edge_id
    assert restored.equation_type == "E2"
    assert restored.literature_estimate.theta_hat == -0.1744
    assert restored.literature_estimate.grade == "A"
    assert len(restored.equation_formula_reported.Z) == 3
    # JSON string round-trip
    json_str = json.dumps(dumped, ensure_ascii=False, indent=2)
    re_parsed = MinimalEdge.model_validate_json(json_str)
    assert re_parsed == restored
    print("  model_dump → model_validate OK")
    print("  JSON string round-trip OK")
    print(f"  serialized size: {len(json_str)} bytes")
    print()

    print("=" * 60)
    print("  ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
