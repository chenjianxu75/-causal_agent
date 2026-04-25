"""Smoke tests for Todo #15 (Step 3), #16 (Step 4), #17 (Final)."""
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _make_test_edge(
    edge_id="EV-2020-Test#1",
    eq_type="E2",
    model="Cox",
    theta=-0.1744,
    ci=None,
    reported_val=0.84,
    reported_ci=None,
    reported_p=0.025,
    effect_measure="HR",
    model_type="Cox",
    grade="A",
    n=15000,
):
    """Build a full MinimalEdge for testing."""
    from src.validation.models import (
        MinimalEdge, EquationFormula, EquationFormulaReported, LiteratureEstimate,
    )
    return MinimalEdge(
        edge_id=edge_id,
        paper_title="Test Paper Title",
        paper_abstract="Test abstract.",
        equation_type=eq_type,
        equation_formula=EquationFormula(formula="lambda(t) = ..."),
        equation_formula_reported=EquationFormulaReported(
            equation="lambda(t) = ...",
            source="reconstructed",
            model_type=model_type,
            link_function="log",
            effect_measure=effect_measure,
            reported_effect_value=reported_val,
            reported_ci=reported_ci or [0.72, 0.98],
            reported_p=reported_p,
            X="Exposure vs Control",
            Y="Outcome",
            Z=["age", "sex"],
        ),
        literature_estimate=LiteratureEstimate(
            theta_hat=theta,
            ci=ci or [-0.3285, -0.0202],
            ci_level=0.95,
            p_value=0.025,
            n=n,
            design="cohort",
            grade=grade,
            model=model,
            adjustment_set=["age", "sex"],
            equation_type=eq_type,
            equation_formula="lambda(t) = ...",
        ),
    )


def main():
    print("=" * 60)
    print("  SMOKE TESTS: #15 (Step 3) & #16 (Step 4) & #17 (Final)")
    print("=" * 60)
    print()

    # ── Import tests ──────────────────────────────────────────
    print("=== Import Tests ===")
    from src.pipeline.step3_review import run_step3
    print("  step3_review OK")
    from src.pipeline.step4_audit import run_step4
    print("  step4_audit OK")
    from src.pipeline.step17_final import run_final_enforcement
    print("  step17_final OK")
    from src.pipeline import run_step3, run_step4, run_final_enforcement
    print("  pipeline __init__ OK")
    print()

    # ── Build test edges ──────────────────────────────────────
    e1 = _make_test_edge("EV-2020-Test#1")
    e2 = _make_test_edge("EV-2020-Test#2", theta=-0.2231, reported_val=0.80,
                          reported_ci=[0.65, 0.98], ci=[-0.4308, -0.0202])
    e3 = _make_test_edge("EV-2020-Test#3", eq_type="E1", model="linear",
                          model_type="linear", theta=-3.2, reported_val=-3.2,
                          effect_measure="MD", reported_ci=[-5.1, -1.3],
                          ci=[-5.1, -1.3])
    edges = [e1, e2, e3]

    from src.validation.models import (
        HardCheckResult, MuCore, PaperInfo, PrevalidationRecord, Step1Edge,
        Step1Output, Step1_5Output,
    )

    step1_edges = []
    records = []
    for i, edge in enumerate(edges, start=1):
        step1_edge = Step1Edge(
            edge_index=i,
            X=edge.equation_formula_reported.X,
            Y=edge.equation_formula_reported.Y,
            effect_scale=edge.equation_formula_reported.effect_measure,
            outcome_type="survival" if edge.equation_type == "E2" else "continuous",
            statistical_method=edge.literature_estimate.model,
            estimate=edge.equation_formula_reported.reported_effect_value,
            ci=edge.equation_formula_reported.reported_ci,
            p_value=edge.equation_formula_reported.reported_p,
            significant=True,
            notes="synthetic test row",
        )
        step1_edge.__dict__["edge_id"] = edge.edge_id
        step1_edges.append(step1_edge)
        records.append(
            PrevalidationRecord(
                edge_index=i,
                equation_type=edge.equation_type,
                model=edge.literature_estimate.model or "linear",
                mu=MuCore(
                    family="ratio" if edge.equation_type == "E2" else "difference",
                    type=edge.equation_formula_reported.effect_measure,
                    scale="log" if edge.equation_type == "E2" else "identity",
                ),
                formula_skeleton=edge.equation_formula.formula,
                id_strategy="observational",
                theta_hat=edge.literature_estimate.theta_hat,
                ci=edge.literature_estimate.ci,
                hard_check=HardCheckResult(edge_index=i, passed=True),
            )
        )

    step1_output = Step1Output(
        paper_info=PaperInfo(
            first_author="Test",
            year=2020,
            doi="10.1000/test",
            short_title="Test",
            paper_title="Test Paper Title",
            paper_abstract="Test abstract.",
        ),
        edges=step1_edges,
    )
    step1_5_output = Step1_5Output(
        total_edges=len(records),
        hard_check_passed=len(records),
        hard_check_failed=0,
        equation_type_distribution={"E1": len(records)},
        records=records,
    )

    td = Path(tempfile.mkdtemp(dir="output"))
    try:
        # ── Step 3 tests ──────────────────────────────────────
        print("=== Step 3 Review Tests ===")
        report3 = run_step3(edges=edges, doc_dir=td)

        assert report3["total_edges"] == 3
        assert (td / "step3_review.json").exists()
        print(f"  total_edges={report3['total_edges']} OK")

        # All checks should pass with our clean test data
        for c in report3["checks"]:
            status = "PASS" if c.get("passed", True) else "FAIL"
            print(f"  {c['check']}: {status} — {c.get('message', '')}")

        assert report3["all_passed"], "Expected all checks to pass on clean data"
        print(f"  all_passed=True OK")
        print(f"  fill_rate={report3['fill_rate']['overall']}% OK")
        print(f"  action_items={len(report3['action_items'])} OK")
        print()

        # Step 3 with title inconsistency
        print("=== Step 3 Title Inconsistency Test ===")
        e_bad_title = _make_test_edge("EV-2020-Test#4")
        e_bad_title.paper_title = "DIFFERENT TITLE"
        report3b = run_step3(edges=[e1, e_bad_title], doc_dir=td)
        title_check = [c for c in report3b["checks"] if c["check"] == "paper_title_consistency"][0]
        assert not title_check["passed"], "Expected title inconsistency to fail"
        print(f"  title inconsistency detected OK")
        print()

        # Step 3 with spot-check (no-op)
        print("=== Step 3 Spot-check Stub Test ===")
        report3c = run_step3(edges=edges, doc_dir=td, enable_spot_check=True)
        assert report3c["spot_check"] == {"status": "not_implemented"}
        print("  spot_check stub OK")
        print()

        # ── Step 4 tests ──────────────────────────────────────
        print("=== Step 4 Audit Tests (clean data) ===")
        ocr_text = "HR 0.84 (0.72-0.98) p=0.025 and HR 0.80 (0.65-0.98) and MD -3.2 (-5.1, -1.3)"
        fixed, report4 = run_step4(
            edges=edges,
            step1_output=step1_output,
            step1_5_output=step1_5_output,
            ocr_text=ocr_text,
            doc_dir=td,
        )

        assert report4["total_edges"] == 3
        assert (td / "step4_audit.json").exists()
        print(f"  total_edges={report4['total_edges']} OK")
        print(f"  total_issues={report4['total_issues']}")
        print(f"  fixes_applied={report4['fixes_applied']}")
        print()

        # Step 4 with hallucinated value
        print("=== Step 4 Hallucination Auto-fix Test ===")
        e_halluc = _make_test_edge("EV-2020-Halluc#1", reported_val=99.99)
        ocr_no_halluc = "HR 0.84 only"
        fixed_h, report_h = run_step4(
            edges=[e_halluc], step1_output=step1_output, step1_5_output=step1_5_output,
            ocr_text=ocr_no_halluc, doc_dir=td
        )
        halluc_issues = [i for i in report_h["issues"] if "hallucination" in i["check"]]
        assert len(halluc_issues) > 0, "Expected hallucination detection"
        assert fixed_h[0].equation_formula_reported.reported_effect_value is None, \
            "Expected nullified reported_effect_value"
        print(f"  hallucination detected: {len(halluc_issues)} issue(s)")
        print(f"  auto-fix nullify OK")
        print()

        # Step 4 with CI logic error
        print("=== Step 4 CI Logic Auto-fix Test ===")
        e_bad_ci = _make_test_edge("EV-2020-BadCI#1", reported_val=0.84,
                                    reported_ci=[0.99, 1.50])  # CI doesn't bracket 0.84
        _, report_ci = run_step4(
            edges=[e_bad_ci], step1_output=step1_output, step1_5_output=step1_5_output,
            ocr_text="HR 0.84 (0.99-1.50)", doc_dir=td
        )
        ci_issues = [i for i in report_ci["issues"] if i["check"] == "ci_logic"]
        assert len(ci_issues) > 0, "Expected CI logic issue"
        assert e_bad_ci.equation_formula_reported.reported_effect_value is None, \
            "Expected clear_ci_and_effect"
        print(f"  CI logic error detected OK")
        print(f"  auto-fix clear_ci_and_effect OK")
        print()

        # Step 4 with equation_type mismatch
        print("=== Step 4 Equation Type Sync Test ===")
        e_eq_mismatch = _make_test_edge("EV-2020-EqMM#1")
        e_eq_mismatch.literature_estimate.equation_type = "E1"  # mismatch with top-level E2
        _, report_eq = run_step4(
            edges=[e_eq_mismatch], step1_output=step1_output, step1_5_output=step1_5_output,
            ocr_text="HR 0.84 (0.72-0.98) p=0.025", doc_dir=td
        )
        eq_issues = [i for i in report_eq["issues"] if i["check"] == "equation_type_sync"]
        assert len(eq_issues) > 0
        assert e_eq_mismatch.literature_estimate.equation_type == "E2", \
            "Expected auto-sync to top-level"
        print(f"  equation_type sync detected + fixed OK")
        print()

        # Step 4 cross-edge theta duplication
        print("=== Step 4 Cross-edge Theta Duplication Test ===")
        e_dup1 = _make_test_edge("EV-2020-Dup#1", theta=-0.1744)
        e_dup2 = _make_test_edge("EV-2020-Dup#2", theta=-0.1744)
        _, report_dup = run_step4(
            edges=[e_dup1, e_dup2],
            step1_output=step1_output,
            step1_5_output=step1_5_output,
            ocr_text="HR 0.84 (0.72-0.98) p=0.025",
            doc_dir=td,
        )
        dup_issues = [i for i in report_dup["issues"]
                      if i["check"] == "cross_edge_theta_duplication"]
        assert len(dup_issues) > 0
        print(f"  cross-edge theta duplication detected OK")
        print()

        # Step 4 Phase B stub
        print("=== Step 4 LLM Audit Stub Test ===")
        _, report_llm = run_step4(
            edges=[e1], step1_output=step1_output, step1_5_output=step1_5_output,
            ocr_text="HR 0.84 (0.72-0.98) p=0.025",
            doc_dir=td, enable_llm_audit=True,
        )
        assert report_llm["llm_audit"] == {
            "enabled": True,
            "attempted": 0,
            "accepted": 0,
            "rejected": 0,
        }
        assert report_llm["edge_decisions"][0]["llm_reconstruction_attempted"] is False
        assert "llm_reconstruction_rejected_reasons" in report_llm["edge_decisions"][0]
        print("  Phase B LLM audit gating OK")
        print()

        # ── Final enforcement tests ───────────────────────────
        print("=== Final Schema Enforcement Tests ===")
        final_edges = [e1, e2, e3]
        result = run_final_enforcement(edges=final_edges, doc_dir=td)

        assert (td / "edges.json").exists()
        assert len(result) == 3
        print(f"  edges.json written OK ({len(result)} edges)")

        # Verify exactly 7 top-level keys
        for i, d in enumerate(result):
            assert len(d) == 7, f"Edge {i}: expected 7 keys, got {len(d)}"
            expected_keys = {
                "edge_id", "paper_title", "paper_abstract",
                "equation_type", "equation_formula",
                "equation_formula_reported", "literature_estimate",
            }
            assert set(d.keys()) == expected_keys, f"Edge {i}: wrong keys"
        print("  all edges have exactly 7 top-level keys OK")

        # Round-trip: read edges.json and validate
        from src.validation.models import MinimalEdge
        raw = json.loads((td / "edges.json").read_text(encoding="utf-8"))
        for d in raw:
            MinimalEdge.model_validate(d)
        print("  edges.json round-trip validation OK")
        print()

    finally:
        shutil.rmtree(td)

    print("=" * 60)
    print("  ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
