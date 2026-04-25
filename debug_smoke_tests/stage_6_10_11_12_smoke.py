"""Smoke tests for Todo #6, #10, #11, #12 implementations."""
import math
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main():
    print("=== Import Tests ===")
    from src.pipeline.doc_logger import doc_logging
    print("  doc_logger OK")
    from src.pipeline.step0_classify import run_step0, Step0Error
    print("  step0 OK")
    from src.pipeline.step1_edges import run_step1, Step1Error, _make_edge_id
    print("  step1 OK")
    from src.pipeline.step1_5_prevalidate import run_step1_5
    print("  step1_5 OK")
    from src.pipeline import doc_logging, run_step0, run_step1, run_step1_5
    print("  pipeline __init__ OK")
    print()

    # ── edge_id tests ─────────────────────────────────────────
    print("=== edge_id Tests ===")
    assert _make_edge_id(2023, "Rassy", 1) == "EV-2023-Rassy#1"
    print("  EV-2023-Rassy#1 OK")
    assert _make_edge_id(2020, "Cienfuegos", 1) == "EV-2020-Cienfuegos#1"
    print("  EV-2020-Cienfuegos#1 OK")
    assert _make_edge_id(None, None, 3) == "EV-YYYY-AUTHOR#3"
    print("  EV-YYYY-AUTHOR#3 OK")
    assert _make_edge_id(2021, "O'Brien", 2) == "EV-2021-OBrien#2"
    print("  EV-2021-OBrien#2 OK")
    print()

    # ── Step 1.5 unit tests ───────────────────────────────────
    print("=== Step 1.5 Unit Tests ===")
    from src.pipeline.step1_5_prevalidate import (
        _number_appears_in_text,
        _derive_equation_metadata,
        _precompute_theta,
    )
    from src.validation.models import Step1Edge
    print("  imports OK")

    assert _number_appears_in_text(0.84, "the HR was 0.84 (95% CI)")
    print("  number_in_text: 0.84 OK")
    assert _number_appears_in_text(None, "anything")
    print("  number_in_text: None OK")
    assert not _number_appears_in_text(99.99, "no such number here")
    print("  number_in_text: missing OK")

    # HR → E2 / Cox
    e = Step1Edge(
        edge_index=1, X="TRF vs Control", Y="Weight",
        effect_scale="HR", outcome_type="survival",
        statistical_method="Cox", estimate=0.84, ci=[0.72, 0.98],
    )
    d = _derive_equation_metadata(e, "associational", "")
    assert d["equation_type"] == "E2", f"expected E2, got {d['equation_type']}"
    assert d["model"] == "Cox", f"expected Cox, got {d['model']}"
    print("  HR→E2/Cox OK")

    t = _precompute_theta(e, d["mu"])
    assert abs(t["theta_hat"] - math.log(0.84)) < 0.001
    assert t["ci"][0] is not None
    assert abs(t["ci"][0] - math.log(0.72)) < 0.001
    print(f"  theta_hat=log(0.84)={t['theta_hat']:.4f} OK")

    # MD → E1 / linear
    e2 = Step1Edge(
        edge_index=2, X="Drug vs Placebo", Y="BP",
        effect_scale="MD", outcome_type="continuous",
        statistical_method="linear", estimate=-3.2, ci=[-5.1, -1.3],
    )
    d2 = _derive_equation_metadata(e2, "interventional", "")
    assert d2["equation_type"] == "E1"
    assert d2["model"] == "linear"
    t2 = _precompute_theta(e2, d2["mu"])
    assert t2["theta_hat"] == -3.2
    assert t2["ci"] == [-5.1, -1.3]
    print("  MD→E1/linear, theta=-3.2 OK")

    # OR → E1 / logistic
    e3 = Step1Edge(
        edge_index=3, X="Smoking vs No", Y="Cancer",
        effect_scale="OR", outcome_type="binary",
        statistical_method="logistic", estimate=2.5, ci=[1.8, 3.5],
    )
    d3 = _derive_equation_metadata(e3, "associational", "")
    assert d3["equation_type"] == "E1"
    assert d3["model"] == "logistic"
    t3 = _precompute_theta(e3, d3["mu"])
    assert abs(t3["theta_hat"] - math.log(2.5)) < 0.001
    print("  OR→E1/logistic, theta=log(2.5) OK")

    # LMM → E3
    e4 = Step1Edge(
        edge_index=4, X="Intervention vs Control", Y="Weight change",
        effect_scale="MD", outcome_type="continuous",
        statistical_method="lmm", estimate=-2.1,
    )
    d4 = _derive_equation_metadata(e4, "interventional", "")
    assert d4["equation_type"] == "E3"
    assert d4["model"] == "LMM"
    print("  LMM→E3/LMM OK")

    # Mediation → E4
    e5 = Step1Edge(
        edge_index=5, X="Diet", Y="Health",
        statistical_method="mediation", estimate=0.15,
    )
    d5 = _derive_equation_metadata(e5, "causal", "")
    assert d5["equation_type"] == "E4"
    assert d5["model"] == "mediation"
    print("  mediation→E4 OK")
    print()

    # ── Full Step 1.5 integration test ────────────────────────
    print("=== Step 1.5 Integration Test ===")
    from src.validation.models import PaperInfo, Step1Output

    paper_info = PaperInfo(
        first_author="TestAuthor",
        year=2024,
        paper_title="Test Paper Title",
        paper_abstract="Test abstract.",
    )
    step1_out = Step1Output(
        paper_info=paper_info,
        edges=[e, e2, e3, e4],
    )
    td = Path(tempfile.mkdtemp(dir="output"))
    try:
        result = run_step1_5(
            step1_output=step1_out,
            evidence_type="associational",
            ocr_text="the HR was 0.84 (0.72-0.98) and the MD was -3.2 (-5.1, -1.3) and OR 2.50 (1.80, 3.50) and change -2.1",
            doc_dir=td,
        )
        assert result.total_edges == 4
        assert result.hard_check_passed >= 0
        assert len(result.records) == 4
        assert (td / "step1_5_prevalidation.json").exists()
        print(f"  total_edges={result.total_edges} OK")
        print(f"  hard_passed={result.hard_check_passed}, hard_failed={result.hard_check_failed}")
        print(f"  eq_dist={result.equation_type_distribution}")
        for rec in result.records:
            print(f"  edge#{rec.edge_index}: {rec.equation_type}/{rec.model}, theta={rec.theta_hat}")
        print("  step1_5_prevalidation.json written OK")
    finally:
        shutil.rmtree(td)
    print()

    # ── doc_logging test ──────────────────────────────────────
    print("=== doc_logging Test ===")
    td2 = Path(tempfile.mkdtemp(dir="output"))
    try:
        with doc_logging(td2) as lg:
            lg.info("hello test")
        assert (td2 / "pipeline.log").exists()
        content = (td2 / "pipeline.log").read_text()
        assert "hello test" in content
        assert "processing started" in content.lower()
        print("  pipeline.log written OK")
    finally:
        shutil.rmtree(td2)
    print()

    print("=" * 50)
    print("ALL TESTS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()
