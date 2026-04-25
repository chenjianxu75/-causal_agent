from __future__ import annotations

import math
from pathlib import Path

from src.executors.codex_runner import CodexConfig
from src.pipeline.step1_5_prevalidate import _derive_equation_metadata, _number_appears_in_text, _precompute_theta
from src.pipeline.step1_edges import _make_edge_id
from src.pipeline.step17_final import FinalEnforcementError, run_final_enforcement
from src.pipeline.step2_5_reextract import run_step2_5
from src.pipeline.step2_extract import (
    _apply_deterministic_override,
    _apply_p_value_fallback,
    _build_shell_edge,
    _resolve_edge_p_value,
)
from src.pipeline.step3_review import run_step3
from src.pipeline.step4_audit import run_step4
from src.validation.models import (
    EquationFormula,
    EquationFormulaReported,
    HardCheckResult,
    LiteratureEstimate,
    MinimalEdge,
    MuCore,
    PaperInfo,
    PrevalidationRecord,
    Step1Edge,
    Step1Output,
    Step1_5Output,
)


def _make_test_edge(
    *,
    edge_id: str = "EV-2020-Test#1",
    eq_type: str = "E2",
    model: str = "Cox",
    theta: float | None = -0.1744,
    ci: list[float | None] | None = None,
    reported_val: float | None = 0.84,
    reported_ci: list[float | None] | None = None,
    reported_p: float | None = 0.025,
    effect_measure: str = "HR",
    model_type: str = "Cox",
) -> MinimalEdge:
    return MinimalEdge(
        edge_id=edge_id,
        paper_title="Test Paper Title",
        paper_abstract="Test abstract.",
        equation_type=eq_type,
        equation_formula=EquationFormula(formula="formula(x)"),
        equation_formula_reported=EquationFormulaReported(
            equation="reported(x)",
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
            n=15000,
            design="cohort",
            grade="A",
            model=model,
            adjustment_set=["age", "sex"],
            equation_type=eq_type,
            equation_formula="formula(x)",
        ),
    )


def _make_step1_context(
    *,
    edges: list[Step1Edge],
    records: list[PrevalidationRecord],
) -> tuple[Step1Output, Step1_5Output]:
    return (
        Step1Output(
            paper_info=PaperInfo(
                first_author="Test",
                year=2020,
                doi="10.1000/test",
                short_title="Test",
                paper_title="Test Paper Title",
                paper_abstract="Test abstract.",
            ),
            edges=edges,
        ),
        Step1_5Output(
            total_edges=len(records),
            hard_check_passed=len(records),
            hard_check_failed=0,
            equation_type_distribution={"E1": len(records)},
            records=records,
        ),
    )


def test_make_edge_id_is_deterministic() -> None:
    assert _make_edge_id(2023, "Rassy", 1) == "EV-2023-Rassy#1"
    assert _make_edge_id(2021, "O'Brien", 2) == "EV-2021-OBrien#2"
    assert _make_edge_id(None, None, 3) == "EV-YYYY-AUTHOR#3"


def test_step1_5_equation_and_theta_derivation() -> None:
    assert _number_appears_in_text(0.84, "the HR was 0.84 (95% CI)")
    assert not _number_appears_in_text(99.99, "no such number here")

    hr_edge = Step1Edge(
        edge_index=1,
        X="TRF vs Control",
        Y="Weight",
        effect_scale="HR",
        outcome_type="survival",
        statistical_method="Cox",
        estimate=0.84,
        ci=[0.72, 0.98],
    )
    meta = _derive_equation_metadata(hr_edge, "associational", "")
    assert meta["equation_type"] == "E2"
    assert meta["model"] == "Cox"
    theta = _precompute_theta(hr_edge, meta["mu"])
    assert math.isclose(theta["theta_hat"], math.log(0.84), abs_tol=1e-3)

    md_edge = Step1Edge(
        edge_index=2,
        X="Drug vs Placebo",
        Y="BP",
        effect_scale="MD",
        outcome_type="continuous",
        statistical_method="linear",
        estimate=-3.2,
        ci=[-5.1, -1.3],
    )
    md_meta = _derive_equation_metadata(md_edge, "interventional", "")
    assert md_meta["equation_type"] == "E1"
    assert md_meta["model"] == "linear"
    md_theta = _precompute_theta(md_edge, md_meta["mu"])
    assert md_theta["theta_hat"] == -3.2
    assert md_theta["ci"] == [-5.1, -1.3]


def test_step1_5_crude_incidence_rate_stays_identity_scale() -> None:
    edge = Step1Edge(
        edge_index=1,
        X="Sleep duration <=5 h/day",
        Y="Incident type 2 diabetes incidence rate per 1000 person-years",
        outcome_type="survival",
        effect_scale="IR",
        statistical_method="descriptive_rate",
        estimate=4.26,
        ci=[3.95, 4.58],
        source="Table 2",
        notes="708 cases over 166,337 person-years",
    )

    meta = _derive_equation_metadata(edge, "associational", "")
    theta = _precompute_theta(edge, meta["mu"])

    assert meta["equation_type"] == "E1"
    assert meta["model"] == "descriptive_rate"
    assert meta["mu"] == {"family": "difference", "type": "IR", "scale": "identity"}
    assert "do(" not in meta["formula_skeleton"]
    assert theta["theta_hat"] == 4.26
    assert theta["ci"] == [3.95, 4.58]
    assert theta["reported_value"] == 4.26
    assert theta["reported_ci"] == [3.95, 4.58]

    old_style_edge = Step1Edge(
        edge_index=2,
        X="Sleep duration 6 h/day",
        Y="Incident type 2 diabetes incidence rate per 1000 person-years",
        outcome_type="survival",
        effect_scale="other",
        statistical_method="other",
        estimate=3.00,
        ci=[2.86, 3.14],
        source="Table 2",
        notes="1750 cases over 583,673 person-years",
    )
    old_meta = _derive_equation_metadata(old_style_edge, "associational", "")
    old_theta = _precompute_theta(old_style_edge, old_meta["mu"])

    assert old_meta["equation_type"] == "E1"
    assert old_meta["model"] == "descriptive_rate"
    assert old_meta["mu"]["type"] == "IR"
    assert old_theta["theta_hat"] == 3.00
    assert old_theta["ci"] == [2.86, 3.14]


def test_step2_shell_edge_and_deterministic_override(tmp_path: Path) -> None:
    preval = PrevalidationRecord(
        edge_index=1,
        equation_type="E2",
        model="Cox",
        mu=MuCore(family="ratio", type="logHR", scale="log"),
        formula_skeleton="lambda(t)=lambda0(t)*exp(beta*x)",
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
        p_value=0.001,
    )
    assert shell.equation_formula.formula == ""
    assert shell.literature_estimate.model == "Cox"
    assert shell.literature_estimate.theta_hat == -0.1744
    assert shell.literature_estimate.p_value == 0.001

    wrong = _make_test_edge(eq_type="E1", model="logistic", theta=0.5, ci=[0.1, 0.9], reported_val=0.84)
    wrong.literature_estimate.equation_type = "E1"
    wrong.literature_estimate.equation_formula = ""
    overridden = _apply_deterministic_override(wrong, preval)
    assert overridden.equation_type == "E2"
    assert overridden.literature_estimate.model == "Cox"
    assert overridden.literature_estimate.theta_hat == -0.1744
    assert overridden.literature_estimate.ci == [-0.3285, -0.0202]
    assert overridden.literature_estimate.equation_formula == preval.formula_skeleton

    descriptive_preval = PrevalidationRecord(
        edge_index=2,
        equation_type="E1",
        model="descriptive_rate",
        mu=MuCore(family="difference", type="IR", scale="identity"),
        formula_skeleton="IR_X = events_X / person_years_X * 1000",
        id_strategy="observational",
        theta_hat=4.26,
        ci=[3.95, 4.58],
        hard_check=HardCheckResult(edge_index=2, passed=True),
    )
    cox_wrapped = _make_test_edge(
        eq_type="E2",
        model="Cox",
        theta=math.log(4.26),
        ci=[math.log(3.95), math.log(4.58)],
        reported_val=4.26,
        reported_ci=[3.95, 4.58],
        effect_measure="IR",
        model_type="Cox",
    )
    fixed = _apply_deterministic_override(cox_wrapped, descriptive_preval)
    assert fixed.equation_type == "E1"
    assert fixed.literature_estimate.model == "descriptive_rate"
    assert fixed.literature_estimate.theta_hat == 4.26
    assert fixed.literature_estimate.ci == [3.95, 4.58]
    assert fixed.equation_formula_reported.model_type == "descriptive_rate"
    assert fixed.equation_formula_reported.link_function == "identity"
    assert fixed.equation_formula_reported.effect_measure == "IR"
    assert "do(" not in fixed.equation_formula.formula

    passthrough = run_step2_5(
        edges=[shell],
        ocr_text="test",
        doc_dir=tmp_path,
        config=CodexConfig(timeout_seconds=1),
        enabled=False,
    )
    assert passthrough[0].edge_id == "EV-2020-Test#1"


def test_step2_p_value_policy_resolution_and_fallback() -> None:
    assert _resolve_edge_p_value(0.023, None) == 0.023
    assert _resolve_edge_p_value("< 0.001", None) == 0.001
    assert _resolve_edge_p_value("with significant P values after Bonferroni correction", None) == 0.001
    assert _resolve_edge_p_value("not significant", None) is None
    assert _resolve_edge_p_value(None, True) == 0.001
    assert _resolve_edge_p_value(None, False) is None

    step1_edge = Step1Edge(
        edge_index=1,
        X="Exposure vs Control",
        Y="Outcome",
        significant=True,
    )
    extracted = _make_test_edge(reported_p=None)
    extracted.literature_estimate.p_value = None
    filled = _apply_p_value_fallback(extracted, step1_edge)
    assert filled.equation_formula_reported.reported_p == 0.001
    assert filled.literature_estimate.p_value == 0.001


def test_step4_preserves_significance_only_p_policy(tmp_path: Path) -> None:
    edge = _make_test_edge(reported_p=0.001)
    edge.literature_estimate.p_value = 0.001

    step1_edge = Step1Edge(
        edge_index=1,
        X=edge.equation_formula_reported.X,
        Y=edge.equation_formula_reported.Y,
        effect_scale=edge.equation_formula_reported.effect_measure,
        outcome_type="survival",
        statistical_method=edge.literature_estimate.model,
        estimate=edge.equation_formula_reported.reported_effect_value,
        ci=edge.equation_formula_reported.reported_ci,
        p_value=None,
        significant=True,
        notes="HR 0.84 with significant P values after Bonferroni correction",
    )
    step1_edge.__dict__["edge_id"] = edge.edge_id
    record = PrevalidationRecord(
        edge_index=1,
        equation_type=edge.equation_type,
        model=edge.literature_estimate.model or "Cox",
        mu=MuCore(family="ratio", type="HR", scale="log"),
        formula_skeleton=edge.equation_formula.formula,
        id_strategy="observational",
        theta_hat=edge.literature_estimate.theta_hat,
        ci=edge.literature_estimate.ci,
        hard_check=HardCheckResult(edge_index=1, passed=True),
    )
    step1_output, step1_5_output = _make_step1_context(
        edges=[step1_edge],
        records=[record],
    )

    kept, report = run_step4(
        edges=[edge],
        step1_output=step1_output,
        step1_5_output=step1_5_output,
        ocr_text=(
            "HR 0.84 (95% CI 0.72 to 0.98) with significant P values "
            "after Bonferroni correction."
        ),
        doc_dir=tmp_path,
    )

    assert len(kept) == 1
    assert kept[0].equation_formula_reported.reported_p == 0.001
    assert kept[0].literature_estimate.p_value == 0.001
    assert not any(
        issue["check"] == "hallucination_reported_p"
        for issue in report["issues"]
    )


def test_step3_step4_and_final_roundtrip(tmp_path: Path) -> None:
    e1 = _make_test_edge(edge_id="EV-2020-Test#1")
    e2 = _make_test_edge(
        edge_id="EV-2020-Test#2",
        theta=-0.2231,
        reported_val=0.80,
        reported_ci=[0.65, 0.98],
        ci=[-0.4308, -0.0202],
    )
    e3 = _make_test_edge(
        edge_id="EV-2020-Test#3",
        eq_type="E1",
        model="linear",
        model_type="linear",
        theta=-3.2,
        reported_val=-3.2,
        effect_measure="MD",
        reported_ci=[-5.1, -1.3],
        ci=[-5.1, -1.3],
    )

    report3 = run_step3(edges=[e1, e2, e3], doc_dir=tmp_path)
    assert report3["all_passed"] is True
    assert report3["fill_rate"]["overall"] > 0

    step1_edges = []
    records = []
    for i, edge in enumerate([e1, e2, e3], start=1):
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
    step1_output, step1_5_output = _make_step1_context(edges=step1_edges, records=records)

    fixed_edges, report4 = run_step4(
        edges=[e1, e2, e3],
        step1_output=step1_output,
        step1_5_output=step1_5_output,
        ocr_text="HR 0.84 (0.72-0.98) p=0.025 and HR 0.80 (0.65-0.98) and MD -3.2 (-5.1, -1.3)",
        doc_dir=tmp_path,
    )
    assert report4["total_edges"] == 3
    final_edges = run_final_enforcement(edges=fixed_edges, doc_dir=tmp_path)
    assert len(final_edges) == 3
    assert set(final_edges[0].keys()) == {
        "edge_id",
        "paper_title",
        "paper_abstract",
        "equation_type",
        "equation_formula",
        "equation_formula_reported",
        "literature_estimate",
    }


def test_final_enforcement_raises_on_invalid_edge(tmp_path: Path) -> None:
    bad_edge = _make_test_edge()
    bad_edge.literature_estimate.equation_type = None
    try:
        run_final_enforcement(edges=[bad_edge], doc_dir=tmp_path)
    except FinalEnforcementError:
        pass
    else:
        raise AssertionError("Expected FinalEnforcementError on inconsistent edge")


def test_step4_repairs_third_paper_table2_crude_ir_cox_wrapping(tmp_path: Path) -> None:
    table2_rows = [
        (1, "Sleep duration <=5 h/day", 4.26, [3.95, 4.58], "708 cases over 166,337 person-years"),
        (2, "Sleep duration 6 h/day", 3.00, [2.86, 3.14], "1750 cases over 583,673 person-years"),
        (3, "Sleep duration 7 h/day", 2.11, [2.03, 2.20], "2511 cases over 1,187,349 person-years"),
    ]

    edges: list[MinimalEdge] = []
    step1_edges: list[Step1Edge] = []
    records: list[PrevalidationRecord] = []

    for edge_index, x_label, ir, ci, notes in table2_rows:
        edge_id = f"EV-2025-Wright#{edge_index}"
        edge = _make_test_edge(
            edge_id=edge_id,
            eq_type="E2",
            model="Cox",
            model_type="Cox",
            theta=round(math.log(ir), 4),
            ci=[round(math.log(ci[0]), 4), round(math.log(ci[1]), 4)],
            reported_val=ir,
            reported_ci=ci,
            reported_p=None,
            effect_measure="IR",
        )
        edge.equation_formula.formula = f"λ(t|do({x_label}),Z) = λ0(t)·exp(β·X)"
        edge.equation_formula_reported.equation = edge.equation_formula.formula
        edge.equation_formula_reported.X = x_label
        edge.equation_formula_reported.Y = (
            "Incident type 2 diabetes incidence rate per 1000 person-years"
        )
        edge.literature_estimate.equation_formula = edge.equation_formula.formula
        edge.literature_estimate.p_value = None
        edges.append(edge)

        step1_edge = Step1Edge(
            edge_index=edge_index,
            X=x_label,
            Y="Incident type 2 diabetes incidence rate per 1000 person-years",
            outcome_type="survival",
            effect_scale="other" if edge_index == 1 else "IR",
            estimate=ir,
            ci=ci,
            p_value=None,
            significant=None,
            source="Table 2",
            has_numeric_estimate=True,
            statistical_method="other" if edge_index == 1 else "descriptive_rate",
            notes=notes,
        )
        step1_edge.__dict__["edge_id"] = edge_id
        step1_edges.append(step1_edge)
        records.append(
            PrevalidationRecord(
                edge_index=edge_index,
                equation_type="E2",
                model="Cox",
                mu=MuCore(family="ratio", type="HR", scale="log"),
                formula_skeleton=edge.equation_formula.formula,
                id_strategy="observational",
                theta_hat=edge.literature_estimate.theta_hat,
                ci=edge.literature_estimate.ci,
                hard_check=HardCheckResult(edge_index=edge_index, passed=True),
            )
        )

    step1_output, step1_5_output = _make_step1_context(
        edges=step1_edges,
        records=records,
    )
    kept, report = run_step4(
        edges=edges,
        step1_output=step1_output,
        step1_5_output=step1_5_output,
        ocr_text=(
            "Table 2 reports incidence rate per 1000 person-years. "
            "Sleep duration <=5 h/day: 4.26 (95% CI 3.95, 4.58), "
            "708 cases over 166,337 person-years. "
            "Sleep duration 6 h/day: 3.00 (95% CI 2.86, 3.14), "
            "1750 cases over 583,673 person-years. "
            "Sleep duration 7 h/day: 2.11 (95% CI 2.03, 2.20), "
            "2511 cases over 1,187,349 person-years."
        ),
        doc_dir=tmp_path,
    )

    assert len(kept) == 3
    crude_fixes = [
        issue for issue in report["issues"]
        if issue["check"] == "crude_incidence_rate_semantics"
    ]
    assert len(crude_fixes) == 3

    for edge, (_, _, ir, ci, _) in zip(kept, table2_rows):
        assert edge.equation_type == "E1"
        assert edge.equation_formula_reported.model_type == "descriptive_rate"
        assert edge.literature_estimate.model == "descriptive_rate"
        assert edge.equation_formula_reported.link_function == "identity"
        assert edge.equation_formula_reported.effect_measure == "IR"
        assert edge.literature_estimate.theta_hat == ir
        assert edge.literature_estimate.ci == ci
        assert edge.equation_formula_reported.reported_effect_value == ir
        assert edge.equation_formula_reported.reported_ci == ci
        assert edge.literature_estimate.grade == "C"
        assert "do(" not in edge.equation_formula.formula
        assert "Cox" not in edge.equation_formula_reported.model_type


def test_step4_reconstructs_mean_differences_and_drops_missing_theta(tmp_path: Path) -> None:
    edge1 = MinimalEdge(
        edge_id="EV-2020-Jaiswal#1",
        paper_title="Test Paper Title",
        paper_abstract="Test abstract.",
        equation_type="E1",
        equation_formula=EquationFormula(formula="E[Y|do(X)] = α + βX"),
        equation_formula_reported=EquationFormulaReported(
            equation="E[Y|X] = α + βX",
            source="reconstructed",
            model_type="linear",
            link_function="identity",
            effect_measure="MD",
            reported_effect_value=None,
            reported_ci=[None, None],
            reported_p=0.001,
            X="BMI >30 kg/m^2 vs BMI <=30 kg/m^2",
            Y="Mean sleep duration (hours)",
            Z=[],
        ),
        literature_estimate=LiteratureEstimate(
            theta_hat=None,
            ci=[None, None],
            ci_level=0.95,
            p_value=0.001,
            n=120522,
            design="cohort",
            grade="B",
            model="linear",
            adjustment_set=[],
            equation_type="E1",
            equation_formula="E[Y|do(X)] = α + βX",
        ),
    )
    edge2 = MinimalEdge.model_validate({
        **edge1.model_dump(mode="json"),
        "edge_id": "EV-2020-Jaiswal#2",
        "equation_formula_reported": {
            **edge1.equation_formula_reported.model_dump(mode="json"),
            "Y": "Sleep variability (SD of sleep duration, hours)",
        },
        "literature_estimate": {
            **edge1.literature_estimate.model_dump(mode="json"),
            "grade": "B",
        },
    })
    edge3 = MinimalEdge.model_validate({
        **edge1.model_dump(mode="json"),
        "edge_id": "EV-2020-Jaiswal#3",
        "equation_formula_reported": {
            **edge1.equation_formula_reported.model_dump(mode="json"),
            "effect_measure": "BETA",
            "reported_p": None,
            "X": "Body mass index (continuous)",
            "Y": "Mean sleep duration (hours)",
        },
        "literature_estimate": {
            **edge1.literature_estimate.model_dump(mode="json"),
            "p_value": None,
        },
    })
    edge4 = MinimalEdge.model_validate({
        **edge3.model_dump(mode="json"),
        "edge_id": "EV-2020-Jaiswal#4",
        "equation_formula_reported": {
            **edge3.equation_formula_reported.model_dump(mode="json"),
            "Y": "Sleep variability (SD of sleep duration, hours)",
        },
    })

    step1_edge1 = Step1Edge(
        edge_index=1,
        X="BMI >30 kg/m^2 vs BMI <=30 kg/m^2",
        C="BMI <=30 kg/m^2",
        Y="Mean sleep duration (hours)",
        subgroup="Overall population",
        outcome_type="continuous",
        effect_scale="MD",
        p_value=0.001,
        significant=True,
        source="Results section",
        has_numeric_estimate=True,
        statistical_method="t-test",
        notes="Participants with BMIs over the threshold had mean (SD) sleep duration 6.62 (0.85) vs 6.87 (0.76) hours; approximately 15 minutes less.",
    )
    step1_edge1.__dict__["edge_id"] = "EV-2020-Jaiswal#1"
    step1_edge2 = Step1Edge(
        edge_index=2,
        X="BMI >30 kg/m^2 vs BMI <=30 kg/m^2",
        C="BMI <=30 kg/m^2",
        Y="Sleep variability (SD of sleep duration, hours)",
        subgroup="Overall population",
        outcome_type="continuous",
        effect_scale="MD",
        p_value=0.001,
        significant=True,
        source="Results section",
        has_numeric_estimate=True,
        statistical_method="t-test",
        notes="Participants with BMIs over the threshold had more variable sleep: mean (SD) 1.46 (0.38) vs 1.38 (0.37) hours.",
    )
    step1_edge2.__dict__["edge_id"] = "EV-2020-Jaiswal#2"
    step1_edge3 = Step1Edge(
        edge_index=3,
        X="Body mass index (continuous)",
        Y="Mean sleep duration (hours)",
        subgroup="Overall population",
        outcome_type="continuous",
        effect_scale=None,
        p_value=None,
        significant=None,
        source="Figure 2A",
        has_numeric_estimate=False,
        statistical_method=None,
        notes="Figure caption states that mean sleep duration is associated with body mass index.",
    )
    step1_edge3.__dict__["edge_id"] = "EV-2020-Jaiswal#3"
    step1_edge4 = Step1Edge(
        edge_index=4,
        X="Body mass index (continuous)",
        Y="Sleep variability (SD of sleep duration, hours)",
        subgroup="Overall population",
        outcome_type="continuous",
        effect_scale=None,
        p_value=None,
        significant=None,
        source="Figure 2B",
        has_numeric_estimate=False,
        statistical_method=None,
        notes="Figure caption states that sleep variability is associated with body mass index.",
    )
    step1_edge4.__dict__["edge_id"] = "EV-2020-Jaiswal#4"

    records = [
        PrevalidationRecord(
            edge_index=1,
            equation_type="E1",
            model="linear",
            mu=MuCore(family="difference", type="MD", scale="identity"),
            formula_skeleton="E[Y|do(X)] = α + βX",
            id_strategy="observational",
            theta_hat=None,
            ci=[None, None],
            hard_check=HardCheckResult(edge_index=1, passed=True),
        ),
        PrevalidationRecord(
            edge_index=2,
            equation_type="E1",
            model="linear",
            mu=MuCore(family="difference", type="MD", scale="identity"),
            formula_skeleton="E[Y|do(X)] = α + βX",
            id_strategy="observational",
            theta_hat=None,
            ci=[None, None],
            hard_check=HardCheckResult(edge_index=2, passed=True),
        ),
        PrevalidationRecord(
            edge_index=3,
            equation_type="E1",
            model="linear",
            mu=MuCore(family="difference", type="BETA", scale="identity"),
            formula_skeleton="E[Y|do(X)] = α + βX",
            id_strategy="observational",
            theta_hat=None,
            ci=[None, None],
            hard_check=HardCheckResult(edge_index=3, passed=True),
        ),
        PrevalidationRecord(
            edge_index=4,
            equation_type="E1",
            model="linear",
            mu=MuCore(family="difference", type="BETA", scale="identity"),
            formula_skeleton="E[Y|do(X)] = α + βX",
            id_strategy="observational",
            theta_hat=None,
            ci=[None, None],
            hard_check=HardCheckResult(edge_index=4, passed=True),
        ),
    ]

    step1_output, step1_5_output = _make_step1_context(
        edges=[step1_edge1, step1_edge2, step1_edge3, step1_edge4],
        records=records,
    )

    kept, report = run_step4(
        edges=[edge1, edge2, edge3, edge4],
        step1_output=step1_output,
        step1_5_output=step1_5_output,
        ocr_text=(
            "Using a BMI threshold of 30, we found that participants with BMIs over the "
            "threshold had slightly shorter mean (SD) sleep durations (6.62 [0.85] vs 6.87 [0.76] hours; "
            "P < .001; approximately 15 minutes less) and more variable sleep "
            "(1.46 [0.38] vs 1.38 [0.37] hours; P < .001). "
            "A, Mean sleep duration is associated with body mass index (BMI). "
            "B, Sleep variability is associated with BMI."
        ),
        doc_dir=tmp_path,
    )

    assert [edge.edge_id for edge in kept] == [
        "EV-2020-Jaiswal#1",
        "EV-2020-Jaiswal#2",
    ]
    assert kept[0].equation_formula_reported.reported_effect_value == -0.25
    assert kept[0].literature_estimate.theta_hat == -0.25
    assert kept[0].literature_estimate.grade == "C"
    assert kept[1].equation_formula_reported.reported_effect_value == 0.08
    assert kept[1].literature_estimate.theta_hat == 0.08
    assert kept[1].literature_estimate.grade == "C"
    assert report["dropped_edge_ids"] == ["EV-2020-Jaiswal#3", "EV-2020-Jaiswal#4"]
