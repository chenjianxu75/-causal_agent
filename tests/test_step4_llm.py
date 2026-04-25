"""Tests for Step 4B (LLM-suggested reconstruction).

Covers four areas per the implementation spec:

* ``should_attempt_llm_reconstruction``  – trigger heuristic
* ``validate_llm_reconstruction``        – rule arbitration of LLM proposals
* ``apply_llm_reconstruction``           – fill-only, never overwrite
* Step 4 main-flow gating                – LLM enabled/disabled and accept/reject
                                            paths produce the expected
                                            edge_decisions / kept-edge state
"""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

from src.executors.codex_runner import CodexConfig
from src.pipeline import step4_audit
from src.pipeline.quant_reconstruct import (
    apply_llm_reconstruction,
    validate_llm_reconstruction,
)
from src.pipeline.step4_audit import run_step4
from src.pipeline.step4_llm_reconstruct import should_attempt_llm_reconstruction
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
    Step4ReconstructionOutput,
)


# ---------------------------------------------------------------------------
# Builders — keep tests readable
# ---------------------------------------------------------------------------

def _make_edge(
    *,
    edge_id: str = "EV-2024-Foo#1",
    equation_type: str = "E1",
    theta_hat: float | None = None,
    ci: list[float | None] | None = None,
    reported_effect_value: float | None = None,
    reported_ci: list[float | None] | None = None,
    reported_p: float | None = None,
    effect_measure: str = "MD",
    model_type: str = "linear",
    model: str = "linear",
    p_value: float | None = None,
) -> MinimalEdge:
    return MinimalEdge(
        edge_id=edge_id,
        paper_title="Test paper",
        paper_abstract="Test abstract.",
        equation_type=equation_type,
        equation_formula=EquationFormula(formula="E[Y] = α + β·X"),
        equation_formula_reported=EquationFormulaReported(
            equation="E[Y] = α + β·X",
            source="extracted",
            model_type=model_type,
            link_function="identity",
            effect_measure=effect_measure,
            reported_effect_value=reported_effect_value,
            reported_ci=list(reported_ci) if reported_ci else [None, None],
            reported_p=reported_p,
            X="X",
            Y="Y",
            Z=[],
        ),
        literature_estimate=LiteratureEstimate(
            theta_hat=theta_hat,
            ci=list(ci) if ci else [None, None],
            ci_level=0.95,
            p_value=p_value,
            n=None,
            design="cohort",
            grade="B",
            model=model,
            adjustment_set=[],
            equation_type=equation_type,
            equation_formula="E[Y] = α + β·X",
        ),
    )


def _make_step1_edge(
    *,
    edge_index: int = 1,
    X: str = "exposure",
    Y: str = "outcome",
    C: str = "control",
    has_numeric_estimate: bool | None = True,
    p_value: float | str | None = 0.001,
    effect_scale: str | None = "MD",
    notes: str | None = None,
    estimate: float | None = None,
    ci: list[float | None] | None = None,
    statistical_method: str | None = "linear",
    edge_id: str = "EV-2024-Foo#1",
) -> Step1Edge:
    s1 = Step1Edge(
        edge_index=edge_index,
        X=X,
        Y=Y,
        C=C,
        outcome_type="continuous",
        effect_scale=effect_scale,
        estimate=estimate,
        ci=list(ci) if ci else None,
        p_value=p_value,
        significant=True,
        source="Table 2",
        has_numeric_estimate=has_numeric_estimate,
        statistical_method=statistical_method,
        adjustment_variables=[],
        priority="primary",
        notes=notes,
    )
    s1.__dict__["edge_id"] = edge_id
    return s1


def _make_preval(
    *,
    edge_index: int = 1,
    equation_type: str = "E1",
    model: str = "linear",
    family: str = "difference",
    mu_type: str = "MD",
    scale: str = "identity",
) -> PrevalidationRecord:
    return PrevalidationRecord(
        edge_index=edge_index,
        equation_type=equation_type,
        model=model,
        mu=MuCore(family=family, type=mu_type, scale=scale),
        formula_skeleton="E[Y] = α + β·X",
        id_strategy="observational",
        theta_hat=None,
        ci=[None, None],
        reported_value=None,
        reported_ci=None,
        hard_check=HardCheckResult(
            edge_index=edge_index, checks=[], passed=True, missing_values=[],
        ),
        soft_issues=[],
        reasoning_chain=[],
        adjustment_variables=[],
    )


def _build_step4_inputs(
    *,
    step1_edges: list[Step1Edge],
    prevals: list[PrevalidationRecord],
) -> tuple[Step1Output, Step1_5Output]:
    paper_info = PaperInfo(
        first_author="Foo",
        year=2024,
        doi=None,
        short_title=None,
        paper_title="Test paper",
        paper_abstract="Test abstract.",
    )
    step1 = Step1Output(paper_info=paper_info, edges=step1_edges)
    step1_5 = Step1_5Output(
        total_edges=len(prevals),
        hard_check_passed=len(prevals),
        hard_check_failed=0,
        equation_type_distribution={"E1": len(prevals)},
        records=prevals,
    )
    return step1, step1_5


# ---------------------------------------------------------------------------
# 1. should_attempt_llm_reconstruction
# ---------------------------------------------------------------------------

class TestShouldAttempt:
    def test_skip_when_theta_present(self):
        edge = _make_edge(theta_hat=0.5)
        s1 = _make_step1_edge()
        attempt, reason = should_attempt_llm_reconstruction(edge, s1)
        assert attempt is False
        assert reason == "theta_already_present"

    def test_attempt_when_has_numeric_estimate(self):
        edge = _make_edge(theta_hat=None)
        s1 = _make_step1_edge(
            has_numeric_estimate=True,
            p_value=None,
            effect_scale=None,
            notes=None,
        )
        attempt, reason = should_attempt_llm_reconstruction(edge, s1)
        assert attempt is True
        assert reason is None

    def test_attempt_when_p_value_present(self):
        edge = _make_edge(theta_hat=None)
        s1 = _make_step1_edge(
            has_numeric_estimate=False,
            p_value=0.001,
            effect_scale=None,
            notes=None,
        )
        attempt, _ = should_attempt_llm_reconstruction(edge, s1)
        assert attempt is True

    def test_attempt_when_effect_scale_in_trigger_set(self):
        edge = _make_edge(theta_hat=None)
        s1 = _make_step1_edge(
            has_numeric_estimate=False,
            p_value=None,
            effect_scale="HR",
            notes=None,
        )
        attempt, _ = should_attempt_llm_reconstruction(edge, s1)
        assert attempt is True

    def test_attempt_when_notes_have_two_or_more_digits(self):
        edge = _make_edge(theta_hat=None)
        s1 = _make_step1_edge(
            has_numeric_estimate=False,
            p_value=None,
            effect_scale=None,
            notes="Group A 6.62 vs Group B 6.87 hours",
        )
        attempt, _ = should_attempt_llm_reconstruction(edge, s1)
        assert attempt is True

    def test_skip_when_purely_qualitative(self):
        edge = _make_edge(theta_hat=None)
        s1 = _make_step1_edge(
            has_numeric_estimate=False,
            p_value=None,
            effect_scale=None,
            notes="associated with increased risk in adults",
        )
        attempt, reason = should_attempt_llm_reconstruction(edge, s1)
        assert attempt is False
        assert reason == "trigger_not_met"


# ---------------------------------------------------------------------------
# 2. validate_llm_reconstruction
# ---------------------------------------------------------------------------

class TestValidate:
    def test_accept_difference_with_calculation(self):
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            reported_ci=[None, None],
            reported_p=0.001,
            theta_hat=-0.25,
            ci=[None, None],
            p_value=0.001,
            method="mean_difference",
            evidence_text="6.62 vs 6.87 hours; P < 0.001",
            calculation="6.62 - 6.87 = -0.25",
            confidence="high",
        )
        ocr = (
            "Sleep duration was 6.62 hours in cases vs 6.87 hours in "
            "controls (P < 0.001)."
        )
        accepted, reasons = validate_llm_reconstruction(edge, proposal, ocr)
        assert accepted, reasons

    def test_accept_directly_reported_ratio(self):
        edge = _make_edge(theta_hat=None, effect_measure="HR", equation_type="E2")
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=0.84,
            reported_ci=[0.72, 0.95],
            reported_p=0.01,
            theta_hat=round(math.log(0.84), 4),
            ci=[round(math.log(0.72), 4), round(math.log(0.95), 4)],
            p_value=0.01,
            method="directly_reported",
            evidence_text="HR=0.84 (95% CI 0.72-0.95)",
            calculation="directly reported",
            confidence="high",
        )
        ocr = "Cox model HR=0.84 (95% CI 0.72-0.95), P=0.01"
        accepted, reasons = validate_llm_reconstruction(edge, proposal, ocr)
        assert accepted, reasons

    def test_accept_significance_only_p_policy(self):
        edge = _make_edge(theta_hat=None, effect_measure="HR", equation_type="E2")
        theta = round(math.log(0.84), 4)
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=0.84,
            reported_ci=[None, None],
            reported_p=0.001,
            theta_hat=theta,
            ci=[None, None],
            p_value=0.001,
            method="directly_reported_with_significance_only_p",
            evidence_text=(
                "HR=0.84 with significant P values after Bonferroni correction"
            ),
            calculation="",
            confidence="high",
        )
        ocr = "HR=0.84 with significant P values after Bonferroni correction"
        accepted, reasons = validate_llm_reconstruction(edge, proposal, ocr)
        assert accepted, reasons

    def test_reject_can_reconstruct_false(self):
        edge = _make_edge(theta_hat=None)
        proposal = Step4ReconstructionOutput(
            can_reconstruct=False, confidence="low",
        )
        accepted, reasons = validate_llm_reconstruction(edge, proposal, "anything")
        assert not accepted
        assert "llm_declined_can_reconstruct_false" in reasons

    def test_reject_low_confidence(self):
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            theta_hat=-0.25,
            evidence_text="6.62 vs 6.87",
            calculation="6.62 - 6.87 = -0.25",
            confidence="low",
        )
        accepted, reasons = validate_llm_reconstruction(
            edge, proposal, "6.62 vs 6.87"
        )
        assert not accepted
        assert "low_confidence" in reasons

    def test_reject_missing_evidence_text(self):
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            theta_hat=-0.25,
            evidence_text="",
            calculation="some calc",
            confidence="high",
        )
        accepted, reasons = validate_llm_reconstruction(edge, proposal, "any text")
        assert not accepted
        assert "missing_evidence_text" in reasons

    def test_reject_evidence_number_not_in_ocr(self):
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            theta_hat=-0.25,
            evidence_text="9.99 vs 8.88",
            calculation="9.99 - 8.88 = 1.11",
            confidence="high",
        )
        accepted, reasons = validate_llm_reconstruction(
            edge, proposal, "no useful numbers here"
        )
        assert not accepted
        assert any("evidence_number_not_in_ocr" in r for r in reasons)

    def test_reject_difference_theta_mismatch(self):
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            theta_hat=0.5,  # WRONG: difference scale should equal rev
            evidence_text="6.62 vs 6.87",
            calculation="6.62 - 6.87 = -0.25",
            confidence="high",
        )
        accepted, reasons = validate_llm_reconstruction(
            edge, proposal, "6.62 vs 6.87 numbers"
        )
        assert not accepted
        assert any("scale_mismatch_difference" in r for r in reasons)

    def test_reject_ratio_theta_mismatch(self):
        edge = _make_edge(theta_hat=None, effect_measure="HR", equation_type="E2")
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=0.84,
            theta_hat=0.84,  # WRONG: should be log(0.84) = -0.174
            evidence_text="HR=0.84",
            calculation="directly reported",
            confidence="high",
        )
        accepted, reasons = validate_llm_reconstruction(
            edge, proposal, "Cox model HR=0.84"
        )
        assert not accepted
        assert any("scale_mismatch_ratio" in r for r in reasons)

    def test_reject_reported_ci_does_not_bracket(self):
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            reported_ci=[1.0, 2.0],  # WRONG: doesn't bracket -0.25
            theta_hat=-0.25,
            ci=[1.0, 2.0],
            evidence_text="6.62 vs 6.87, CI 1.0 to 2.0",
            calculation="6.62 - 6.87 = -0.25",
            confidence="high",
        )
        accepted, reasons = validate_llm_reconstruction(
            edge, proposal, "6.62 vs 6.87, CI 1.0 to 2.0"
        )
        assert not accepted
        assert any("reported_ci_does_not_bracket" in r for r in reasons)

    def test_reject_contradicts_existing_reported_value(self):
        edge = _make_edge(
            theta_hat=None,
            reported_effect_value=0.84,  # already on the edge
            effect_measure="HR",
            equation_type="E2",
        )
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=0.85,  # disagrees with existing 0.84
            theta_hat=round(math.log(0.85), 4),
            evidence_text="HR=0.85",
            calculation="directly reported",
            confidence="high",
        )
        accepted, reasons = validate_llm_reconstruction(
            edge, proposal, "HR=0.85 in our analysis"
        )
        assert not accepted
        assert any(
            "contradicts_existing_reported_effect_value" in r for r in reasons
        )


# ---------------------------------------------------------------------------
# 3. apply_llm_reconstruction
# ---------------------------------------------------------------------------

class TestApply:
    def test_fill_empty_fields(self):
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            reported_p=0.001,
            theta_hat=-0.25,
            p_value=0.001,
            method="mean_difference",
            evidence_text="6.62 vs 6.87",
            calculation="6.62 - 6.87 = -0.25",
            confidence="high",
        )
        updated = apply_llm_reconstruction(edge, proposal)
        assert "literature_estimate.theta_hat" in updated
        assert "equation_formula_reported.reported_effect_value" in updated
        assert edge.literature_estimate.theta_hat == -0.25
        assert edge.equation_formula_reported.reported_effect_value == -0.25
        assert edge.literature_estimate.p_value == 0.001

    def test_does_not_overwrite_existing(self):
        edge = _make_edge(
            theta_hat=None,
            reported_effect_value=0.84,
            reported_p=0.05,
        )
        proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=0.85,
            reported_p=0.001,
            theta_hat=-0.1625,
            confidence="high",
        )
        apply_llm_reconstruction(edge, proposal)
        # existing values preserved
        assert edge.equation_formula_reported.reported_effect_value == 0.84
        assert edge.equation_formula_reported.reported_p == 0.05
        # previously-empty theta_hat filled
        assert edge.literature_estimate.theta_hat == -0.1625


# ---------------------------------------------------------------------------
# 4. Step 4 main-flow gating
# ---------------------------------------------------------------------------

class TestStep4MainFlow:
    def test_rule_reconstruction_succeeds_no_llm_call(self, tmp_path: Path):
        # Step 1 notes contain an explicit "a vs b" pattern so 4A's rule
        # reconstruction fills theta_hat. LLM block must not be invoked
        # even with enable_step4_llm=True.
        # Pattern must satisfy _TWO_GROUP_MEANS_RE: number, optional
        # [..]/(..), "vs", number — no extra text between "vs" and the
        # second number.
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        s1 = _make_step1_edge(
            notes="6.62 [0.85] vs 6.87 [0.76] hours",
        )
        preval = _make_preval(
            family="difference", mu_type="MD", scale="identity",
        )
        step1, step1_5 = _build_step4_inputs(
            step1_edges=[s1], prevals=[preval],
        )
        ocr = "Group A: 6.62 [0.85] vs Group B: 6.87 [0.76] hours; n=100"

        with patch.object(
            step4_audit, "run_step4_llm_reconstruction"
        ) as mock_llm:
            kept, _ = run_step4(
                edges=[edge],
                step1_output=step1,
                step1_5_output=step1_5,
                ocr_text=ocr,
                doc_dir=tmp_path,
                enable_llm_audit=True,
                config=CodexConfig(),
            )

        mock_llm.assert_not_called()
        assert len(kept) == 1
        assert kept[0].literature_estimate.theta_hat is not None

    def test_missing_theta_llm_disabled_dropped(self, tmp_path: Path):
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        s1 = _make_step1_edge(has_numeric_estimate=True, notes=None)
        preval = _make_preval(
            family="difference", mu_type="MD", scale="identity",
        )
        step1, step1_5 = _build_step4_inputs(
            step1_edges=[s1], prevals=[preval],
        )

        kept, report = run_step4(
            edges=[edge],
            step1_output=step1,
            step1_5_output=step1_5,
            ocr_text="no useful numbers here",
            doc_dir=tmp_path,
            enable_llm_audit=False,
            config=None,
        )
        assert len(kept) == 0
        decisions = report["edge_decisions"]
        assert decisions[0]["llm_reconstruction_attempted"] is False
        assert "step4_llm_disabled" in decisions[0][
            "llm_reconstruction_rejected_reasons"
        ]

    def test_missing_theta_llm_enabled_proposal_accepted_kept(
        self, tmp_path: Path
    ):
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        s1 = _make_step1_edge(has_numeric_estimate=True, notes=None)
        preval = _make_preval(
            family="difference", mu_type="MD", scale="identity",
        )
        step1, step1_5 = _build_step4_inputs(
            step1_edges=[s1], prevals=[preval],
        )
        ocr = "Group means: 6.62 vs 6.87 hours per night, P < 0.001"

        good_proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            theta_hat=-0.25,
            reported_p=0.001,
            p_value=0.001,
            method="mean_difference",
            evidence_text="6.62 vs 6.87",
            calculation="6.62 - 6.87 = -0.25",
            confidence="high",
        )

        with patch.object(
            step4_audit,
            "run_step4_llm_reconstruction",
            return_value=(good_proposal, None),
        ) as mock_llm:
            kept, report = run_step4(
                edges=[edge],
                step1_output=step1,
                step1_5_output=step1_5,
                ocr_text=ocr,
                doc_dir=tmp_path,
                enable_llm_audit=True,
                config=CodexConfig(),
            )

        mock_llm.assert_called_once()
        assert len(kept) == 1
        decisions = report["edge_decisions"]
        assert decisions[0]["llm_reconstruction_attempted"] is True
        assert decisions[0]["llm_reconstruction_accepted"] is True
        assert kept[0].literature_estimate.theta_hat == -0.25

    def test_missing_theta_llm_enabled_proposal_rejected_dropped(
        self, tmp_path: Path
    ):
        edge = _make_edge(theta_hat=None, effect_measure="MD")
        s1 = _make_step1_edge(has_numeric_estimate=True, notes=None)
        preval = _make_preval(
            family="difference", mu_type="MD", scale="identity",
        )
        step1, step1_5 = _build_step4_inputs(
            step1_edges=[s1], prevals=[preval],
        )

        bad_proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            theta_hat=-0.25,
            evidence_text="9.99 vs 8.88",  # not in OCR
            calculation="9.99 - 8.88 = 1.11",
            confidence="high",
        )
        with patch.object(
            step4_audit,
            "run_step4_llm_reconstruction",
            return_value=(bad_proposal, None),
        ) as mock_llm:
            kept, report = run_step4(
                edges=[edge],
                step1_output=step1,
                step1_5_output=step1_5,
                ocr_text="no real evidence here",
                doc_dir=tmp_path,
                enable_llm_audit=True,
                config=CodexConfig(),
            )

        mock_llm.assert_called_once()
        assert len(kept) == 0
        decisions = report["edge_decisions"]
        assert decisions[0]["llm_reconstruction_attempted"] is True
        assert decisions[0]["llm_reconstruction_accepted"] is False
        reasons = decisions[0]["llm_reconstruction_rejected_reasons"]
        assert any("evidence_number_not_in_ocr" in r for r in reasons)

    def test_missing_theta_llm_enabled_trigger_not_met(self, tmp_path: Path):
        # Trigger is gated on Step 1 fields; the edge's effect_measure
        # is irrelevant here — leave the helper default in place.
        edge = _make_edge(theta_hat=None)
        s1 = _make_step1_edge(
            has_numeric_estimate=False,
            p_value=None,
            effect_scale=None,
            notes="qualitative description only",
        )
        preval = _make_preval(
            family="difference", mu_type="MD", scale="identity",
        )
        step1, step1_5 = _build_step4_inputs(
            step1_edges=[s1], prevals=[preval],
        )

        with patch.object(
            step4_audit, "run_step4_llm_reconstruction"
        ) as mock_llm:
            kept, report = run_step4(
                edges=[edge],
                step1_output=step1,
                step1_5_output=step1_5,
                ocr_text="any text",
                doc_dir=tmp_path,
                enable_llm_audit=True,
                config=CodexConfig(),
            )

        mock_llm.assert_not_called()
        decisions = report["edge_decisions"]
        assert decisions[0]["llm_reconstruction_attempted"] is False
        assert "trigger_not_met" in decisions[0][
            "llm_reconstruction_rejected_reasons"
        ]

    def test_llm_fields_always_present_when_theta_already_filled(
        self, tmp_path: Path
    ):
        # Edge already has theta_hat → 4B logic doesn't run, but the
        # four llm_* fields must still appear in edge_decisions with
        # stable defaults so downstream consumers can rely on shape.
        edge = _make_edge(theta_hat=0.5, effect_measure="MD")
        s1 = _make_step1_edge()
        preval = _make_preval(
            family="difference", mu_type="MD", scale="identity",
        )
        step1, step1_5 = _build_step4_inputs(
            step1_edges=[s1], prevals=[preval],
        )

        kept, report = run_step4(
            edges=[edge],
            step1_output=step1,
            step1_5_output=step1_5,
            ocr_text="anything",
            doc_dir=tmp_path,
            enable_llm_audit=False,
            config=None,
        )
        d = report["edge_decisions"][0]
        assert d["llm_reconstruction_attempted"] is False
        assert d["llm_reconstruction_result"] is None
        assert d["llm_reconstruction_accepted"] is False
        assert d["llm_reconstruction_rejected_reasons"] == []

    def test_llm_summary_in_report(self, tmp_path: Path):
        # Two edges: one accepted by LLM, one rejected. Top-level
        # llm_audit summary should reflect counts.
        edge_a = _make_edge(edge_id="EV-2024-Foo#1", effect_measure="MD")
        edge_b = _make_edge(edge_id="EV-2024-Foo#2", effect_measure="MD")
        s1_a = _make_step1_edge(edge_id="EV-2024-Foo#1", edge_index=1)
        s1_b = _make_step1_edge(edge_id="EV-2024-Foo#2", edge_index=2)
        preval_a = _make_preval(edge_index=1)
        preval_b = _make_preval(edge_index=2)
        step1, step1_5 = _build_step4_inputs(
            step1_edges=[s1_a, s1_b], prevals=[preval_a, preval_b],
        )

        good = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            theta_hat=-0.25,
            evidence_text="6.62 vs 6.87",
            calculation="6.62 - 6.87 = -0.25",
            confidence="high",
        )
        bad = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            theta_hat=-0.25,
            evidence_text="9.99 vs 8.88",  # not in OCR
            calculation="9.99 - 8.88 = 1.11",
            confidence="high",
        )

        responses = iter([(good, None), (bad, None)])

        def fake_llm(**_kwargs):
            return next(responses)

        with patch.object(
            step4_audit, "run_step4_llm_reconstruction", side_effect=fake_llm,
        ):
            kept, report = run_step4(
                edges=[edge_a, edge_b],
                step1_output=step1,
                step1_5_output=step1_5,
                ocr_text="6.62 vs 6.87 hours per night",
                doc_dir=tmp_path,
                enable_llm_audit=True,
                config=CodexConfig(),
            )

        assert report["llm_audit"]["enabled"] is True
        assert report["llm_audit"]["attempted"] == 2
        assert report["llm_audit"]["accepted"] == 1
        assert report["llm_audit"]["rejected"] == 1
        assert len(kept) == 1
        assert kept[0].edge_id == "EV-2024-Foo#1"

    def test_step4_audit_json_persists_llm_fields(self, tmp_path: Path):
        # End-to-end smoke: step4_audit.json on disk must contain the
        # 4 llm_* fields per edge plus the top-level llm_audit summary.
        import json as _json

        edge = _make_edge(theta_hat=None, effect_measure="MD")
        s1 = _make_step1_edge(has_numeric_estimate=True, notes=None)
        preval = _make_preval(
            family="difference", mu_type="MD", scale="identity",
        )
        step1, step1_5 = _build_step4_inputs(
            step1_edges=[s1], prevals=[preval],
        )

        good_proposal = Step4ReconstructionOutput(
            can_reconstruct=True,
            reported_effect_value=-0.25,
            theta_hat=-0.25,
            evidence_text="6.62 vs 6.87",
            calculation="6.62 - 6.87 = -0.25",
            confidence="high",
        )
        with patch.object(
            step4_audit,
            "run_step4_llm_reconstruction",
            return_value=(good_proposal, None),
        ):
            run_step4(
                edges=[edge],
                step1_output=step1,
                step1_5_output=step1_5,
                ocr_text="6.62 vs 6.87 hours per night",
                doc_dir=tmp_path,
                enable_llm_audit=True,
                config=CodexConfig(),
            )

        audit_path = tmp_path / "step4_audit.json"
        assert audit_path.exists()
        report = _json.loads(audit_path.read_text(encoding="utf-8"))
        assert report["llm_audit"] == {
            "enabled": True,
            "attempted": 1,
            "accepted": 1,
            "rejected": 0,
        }
        decision = report["edge_decisions"][0]
        for key in (
            "llm_reconstruction_attempted",
            "llm_reconstruction_result",
            "llm_reconstruction_accepted",
            "llm_reconstruction_rejected_reasons",
        ):
            assert key in decision
        assert decision["llm_reconstruction_accepted"] is True
        assert decision["llm_reconstruction_result"]["confidence"] == "high"
