from __future__ import annotations

from pathlib import Path

from src.pipeline.step1_6_select import run_step1_6
from src.validation.models import (
    HardCheckResult,
    MuCore,
    PaperInfo,
    PrevalidationRecord,
    Step1Edge,
    Step1Output,
    Step1_5Output,
)


def _edge(
    edge_index: int,
    *,
    x: str,
    c: str | None = None,
    y: str,
    source: str,
    priority: str = "secondary",
    p_value: float | None = None,
    estimate: float | None = None,
    notes: str = "",
    method: str = "ANCOVA",
    has_numeric: bool = True,
    significant: bool | None = None,
) -> Step1Edge:
    edge = Step1Edge(
        edge_index=edge_index,
        X=x,
        C=c,
        Y=y,
        outcome_type="continuous",
        effect_scale=None,
        estimate=estimate,
        ci=None,
        p_value=p_value,
        significant=significant,
        source=source,
        has_numeric_estimate=has_numeric,
        statistical_method=method,
        priority=priority,  # type: ignore[arg-type]
        notes=notes,
    )
    edge.__dict__["edge_id"] = f"EV-2020-Cienfuegos#{edge_index}"
    return edge


def _record(edge: Step1Edge, *, hard_passed: bool = True) -> PrevalidationRecord:
    return PrevalidationRecord(
        edge_index=edge.edge_index,
        equation_type="E1",
        model="linear",
        mu=MuCore(family="difference", type="BETA", scale="identity"),
        formula_skeleton="E[Y] = alpha + beta*X",
        id_strategy="rct",
        theta_hat=edge.estimate,
        ci=[None, None],
        hard_check=HardCheckResult(
            edge_index=edge.edge_index,
            passed=hard_passed,
            checks=[],
            missing_values=[] if hard_passed else ["estimate=-0.06"],
        ),
    )


def _inputs(edges: list[Step1Edge], *, failed_indices: set[int] | None = None) -> tuple[Step1Output, Step1_5Output]:
    failed_indices = failed_indices or set()
    records = [
        _record(edge, hard_passed=edge.edge_index not in failed_indices)
        for edge in edges
    ]
    return (
        Step1Output(
            paper_info=PaperInfo(
                first_author="Cienfuegos",
                year=2020,
                paper_title="Effects of 4- and 6-h Time-Restricted Feeding",
                paper_abstract="Randomized trial of 4-h and 6-h TRF versus control.",
            ),
            edges=edges,
        ),
        Step1_5Output(
            total_edges=len(records),
            hard_check_passed=len(records) - len(failed_indices),
            hard_check_failed=len(failed_indices),
            equation_type_distribution={"E1": len(records)},
            records=records,
        ),
    )


def test_step1_6_selects_research_value_edges_and_drops_overlap(tmp_path: Path) -> None:
    edges = [
        _edge(
            1,
            x="Randomized group (4-h TRF, 6-h TRF, control)",
            y="Change in body weight (%) by week 8",
            source="Figure 3A",
            priority="primary",
            p_value=0.001,
            notes="Overall difference across three groups.",
        ),
        _edge(
            2,
            x="4-h TRF vs Control",
            y="Change in body weight (%) by week 8",
            source="Figure 3A",
            priority="primary",
            p_value=0.001,
            notes="4-h TRF change -3.2% versus control 0.1%.",
        ),
        _edge(
            3,
            x="6-h TRF vs Control",
            y="Change in body weight (%) by week 8",
            source="Figure 3A",
            priority="primary",
            p_value=0.001,
            notes="6-h TRF change -3.2% versus control 0.1%.",
        ),
        _edge(
            4,
            x="4-h TRF vs 6-h TRF",
            y="Change in body weight (%) by week 8",
            source="Figure 3A",
            priority="primary",
            has_numeric=False,
            significant=False,
            notes="No significant difference between intervention groups.",
        ),
        _edge(
            5,
            x="4-h TRF vs Control",
            y="Change in body weight (%) by week 8",
            source="Results section (completers analysis)",
            priority="exploratory",
            p_value=0.001,
            notes="Completers analysis.",
        ),
        _edge(
            6,
            x="4-h TRF vs Control",
            y="Change in fat mass (kg) by week 8",
            source="Figure 4A",
            priority="secondary",
            p_value=0.001,
            notes="4-h TRF fat mass reduction versus control.",
        ),
        _edge(
            16,
            x="6-h TRF vs 4-h TRF",
            y="Change in lean mass (kg) by week 8",
            source="Figure 4B",
            priority="secondary",
            p_value=0.04,
            notes="6-h TRF lost significantly more lean mass than 4-h TRF.",
        ),
        _edge(
            7,
            x="Randomized group (4-h TRF, 6-h TRF, control)",
            y="Change in fasting glucose (mg/dL) by week 8",
            source="Figure 4D",
            priority="secondary",
            p_value=0.15,
            notes="No meaningful difference in fasting glucose.",
        ),
        _edge(
            8,
            x="4-h TRF vs Control",
            y="Change in energy intake (kcal/day) by week 8",
            source="Table S1",
            priority="secondary",
            p_value=0.02,
            notes="Energy intake reduction may explain weight loss.",
        ),
        _edge(
            9,
            x="Study week during intervention",
            y="Adherent days per week to prescribed feeding window",
            source="Figure 3B",
            priority="secondary",
            p_value=0.76,
            method="other",
            notes="Adherence did not change over the trial.",
        ),
        _edge(
            10,
            x="Increase in fasting window from baseline (hours)",
            y="Percentage weight loss by week 8",
            source="Figure 3C",
            priority="exploratory",
            p_value=0.86,
            estimate=-0.06,
            method="other",
            notes="Pearson correlation between fasting window and weight loss.",
        ),
    ]
    step1, step1_5 = _inputs(edges, failed_indices={10})

    result = run_step1_6(
        step1_output=step1,
        step1_5_output=step1_5,
        doc_dir=tmp_path,
    )

    kept_ids = [edge.__dict__["edge_id"] for edge in result.step1_output.edges]
    assert kept_ids == [
        "EV-2020-Cienfuegos#2",
        "EV-2020-Cienfuegos#3",
        "EV-2020-Cienfuegos#4",
        "EV-2020-Cienfuegos#6",
        "EV-2020-Cienfuegos#16",
        "EV-2020-Cienfuegos#7",
        "EV-2020-Cienfuegos#8",
    ]

    report = result.report
    assert report["total_candidates"] == 11
    assert report["kept_edges"] == 7
    assert report["dropped_edges"] == 4
    assert (tmp_path / "step1_6_selection.json").exists()

    by_id = {d["edge_id"]: d for d in report["decisions"]}
    assert by_id["EV-2020-Cienfuegos#1"]["drop_reason"] == "omnibus_duplicate_of_pairwise_control"
    assert by_id["EV-2020-Cienfuegos#4"]["kept"] is True
    assert by_id["EV-2020-Cienfuegos#4"]["research_value_tier"] == "core"
    assert by_id["EV-2020-Cienfuegos#5"]["drop_reason"] == "sensitivity_duplicate_of_main_analysis"
    assert by_id["EV-2020-Cienfuegos#9"]["drop_reason"] == "low_research_value"
    assert by_id["EV-2020-Cienfuegos#10"]["drop_reason"] == "correlation_without_verified_effect"
    assert by_id["EV-2020-Cienfuegos#16"]["kept"] is True
    assert by_id["EV-2020-Cienfuegos#16"]["research_value_tier"] == "important_secondary"
    assert by_id["EV-2020-Cienfuegos#7"]["research_value_tier"] == "negative_key_result"
    assert by_id["EV-2020-Cienfuegos#8"]["research_value_tier"] == "mechanistic"


def test_step1_6_can_exclude_mechanistic_and_negative_key_results(tmp_path: Path) -> None:
    edges = [
        _edge(
            1,
            x="4-h TRF vs Control",
            y="Change in energy intake (kcal/day) by week 8",
            source="Table S1",
            p_value=0.02,
            notes="Energy intake reduction may explain weight loss.",
        ),
        _edge(
            2,
            x="Randomized group (4-h TRF, 6-h TRF, control)",
            y="Change in fasting glucose (mg/dL) by week 8",
            source="Figure 4D",
            p_value=0.15,
            notes="No meaningful difference in fasting glucose.",
        ),
    ]
    step1, step1_5 = _inputs(edges)

    result = run_step1_6(
        step1_output=step1,
        step1_5_output=step1_5,
        doc_dir=tmp_path,
        include_mechanistic=False,
        include_negative_key_results=False,
    )

    assert result.step1_output.edges == []
    reasons = {d["edge_id"]: d["drop_reason"] for d in result.report["decisions"]}
    assert reasons["EV-2020-Cienfuegos#1"] == "mechanistic_disabled"
    assert reasons["EV-2020-Cienfuegos#2"] == "negative_key_results_disabled"


def test_step1_6_skips_review_articles(tmp_path: Path) -> None:
    edges = [
        _edge(
            1,
            x="Circadian disruption exposure",
            y="Glucose metabolism",
            source="Review section",
            priority="primary",
            estimate=1.2,
            notes="Narrative review summarizes prior evidence.",
        )
    ]
    step1, step1_5 = _inputs(edges)
    step1 = step1.model_copy(
        update={
            "paper_info": step1.paper_info.model_copy(
                update={
                    "paper_title": "Impact of circadian disruption on glucose metabolism: a review",
                    "paper_abstract": "This review summarizes evidence from multiple prior studies.",
                }
            )
        }
    )

    result = run_step1_6(
        step1_output=step1,
        step1_5_output=step1_5,
        doc_dir=tmp_path,
    )

    assert result.step1_output.edges == []
    decision = result.report["decisions"][0]
    assert decision["drop_reason"] == "review_article_skipped"
    assert result.report["config"]["review_article_detected"] is True


def test_step1_6_prefers_between_group_rct_effects_over_within_group_changes(tmp_path: Path) -> None:
    edges = [
        _edge(
            1,
            x="SOC at 12 weeks vs baseline",
            c="baseline",
            y="Fasting glucose (mg/dL)",
            source="Table 2",
            priority="primary",
            estimate=0.14,
            p_value=0.873,
            significant=False,
        ),
        _edge(
            2,
            x="TRE at 12 weeks vs baseline",
            c="baseline",
            y="Fasting glucose (mg/dL)",
            source="Table 2",
            priority="primary",
            estimate=0.19,
            p_value=0.824,
            significant=False,
        ),
        _edge(
            3,
            x="TRE vs SOC over 12 weeks",
            c="SOC",
            y="Change in fasting glucose (mg/dL) from baseline to 12 weeks",
            source="Table 2",
            priority="primary",
            estimate=0.05,
            p_value=0.967,
            significant=False,
        ),
        _edge(
            4,
            x="TRE at 12 weeks vs baseline",
            c="baseline",
            y="95% eating window (hours)",
            source="Table 2",
            priority="primary",
            estimate=-2.99,
            p_value=3.29e-17,
            significant=True,
        ),
    ]
    step1, step1_5 = _inputs(edges)

    result = run_step1_6(
        step1_output=step1,
        step1_5_output=step1_5,
        doc_dir=tmp_path,
    )

    by_id = {d["edge_id"]: d for d in result.report["decisions"]}
    assert by_id["EV-2020-Cienfuegos#1"]["drop_reason"] == "within_group_duplicate_of_between_group"
    assert by_id["EV-2020-Cienfuegos#2"]["drop_reason"] == "within_group_duplicate_of_between_group"
    assert by_id["EV-2020-Cienfuegos#3"]["kept"] is True
    assert by_id["EV-2020-Cienfuegos#4"]["kept"] is True


def test_step1_6_prefers_fully_adjusted_model_over_less_adjusted_models(tmp_path: Path) -> None:
    edges = [
        _edge(
            4,
            x="Television watching Model 1",
            y="Coronary artery disease risk",
            source="Table 2",
            priority="primary",
            estimate=1.44,
            notes="Model 1 univariable.",
        ),
        _edge(
            5,
            x="Television watching Model 2",
            y="Coronary artery disease risk",
            source="Table 2",
            priority="primary",
            estimate=1.28,
            notes="Model 2 adjusted for age and sex.",
        ),
        _edge(
            6,
            x="Television watching Model 3",
            y="Coronary artery disease risk",
            source="Table 2",
            priority="primary",
            estimate=1.15,
            notes="Model 3 extensive adjustment.",
        ),
    ]
    step1, step1_5 = _inputs(edges)

    result = run_step1_6(
        step1_output=step1,
        step1_5_output=step1_5,
        doc_dir=tmp_path,
    )

    by_id = {d["edge_id"]: d for d in result.report["decisions"]}
    assert by_id["EV-2020-Cienfuegos#4"]["drop_reason"] == "less_adjusted_duplicate_of_fully_adjusted"
    assert by_id["EV-2020-Cienfuegos#5"]["drop_reason"] == "less_adjusted_duplicate_of_fully_adjusted"
    assert by_id["EV-2020-Cienfuegos#6"]["kept"] is True


def test_step1_6_drops_sensitivity_and_curve_duplicates(tmp_path: Path) -> None:
    edges = [
        _edge(
            1,
            x="Late dinner timing",
            y="Glucose AUC",
            source="Figure 2",
            priority="primary",
            estimate=8.3,
        ),
        _edge(
            2,
            x="Late dinner timing",
            y="Postprandial glucose curve",
            source="Figure 2 time-course curve",
            priority="primary",
            estimate=None,
            has_numeric=True,
            notes="Curve version of the same glucose AUC finding.",
        ),
        _edge(
            3,
            x="Television watching MR IVW fixed-effects",
            y="Coronary artery disease risk",
            source="MR table",
            priority="primary",
            estimate=1.15,
            notes="Primary IVW fixed-effects analysis.",
        ),
        _edge(
            4,
            x="Television watching MR random-effects",
            y="Coronary artery disease risk",
            source="MR sensitivity table",
            priority="secondary",
            estimate=1.16,
            notes="Random-effects sensitivity analysis.",
        ),
    ]
    step1, step1_5 = _inputs(edges)

    result = run_step1_6(
        step1_output=step1,
        step1_5_output=step1_5,
        doc_dir=tmp_path,
    )

    by_id = {d["edge_id"]: d for d in result.report["decisions"]}
    assert by_id["EV-2020-Cienfuegos#1"]["kept"] is True
    assert by_id["EV-2020-Cienfuegos#2"]["drop_reason"] == "curve_duplicate_of_summary"
    assert by_id["EV-2020-Cienfuegos#3"]["kept"] is True
    assert by_id["EV-2020-Cienfuegos#4"]["drop_reason"] == "sensitivity_duplicate_of_main_analysis"


def test_step1_6_drops_auxiliary_no_difference_edges_but_keeps_core_metabolic_edges(tmp_path: Path) -> None:
    edges = [
        _edge(
            1,
            x="Sleep deprivation vs normal sleep",
            y="Insulin sensitivity index",
            source="Results",
            priority="primary",
            estimate=-1.2,
            p_value=0.01,
            significant=True,
        ),
        _edge(
            2,
            x="Sleep deprivation vs normal sleep",
            y="Disposition index",
            source="Results",
            priority="primary",
            estimate=-0.8,
            p_value=0.02,
            significant=True,
        ),
        _edge(
            3,
            x="Sleep deprivation vs normal sleep",
            y="Cortisol",
            source="Results",
            priority="secondary",
            estimate=None,
            p_value=0.7,
            significant=False,
            notes="No differences detected.",
        ),
        _edge(
            4,
            x="Sleep deprivation vs normal sleep",
            y="Physical activity",
            source="Results",
            priority="secondary",
            estimate=None,
            p_value=0.8,
            significant=False,
            notes="No differences detected.",
        ),
    ]
    step1, step1_5 = _inputs(edges)

    result = run_step1_6(
        step1_output=step1,
        step1_5_output=step1_5,
        doc_dir=tmp_path,
    )

    by_id = {d["edge_id"]: d for d in result.report["decisions"]}
    assert by_id["EV-2020-Cienfuegos#1"]["kept"] is True
    assert by_id["EV-2020-Cienfuegos#2"]["kept"] is True
    assert by_id["EV-2020-Cienfuegos#3"]["drop_reason"] == "low_research_value"
    assert by_id["EV-2020-Cienfuegos#4"]["drop_reason"] == "low_research_value"


def test_step1_6_keeps_sleep_domain_and_genetic_architecture_edges(tmp_path: Path) -> None:
    edges = [
        _edge(
            28,
            x="Lower rhythmicity factor score",
            y="Incident heart failure",
            source="PheWAS results",
            priority="exploratory",
            estimate=1.2,
            notes="Sleep domain factor score associated with disease risk.",
        ),
        _edge(
            31,
            x="Insufficient sleep duration factor score",
            y="Incident type 2 diabetes",
            source="PheWAS results",
            priority="exploratory",
            estimate=1.1,
            notes="Sleep duration domain highlighted in discussion.",
        ),
        _edge(
            47,
            x="Higher USP polygenic score",
            y="Anxiety disorders",
            source="PGS association results",
            priority="exploratory",
            estimate=1.05,
            notes="USP PGS association with anxiety disorders.",
        ),
        _edge(
            50,
            x="Genetically predicted USP",
            y="Anxiety disorder",
            source="MR results",
            priority="exploratory",
            estimate=1.08,
            notes="MR supports genetically predicted USP contribution to anxiety risk.",
        ),
    ]
    step1, step1_5 = _inputs(edges)

    result = run_step1_6(
        step1_output=step1,
        step1_5_output=step1_5,
        doc_dir=tmp_path,
    )

    by_id = {d["edge_id"]: d for d in result.report["decisions"]}
    for edge_id in (
        "EV-2020-Cienfuegos#28",
        "EV-2020-Cienfuegos#31",
        "EV-2020-Cienfuegos#47",
        "EV-2020-Cienfuegos#50",
    ):
        assert by_id[edge_id]["kept"] is True
        assert by_id[edge_id]["research_value_tier"] == "important_secondary"
