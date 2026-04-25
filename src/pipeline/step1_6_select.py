"""Step 1.6 – research-value semantic edge selection.

Step 1 intentionally maximizes recall. This stage decides which
candidate edges are worth sending to the expensive per-edge Step 2
``codex exec`` calls.

The selection principle is semantic, not purely numeric:

* keep edges that answer meaningful research questions in the paper;
* remove overlapping statistical expressions of the same question;
* prefer treatment-vs-control contrasts over omnibus tests when both exist;
* keep key negative results without expanding every no-difference contrast;
* keep quantitative quality as a label, not as the primary gate.

Writes ``step1_6_selection.json`` and returns filtered Step 1 / Step 1.5
objects for downstream stages.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.validation.models import Step1Edge, Step1Output, Step1_5Output

logger = logging.getLogger(__name__)

_RESULT_FILE = "step1_6_selection.json"

ResearchValueTier = Literal[
    "core",
    "important_secondary",
    "mechanistic",
    "negative_key_result",
    "low_value",
]

ComparisonType = Literal[
    "pairwise_control",
    "active_vs_active",
    "omnibus",
    "correlation",
    "process",
    "other",
]

AnalysisPopulation = Literal["main", "sensitivity", "exploratory"]


@dataclass
class Step1_6Result:
    """Selection result and filtered downstream inputs."""

    step1_output: Step1Output
    step1_5_output: Step1_5Output
    report: dict[str, Any]


def _edge_id(edge: Step1Edge) -> str:
    return getattr(edge, "edge_id", None) or edge.__dict__.get("edge_id", "")


def _norm(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _compact_key(text: str | None) -> str:
    text = _norm(text)
    text = re.sub(r"\b(change|changes|by|at|week|weeks|8|from|baseline|in|of|the)\b", " ", text)
    text = re.sub(r"\b(percent|percentage|kg|mg dl|pg ml|miu ml|mmhg|bpm|kcal day)\b", " ", text)
    return re.sub(r"\s+", "_", text).strip("_") or "endpoint"


def _combined_text(edge: Step1Edge) -> str:
    return " ".join(
        part
        for part in (
            edge.X,
            edge.C,
            edge.Y,
            edge.subgroup,
            edge.effect_scale,
            edge.source,
            edge.statistical_method,
            edge.priority,
            edge.notes,
        )
        if part
    ).lower()


def _paper_text(step1_output: Step1Output) -> str:
    info = step1_output.paper_info
    return " ".join(
        part
        for part in (
            info.paper_title,
            info.paper_abstract,
            info.short_title,
        )
        if part
    ).lower()


def _is_review_paper(step1_output: Step1Output) -> bool:
    text = _paper_text(step1_output)
    review_terms = (
        "review",
        "systematic review",
        "meta-analysis",
        "meta analysis",
        "narrative review",
        "scoping review",
        "literature review",
    )
    return any(term in text for term in review_terms)


def _analysis_population(edge: Step1Edge) -> AnalysisPopulation:
    text = _combined_text(edge)
    if any(
        token in text
        for token in (
            "completer",
            "per protocol",
            "sensitivity",
            "random effects",
            "random-effects",
            "weighted median",
            "mr egger",
            "mr-egger",
            "multivariable",
            "direct effect",
            "leave one out",
        )
    ):
        return "sensitivity"
    if (edge.priority or "").lower() == "exploratory" or any(
        token in text for token in ("post hoc", "subgroup", "exploratory")
    ):
        return "exploratory"
    return "main"


def _comparison_type(edge: Step1Edge) -> ComparisonType:
    x = _norm(edge.X)
    text = _combined_text(edge)
    if "adherent days" in text or "adherence" in text or "study week" in x:
        return "process"
    if "correlation" in text or "pearson" in text or "spearman" in text:
        return "correlation"
    if "randomized group" in x or "three group" in text or "across three" in text:
        return "omnibus"
    if " vs " in f" {x} ":
        if (
            ("control" in x or "placebo" in x or "usual care" in x or "soc" in x)
            and not ("4 h trf vs 6 h trf" in x or "6 h trf vs 4 h trf" in x)
        ):
            return "pairwise_control"
        if "4 h trf" in x and "6 h trf" in x:
            return "active_vs_active"
        return "other"
    return "other"


def _is_within_group_change(edge: Step1Edge) -> bool:
    x = _norm(edge.X)
    c = _norm(edge.C)
    text = _combined_text(edge)
    return (
        "baseline" in c
        or " vs baseline" in f" {x} "
        or "from baseline" in text and not _is_between_group_change(edge)
    )


def _is_between_group_change(edge: Step1Edge) -> bool:
    x = _norm(edge.X)
    text = _combined_text(edge)
    has_vs = " vs " in f" {x} "
    has_control = any(token in x for token in ("control", "placebo", "usual care", "soc"))
    has_change = "change" in _norm(edge.Y) or "over 12 weeks" in x or "between group" in text
    return has_vs and has_control and has_change and "baseline" not in _norm(edge.C)


def _is_intervention_feasibility_signal(edge: Step1Edge) -> bool:
    x = _norm(edge.X)
    endpoint = _endpoint_family(edge)
    return (
        endpoint in {"eating_window", "adherence"}
        and "tre" in x
        and "soc" not in x
        and "control" not in x
    )


def _adjustment_rank(edge: Step1Edge) -> int:
    """Return coarse model-adjustment rank.

    3 = fully adjusted/preferred, 2 = partially adjusted, 1 = crude/model 1,
    0 = no explicit adjustment hierarchy.
    """
    text = _combined_text(edge)
    if re.search(r"\bmodel\s*3\b", text) or "fully adjusted" in text or "extensive adjustment" in text:
        return 3
    if re.search(r"\bmodel\s*2\b", text) or "age sex" in text or "age and sex" in text:
        return 2
    if re.search(r"\bmodel\s*1\b", text) or "univariable" in text or "crude model" in text:
        return 1
    return 0


def _effect_form(edge: Step1Edge) -> str:
    text = _combined_text(edge)
    y = _norm(edge.Y)
    if any(token in text for token in ("curve", "time course", "trajectory", "postprandial profile")):
        return "curve"
    if "auc" in y or "area under" in text:
        return "summary"
    return "estimate"


def _is_auxiliary_low_value_endpoint(edge: Step1Edge) -> bool:
    endpoint = _endpoint_family(edge)
    return endpoint in {
        "cortisol",
        "catecholamines",
        "physical_activity",
        "subcutaneous_fat",
        "nefa",
        "glucose_effectiveness",
        "glucose_disappearance",
        "adipo_ir",
    }


def _is_genetic_architecture_edge(edge: Step1Edge) -> bool:
    text = _combined_text(edge)
    endpoint = _endpoint_family(edge)
    return endpoint in {"heart_failure", "type2_diabetes", "anxiety_disorder"} and any(
        token in text
        for token in (
            "rhythmicity factor",
            "sleep duration factor",
            "factor score",
            "polygenic score",
            "genetically predicted",
            "pgs",
            "usp",
        )
    )


def _is_no_difference(edge: Step1Edge) -> bool:
    text = _combined_text(edge)
    if edge.significant is False:
        return True
    if edge.p_value is None and any(
        token in text
        for token in (
            "no significant difference",
            "no difference",
            "not significant",
            "nonsignificant",
            "non significant",
        )
    ):
        return True
    return False


def _has_quantitative_signal(edge: Step1Edge) -> bool:
    if edge.estimate is not None:
        return True
    if edge.ci and any(v is not None for v in edge.ci):
        return True
    if edge.p_value is not None:
        return True
    return bool(edge.has_numeric_estimate)


def _quantitative_core(edge: Step1Edge, hard_check_passed: bool | None) -> str:
    if edge.estimate is not None and hard_check_passed is not False:
        return "direct_estimate"
    if edge.notes and re.search(r"-?\d+(?:\.\d+)?\s*(?:\[[^\]]+\]|\([^)]+\))?\s*vs\.?\s*-?\d", edge.notes, re.I):
        return "reconstructable"
    if edge.p_value is not None:
        return "p_only"
    if edge.has_numeric_estimate:
        return "numeric_context"
    return "none"


def _endpoint_family(edge: Step1Edge) -> str:
    # Endpoint family should be based primarily on Y. Notes may mention
    # mechanistic interpretations (e.g. energy intake explaining weight
    # loss), and using them here would collapse distinct scientific
    # questions into the same endpoint family.
    y = _norm(edge.Y)
    if "95 eating window" in y or "eating window" in y or "fasting window" in y:
        return "eating_window"
    if "body weight" in y or "weight loss" in y or "percentage weight" in y:
        return "body_weight"
    if "fat mass" in y and "visceral" not in y:
        return "fat_mass"
    if "lean mass" in y:
        return "lean_mass"
    if "visceral fat" in y:
        return "visceral_fat"
    if "fasting glucose" in y:
        return "fasting_glucose"
    if "type 2 diabetes" in y or "t2d" in y:
        return "type2_diabetes"
    if "heart failure" in y:
        return "heart_failure"
    if "anxiety disorder" in y or "anxiety disorders" in y:
        return "anxiety_disorder"
    if "glucose auc" in y or "glucose area under" in y or "postprandial glucose" in y or "glucose curve" in y:
        return "glucose_auc"
    if "insulin auc" in y or "insulin area under" in y or "postprandial insulin" in y or "insulin curve" in y:
        return "insulin_auc"
    if "fasting insulin" in y:
        return "fasting_insulin"
    if "insulin sensitivity" in y or y == "s i" or " si " in f" {y} ":
        return "insulin_sensitivity"
    if "disposition index" in y or y == "di":
        return "disposition_index"
    if "acute insulin response" in y or "airg" in y or "air g" in y:
        return "acute_insulin_response"
    if "corrected insulin response" in y or y == "cir":
        return "corrected_insulin_response"
    if "insulin sensitivity index" in y or y == "isi":
        return "insulin_sensitivity_index"
    if "insulin glucose ratio" in y or "insulin to glucose" in y:
        return "insulin_glucose_ratio"
    if "homa" in y or "insulin resistance" in y:
        return "homa_ir"
    if "hba1c" in y:
        return "hba1c"
    if "systolic blood pressure" in y:
        return "sbp"
    if "diastolic blood pressure" in y:
        return "dbp"
    if "blood pressure" in y:
        return "blood_pressure"
    if "heart rate" in y:
        return "heart_rate"
    if "ldl" in y:
        return "ldl"
    if "hdl" in y:
        return "hdl"
    if "triglyceride" in y:
        return "triglycerides"
    if "8 isoprostane" in y or "8-isoprostane" in y:
        return "8_isoprostane"
    if "tnf" in y:
        return "tnf_alpha"
    if "il 6" in y or "il-6" in y:
        return "il6"
    if "energy intake" in y or "calorie" in y:
        return "energy_intake"
    if "adherent" in y or "adherence" in y:
        return "adherence"
    if "cortisol" in y:
        return "cortisol"
    if "catecholamine" in y or "epinephrine" in y or "norepinephrine" in y:
        return "catecholamines"
    if "physical activity" in y or "activity" in y:
        return "physical_activity"
    if "subcutaneous fat" in y:
        return "subcutaneous_fat"
    if "nefa" in y or "free fatty acid" in y:
        return "nefa"
    if "glucose effectiveness" in y or y == "s g" or " sg " in f" {y} ":
        return "glucose_effectiveness"
    if "glucose disappearance" in y or "k g" in y or "kg " in f"{y} ":
        return "glucose_disappearance"
    if "adipo ir" in y or "adipo-ir" in y:
        return "adipo_ir"
    return _compact_key(edge.Y)


def _research_value_tier(edge: Step1Edge, comparison: ComparisonType) -> ResearchValueTier:
    text = _combined_text(edge)
    priority = (edge.priority or "").lower()
    endpoint = _endpoint_family(edge)

    if comparison == "process":
        return "mechanistic" if _is_intervention_feasibility_signal(edge) else "low_value"
    if comparison == "correlation":
        return "mechanistic" if "weight" in endpoint or "weight loss" in text else "low_value"
    if _is_auxiliary_low_value_endpoint(edge) and _is_no_difference(edge):
        return "low_value"
    if comparison == "active_vs_active" and _is_no_difference(edge):
        if priority == "primary" or endpoint == "body_weight":
            return "core"
        return "low_value"
    if _is_genetic_architecture_edge(edge):
        return "important_secondary"
    if priority == "primary" or endpoint == "body_weight":
        return "core"
    if endpoint in {"energy_intake", "eating_window", "adherence"}:
        return "mechanistic"
    if endpoint in {
        "fasting_glucose",
        "glucose_auc",
        "insulin_auc",
        "type2_diabetes",
        "heart_failure",
        "anxiety_disorder",
        "hba1c",
        "sbp",
        "dbp",
        "blood_pressure",
        "heart_rate",
        "ldl",
        "hdl",
        "triglycerides",
        "tnf_alpha",
        "il6",
    }:
        return "negative_key_result"
    if endpoint in {
        "fat_mass",
        "lean_mass",
        "visceral_fat",
        "fasting_insulin",
        "insulin_sensitivity",
        "disposition_index",
        "acute_insulin_response",
        "corrected_insulin_response",
        "insulin_sensitivity_index",
        "insulin_glucose_ratio",
        "homa_ir",
        "8_isoprostane",
    }:
        return "important_secondary"
    if priority == "secondary":
        return "important_secondary"
    return "low_value"


def _selection_priority(
    *,
    tier: ResearchValueTier,
    comparison: ComparisonType,
    analysis: AnalysisPopulation,
    quantitative_core: str,
) -> int:
    tier_score = {
        "core": 500,
        "important_secondary": 400,
        "mechanistic": 350,
        "negative_key_result": 300,
        "low_value": 0,
    }[tier]
    comparison_score = {
        "pairwise_control": 80,
        "omnibus": 50,
        "other": 40,
        "correlation": 25,
        "active_vs_active": 10,
        "process": 0,
    }[comparison]
    analysis_score = {"main": 40, "exploratory": 15, "sensitivity": 0}[analysis]
    quant_score = {
        "direct_estimate": 30,
        "reconstructable": 25,
        "p_only": 15,
        "numeric_context": 10,
        "none": 0,
    }[quantitative_core]
    return tier_score + comparison_score + analysis_score + quant_score


def _has_any_pairwise_control(decisions: list[dict[str, Any]], endpoint_key: str) -> bool:
    return any(
        d["duplicate_group_id"] == endpoint_key
        and d["comparison_type"] == "pairwise_control"
        and d["research_value_tier"] != "low_value"
        for d in decisions
    )


def _has_between_group(decisions: list[dict[str, Any]], endpoint_key: str) -> bool:
    return any(
        d["duplicate_group_id"] == endpoint_key
        and d["is_between_group_change"]
        and d["research_value_tier"] != "low_value"
        for d in decisions
    )


def _has_fully_adjusted(decisions: list[dict[str, Any]], endpoint_key: str) -> bool:
    return any(
        d["duplicate_group_id"] == endpoint_key
        and d["adjustment_rank"] >= 3
        and d["research_value_tier"] != "low_value"
        for d in decisions
    )


def _has_main_analysis(decisions: list[dict[str, Any]], endpoint_key: str) -> bool:
    return any(
        d["duplicate_group_id"] == endpoint_key
        and d["analysis_population"] == "main"
        and d["research_value_tier"] != "low_value"
        for d in decisions
    )


def _has_summary_analysis(decisions: list[dict[str, Any]], endpoint_key: str) -> bool:
    return any(
        d["duplicate_group_id"] == endpoint_key
        and d["effect_form"] != "curve"
        and d["research_value_tier"] != "low_value"
        for d in decisions
    )


def _filter_step1_output(step1_output: Step1Output, kept_ids: set[str]) -> Step1Output:
    kept_edges = [edge for edge in step1_output.edges if _edge_id(edge) in kept_ids]
    return step1_output.model_copy(update={"edges": kept_edges})


def _filter_step1_5_output(step1_5_output: Step1_5Output, kept_indices: set[int]) -> Step1_5Output:
    records = [rec for rec in step1_5_output.records if rec.edge_index in kept_indices]
    eq_dist: dict[str, int] = {}
    hard_passed = 0
    hard_failed = 0
    for rec in records:
        eq_dist[rec.equation_type] = eq_dist.get(rec.equation_type, 0) + 1
        if rec.hard_check.passed:
            hard_passed += 1
        else:
            hard_failed += 1
    return Step1_5Output(
        total_edges=len(records),
        hard_check_passed=hard_passed,
        hard_check_failed=hard_failed,
        equation_type_distribution=eq_dist,
        records=records,
    )


def run_step1_6(
    *,
    step1_output: Step1Output,
    step1_5_output: Step1_5Output,
    doc_dir: Path,
    include_exploratory: bool = False,
    include_mechanistic: bool = True,
    include_negative_key_results: bool = True,
) -> Step1_6Result:
    """Select research-meaningful, non-overlapping edges for Step 2."""
    preval_by_index = {rec.edge_index: rec for rec in step1_5_output.records}
    decisions: list[dict[str, Any]] = []
    is_review_paper = _is_review_paper(step1_output)

    for edge in step1_output.edges:
        rec = preval_by_index.get(edge.edge_index)
        comparison = _comparison_type(edge)
        analysis = _analysis_population(edge)
        tier = _research_value_tier(edge, comparison)
        endpoint_key = _endpoint_family(edge)
        quant_core = _quantitative_core(edge, rec.hard_check.passed if rec else None)
        within_group = _is_within_group_change(edge)
        between_group = _is_between_group_change(edge)
        adjustment_rank = _adjustment_rank(edge)
        effect_form = _effect_form(edge)
        decision = {
            "edge_id": _edge_id(edge),
            "edge_index": edge.edge_index,
            "X": edge.X,
            "Y": edge.Y,
            "source": edge.source,
            "priority": edge.priority,
            "research_value_tier": tier,
            "comparison_type": comparison,
            "analysis_population": analysis,
            "is_no_difference": _is_no_difference(edge),
            "is_within_group_change": within_group,
            "is_between_group_change": between_group,
            "is_intervention_feasibility_signal": _is_intervention_feasibility_signal(edge),
            "adjustment_rank": adjustment_rank,
            "effect_form": effect_form,
            "auxiliary_low_value_endpoint": _is_auxiliary_low_value_endpoint(edge),
            "genetic_architecture_edge": _is_genetic_architecture_edge(edge),
            "quantitative_core": quant_core,
            "duplicate_group_id": endpoint_key,
            "selection_priority": _selection_priority(
                tier=tier,
                comparison=comparison,
                analysis=analysis,
                quantitative_core=quant_core,
            ),
            "kept": True,
            "drop_reason": None,
            "selection_reason": "",
            "preferred_over": [],
        }
        decisions.append(decision)

    for decision in decisions:
        endpoint_key = decision["duplicate_group_id"]
        drop_reason: str | None = None

        if is_review_paper:
            drop_reason = "review_article_skipped"
        elif decision["research_value_tier"] == "low_value":
            drop_reason = "low_research_value"
        elif decision["comparison_type"] == "correlation" and decision["quantitative_core"] != "direct_estimate":
            drop_reason = "correlation_without_verified_effect"
        elif (
            decision["is_within_group_change"]
            and not decision["is_intervention_feasibility_signal"]
            and _has_between_group(decisions, endpoint_key)
        ):
            drop_reason = "within_group_duplicate_of_between_group"
        elif 0 < decision["adjustment_rank"] < 3 and _has_fully_adjusted(decisions, endpoint_key):
            drop_reason = "less_adjusted_duplicate_of_fully_adjusted"
        elif decision["analysis_population"] == "sensitivity" and _has_main_analysis(decisions, endpoint_key):
            drop_reason = "sensitivity_duplicate_of_main_analysis"
        elif decision["comparison_type"] == "omnibus" and _has_any_pairwise_control(decisions, endpoint_key):
            drop_reason = "omnibus_duplicate_of_pairwise_control"
        elif decision["effect_form"] == "curve" and _has_summary_analysis(decisions, endpoint_key):
            drop_reason = "curve_duplicate_of_summary"
        elif (
            decision["comparison_type"] == "active_vs_active"
            and decision["is_no_difference"]
            and decision["research_value_tier"] != "core"
        ):
            drop_reason = "active_vs_active_not_core_question"
        elif decision["auxiliary_low_value_endpoint"] and decision["is_no_difference"]:
            drop_reason = "auxiliary_no_difference_low_value"
        elif decision["comparison_type"] == "correlation" and decision["quantitative_core"] == "direct_estimate":
            # Correlations with hard-check pass may be kept only as mechanistic.
            if not include_mechanistic:
                drop_reason = "mechanistic_disabled"
        elif decision["research_value_tier"] == "mechanistic" and not include_mechanistic:
            drop_reason = "mechanistic_disabled"
        elif decision["research_value_tier"] == "negative_key_result" and not include_negative_key_results:
            drop_reason = "negative_key_results_disabled"
        elif (
            decision["analysis_population"] == "exploratory"
            and not include_exploratory
            and decision["research_value_tier"] != "mechanistic"
            and not decision["genetic_architecture_edge"]
        ):
            drop_reason = "exploratory_disabled"

        if drop_reason:
            decision["kept"] = False
            decision["drop_reason"] = drop_reason
            decision["selection_reason"] = f"Dropped: {drop_reason}."
        else:
            decision["selection_reason"] = (
                f"Kept as {decision['research_value_tier']} "
                f"{decision['comparison_type']} edge for endpoint '{endpoint_key}'."
            )

    kept_by_group: dict[str, list[dict[str, Any]]] = {}
    for decision in decisions:
        if decision["kept"]:
            kept_by_group.setdefault(decision["duplicate_group_id"], []).append(decision)

    for decision in decisions:
        if decision["kept"]:
            continue
        alternatives = kept_by_group.get(decision["duplicate_group_id"], [])
        decision["preferred_over"] = [
            alt["edge_id"] for alt in alternatives
            if alt["edge_id"] != decision["edge_id"]
        ]

    kept_ids = {d["edge_id"] for d in decisions if d["kept"]}
    kept_indices = {
        edge.edge_index for edge in step1_output.edges
        if _edge_id(edge) in kept_ids
    }
    selected_step1 = _filter_step1_output(step1_output, kept_ids)
    selected_step1_5 = _filter_step1_5_output(step1_5_output, kept_indices)

    counts_by_tier: dict[str, int] = {}
    dropped_by_reason: dict[str, int] = {}
    for decision in decisions:
        counts_by_tier[decision["research_value_tier"]] = (
            counts_by_tier.get(decision["research_value_tier"], 0) + 1
        )
        if not decision["kept"]:
            reason = decision["drop_reason"] or "unknown"
            dropped_by_reason[reason] = dropped_by_reason.get(reason, 0) + 1

    report = {
        "total_candidates": len(step1_output.edges),
        "kept_edges": len(selected_step1.edges),
        "dropped_edges": len(step1_output.edges) - len(selected_step1.edges),
        "counts_by_research_value_tier": counts_by_tier,
        "dropped_by_reason": dropped_by_reason,
        "config": {
            "include_exploratory": include_exploratory,
            "include_mechanistic": include_mechanistic,
            "include_negative_key_results": include_negative_key_results,
            "review_article_detected": is_review_paper,
        },
        "kept_edge_ids": [_edge_id(edge) for edge in selected_step1.edges],
        "dropped_edge_ids": [
            d["edge_id"] for d in decisions if not d["kept"]
        ],
        "decisions": decisions,
    }

    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / _RESULT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "[Step 1.6] Selected %d/%d edge(s) for Step 2; dropped_by_reason=%s",
        report["kept_edges"],
        report["total_candidates"],
        dropped_by_reason,
    )
    return Step1_6Result(
        step1_output=selected_step1,
        step1_5_output=selected_step1_5,
        report=report,
    )
