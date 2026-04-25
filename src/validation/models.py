"""Single source of truth for every stage payload in the pipeline.

Each Pydantic model below either:

* describes a `codex exec --output-schema` payload (Step 0/1/2), or
* describes the final on-disk `edges.json` shape, or
* describes Step 1.5's deterministic intermediate state.

The final `MinimalEdge` model uses ``extra="forbid"`` so the 7-field
contract is enforced both at runtime and at JSON-Schema level.
"""

from __future__ import annotations

import copy
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

EquationType = Literal["E1", "E2", "E3", "E4", "E5", "E6"]
EvidenceType = Literal[
    "review",
    "interventional",
    "causal",
    "mechanistic",
    "associational",
]
Confidence = Literal["high", "medium", "low"]
Priority = Literal["primary", "secondary", "exploratory"]
OutcomeType = Literal["continuous", "binary", "survival"]
Grade = Literal["A", "B", "C"]

CIBounds = Annotated[list[Optional[float]], Field(min_length=2, max_length=2)]


# Step 0: classification


class ClassificationOutput(BaseModel):
    """Step 0 codex output. Mirrors prompts/step0_classify.md."""

    model_config = ConfigDict(extra="forbid")

    primary_category: EvidenceType
    secondary_tags: list[str] = Field(default_factory=list)
    category_signals: list[str] = Field(default_factory=list)
    confidence: Confidence
    rationale: str = ""


# Step 1: paper-level enumerate


class PaperInfo(BaseModel):
    """Document-level metadata. ``paper_title`` and ``paper_abstract`` are
    finalized here and are never rewritten by downstream stages."""

    model_config = ConfigDict(extra="forbid")

    first_author: Optional[str] = None
    year: Optional[int] = None
    doi: Optional[str] = None
    short_title: Optional[str] = None
    paper_title: str
    paper_abstract: str


class Step1Edge(BaseModel):
    """One row of Step 1's edges[] array. ``p_value`` stays string-or-number
    here; Step 4 normalizes it to a float."""

    model_config = ConfigDict(extra="forbid")

    edge_index: int
    X: str
    C: Optional[str] = None
    Y: str
    subgroup: Optional[str] = None
    outcome_type: Optional[OutcomeType] = None
    effect_scale: Optional[str] = None
    estimate: Optional[float] = None
    ci: Optional[CIBounds] = None
    p_value: Optional[float | str] = None
    significant: Optional[bool] = None
    source: Optional[str] = None
    has_numeric_estimate: Optional[bool] = None
    statistical_method: Optional[str] = None
    adjustment_variables: list[str] = Field(default_factory=list)
    priority: Optional[Priority] = None
    notes: Optional[str] = None


class Step1Output(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paper_info: PaperInfo
    edges: list[Step1Edge]


# Step 1.5: deterministic prevalidation (internal state, not on disk under
# the final edge shape — lives in step1_5_prevalidation.json)


class MuCore(BaseModel):
    family: Literal["ratio", "difference"]
    type: str
    scale: Literal["log", "identity"]


class HardCheckResult(BaseModel):
    edge_index: int
    checks: list[dict[str, Any]] = Field(default_factory=list)
    passed: bool = True
    missing_values: list[str] = Field(default_factory=list)


class PrevalidationRecord(BaseModel):
    """Per-edge output of Step 1.5. Becomes the deterministic ground truth
    used to override Step 2's model output for the listed fields."""

    edge_index: int
    equation_type: EquationType
    model: str
    mu: MuCore
    formula_skeleton: str
    id_strategy: str
    theta_hat: Optional[float] = None
    ci: CIBounds = Field(default_factory=lambda: [None, None])
    reported_value: Optional[float] = None
    reported_ci: Optional[CIBounds] = None
    hard_check: HardCheckResult
    soft_issues: list[dict[str, Any]] = Field(default_factory=list)
    reasoning_chain: list[str] = Field(default_factory=list)
    adjustment_variables: list[str] = Field(default_factory=list)


class Step1_5Output(BaseModel):
    total_edges: int
    hard_check_passed: int
    hard_check_failed: int
    equation_type_distribution: dict[str, int] = Field(default_factory=dict)
    records: list[PrevalidationRecord]


# Final edge shape (Step 2 codex schema == on-disk edges.json item)


class EquationFormula(BaseModel):
    """Always wrapped as ``{"formula": "..."}``. Empty string for shell edges."""

    model_config = ConfigDict(extra="forbid")

    formula: str = ""


class EquationFormulaReported(BaseModel):
    """The exact 11 fields from PLAN.md L186-198."""

    model_config = ConfigDict(extra="forbid")

    equation: str = ""
    source: str = ""
    model_type: str = ""
    link_function: str = ""
    effect_measure: str = ""
    reported_effect_value: Optional[float] = None
    reported_ci: CIBounds = Field(default_factory=lambda: [None, None])
    reported_p: Optional[float] = None
    X: str = ""
    Y: str = ""
    Z: list[str] = Field(default_factory=list)


class LiteratureEstimate(BaseModel):
    """The exact 11 fields from PLAN.md L199-210. ``equation_type`` and
    ``equation_formula`` here are kept in sync with the top-level fields by
    final schema enforcement."""

    model_config = ConfigDict(extra="forbid")

    theta_hat: Optional[float] = None
    ci: CIBounds = Field(default_factory=lambda: [None, None])
    ci_level: Optional[float] = 0.95
    p_value: Optional[float] = None
    n: Optional[int] = None
    design: Optional[str] = None
    grade: Optional[Grade] = None
    model: Optional[str] = None
    adjustment_set: list[str] = Field(default_factory=list)
    equation_type: EquationType
    equation_formula: str = ""


class MinimalEdge(BaseModel):
    """Final edge shape — exactly 7 top-level fields. ``extra='forbid'``
    enforces the contract both at parse time and in the JSON Schema sent
    to ``codex exec --output-schema``."""

    model_config = ConfigDict(extra="forbid")

    edge_id: str
    paper_title: str
    paper_abstract: str
    equation_type: EquationType
    equation_formula: EquationFormula
    equation_formula_reported: EquationFormulaReported
    literature_estimate: LiteratureEstimate


# Stage-2 codex envelope: codex returns one MinimalEdge per call.
Step2Output = MinimalEdge


# Step 4B: LLM reconstruction *suggestion*.
# The model is the suggester; it never decides retention. The fields here
# describe a *proposed* quantitative reconstruction that must pass rule
# validation (validate_llm_reconstruction) before being applied to an edge.


class Step4ReconstructionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    can_reconstruct: bool
    reported_effect_value: Optional[float] = None
    reported_ci: CIBounds = Field(default_factory=lambda: [None, None])
    reported_p: Optional[float] = None
    theta_hat: Optional[float] = None
    ci: CIBounds = Field(default_factory=lambda: [None, None])
    p_value: Optional[float] = None
    method: str = ""
    evidence_text: str = ""
    calculation: str = ""
    confidence: Confidence


# JSON Schema export helpers


def _codex_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Pydantic JSON schema to the stricter subset codex expects.

    Codex's structured output path requires object schemas to declare:
    - ``additionalProperties: false``
    - ``required`` listing every key in ``properties``
    """
    normalized = copy.deepcopy(schema)

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                props = node.get("properties", {})
                node["additionalProperties"] = False
                node["required"] = list(props.keys())
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(normalized)
    return normalized


def step0_json_schema() -> dict[str, Any]:
    return _codex_strict_schema(ClassificationOutput.model_json_schema())


def step1_json_schema() -> dict[str, Any]:
    return _codex_strict_schema(Step1Output.model_json_schema())


def step2_json_schema() -> dict[str, Any]:
    return _codex_strict_schema(Step2Output.model_json_schema())


def minimal_edge_json_schema() -> dict[str, Any]:
    return _codex_strict_schema(MinimalEdge.model_json_schema())


def step4_reconstruction_json_schema() -> dict[str, Any]:
    return _codex_strict_schema(Step4ReconstructionOutput.model_json_schema())
