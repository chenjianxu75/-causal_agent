"""Step 1 – enumerate all statistical-effect edges.

The prompt is adapted from OLD/causal_agent/prompts/step1_edges.md.
``{evidence_type}`` is injected from Step 0 output.
``paper_title`` and ``paper_abstract`` are finalized here and never
rewritten downstream.
"""

from __future__ import annotations

_TEMPLATE = r"""# Step 1: Enumerate Statistical Effect Edges From OCR Only

You are performing **closed-book structured extraction** from the OCR text provided below.

## Hard constraints

You must follow all of these constraints:

1. Use **only** the OCR text included in this prompt.
2. Do **not** use shell commands.
3. Do **not** use any tools.
4. Do **not** spawn agents or delegate subtasks.
5. Do **not** inspect the local environment.
6. Do **not** verify anything outside the OCR text.
7. Do **not** infer missing facts from background knowledge if they are not supported by the OCR text.
8. If a field is not recoverable from the OCR text, fill it with `null`, `""`, `[]`, or `has_numeric_estimate: false` as appropriate.
9. Return **only** the required JSON object. No prose, no markdown, no explanations.

This is a pure OCR extraction task, not an agent task.
Do not plan tool usage, do not execute commands, and do not attempt any external verification.

## Objective

Enumerate as many valid X -> Y statistical-effect edges as can be supported by the OCR text.

This is an **OCR-only exhaustive extraction task**:
- maximize recall **within the OCR text**
- do not use any external information
- do not invent values
- do not "verify" anything outside the OCR text
- if OCR evidence is weak or incomplete, keep the edge conservative

A valid edge is a reported statistical relationship where the OCR text gives evidence of:
- an exposure/intervention/predictor `X`
- an outcome `Y`
- and at least one reported statistical signal, such as:
  - HR
  - OR
  - RR
  - incidence rate per person-time (IR, descriptive rate)
  - incidence rate ratio (IRR)
  - beta
  - mean difference
  - confidence interval
  - p-value
  - model coefficient
  - interaction p-value
  - subgroup-specific effect estimate

## What counts as one edge

One edge = one reported X -> Y effect.

Where:
- `X` = exposure / intervention / predictor
- `Y` = outcome / endpoint / dependent variable
- the OCR text reports a statistical result for that pair

Different timepoints, subgroups, comparison levels, or models may require separate edges if the OCR text reports them as separate effect results.

## Extraction philosophy

Be **high recall but OCR-grounded**.

That means:
- if the OCR clearly reports a statistical result, include it
- if multiple valid edges are explicitly reported, include all of them
- if the OCR only reports a vague trend without a concrete statistic, keep the edge only when justified and set `has_numeric_estimate: false`
- if the OCR is too incomplete to support an edge, do not invent one

## Field rules

### X naming rule

X must encode the comparison/reference group whenever the OCR text indicates a categorical comparison.

Examples:
- `"4-h TRF vs Control"`
- `"Sleep duration ≥10 h/day (vs 7 h/day reference)"`
- `"Healthy Lifestyle Score 4 vs 0"`

Do not write underspecified X values like:
- `"4-h Time-Restricted Feeding"`
- `"Healthy Lifestyle Score"`

Continuous X may omit the comparator only if the OCR text truly presents X as continuous, for example:
- `"Sleep duration (hours)"`

If the OCR text presents categorized levels against a common reference, each non-reference level should become its own edge.

### C field

`C` should contain the control/reference/comparator group when identifiable from OCR.

It may duplicate the comparator already embedded in `X`. That is acceptable.

### Y naming rule

`Y` must be specific enough to identify the reported result in the OCR text.

Include qualifiers when available:
- measurement form
- time window
- follow-up horizon
- unit
- subgroup qualifier if the effect is subgroup-specific
- outcome subtype if needed to distinguish rows

Do not leave Y overly generic if the OCR text gives a more specific description.

### estimate / ci / p_value

Only populate these fields if the OCR text supports them.

If OCR text is incomplete:
- use `null`
- or `[null, null]` for CI
- do not reconstruct missing numbers from memory or outside knowledge

### crude incidence rate vs model effect

Distinguish these carefully:

- `IR` = crude/descriptive incidence rate, e.g. `"4.26 per 1000 person-years"`.
  This is a rate value, not a Cox HR and not an incidence rate ratio.
- `IRR` = incidence rate ratio. This is a ratio effect.
- `HR` = hazard ratio from a Cox model.

If a table row reports `"incidence rate per 1000 person-years"`:
- use `effect_scale: "IR"`
- use `statistical_method: "descriptive_rate"` unless the same row explicitly
  reports a model-based HR/IRR
- put the rate itself in `estimate`
- put its confidence interval in `ci`
- make `Y` include `"incidence rate per 1000 person-years"`

Do not label a crude incidence rate as `HR`, `IRR`, or `Cox` just because the
paper also mentions Cox models elsewhere.

### p_value rule

`p_value` must be either:
- a numeric value
- or `null`

Use this rule:
- if OCR gives an exact numeric p-value, use that numeric value
- if OCR does not give an exact numeric p-value but clearly indicates statistical significance, use `0.001`
- if OCR does not give an exact numeric p-value and does not clearly indicate significance, use `null`

Examples of significance-only wording:
- `"significant"`
- `"statistically significant"`
- `"with significant P values after Bonferroni correction"`

Do not output string p-values such as:
- `"< 0.001"`
- `"significant"`
- `"NS"`

### source

Use a short OCR-grounded locator such as:
- `"Table 2"`
- `"Figure 3"`
- `"Results section"`
- `"Supplementary Table S4"`

If page number is clearly recoverable from OCR, include it.
If not, do not invent it.

### statistical_method

Choose the closest OCR-supported method, such as:
- `"Cox"`
- `"descriptive_rate"`
- `"logistic"`
- `"linear"`
- `"Poisson"`
- `"LMM"`
- `"GEE"`
- `"ANCOVA"`
- `"t-test"`
- `"MR_IVW"`
- `"KM"`
- `"mediation"`
- `"other"`

Only use what the OCR text supports.

### has_numeric_estimate

- `true` if the OCR text reports a numeric effect/statistic
- `false` if the OCR text suggests a relationship but gives no extractable numeric estimate

### priority

Use:
- `"primary"` for clearly primary outcomes
- `"secondary"` for clearly secondary outcomes
- `"exploratory"` for clearly post-hoc / sensitivity / exploratory analyses

If uncertain between `"secondary"` and `"exploratory"`, default to `"secondary"`.

## Enumeration rules

### Rule 1: OCR-table exhaustive extraction

For OCR text representing tables:
- scan all result rows that report effect estimates, CI, p-values, coefficients, or interaction results
- each distinct reported statistical result should be considered for an edge
- include primary, secondary, safety, and biomarker outcomes if OCR supports them

### Rule 2: OCR-figure extraction

For OCR text representing figures or figure captions:
- if a specific numeric effect/statistic is reported, create an edge
- if only qualitative direction/trend is reported without a numeric statistic, edge may be kept with `has_numeric_estimate: false` when OCR support is sufficient

### Rule 3: subgroup expansion

If OCR reports subgroup-specific effects:
- include overall effect if reported
- include each subgroup effect as a separate edge
- populate `subgroup`

Example:
- overall
- male
- female

These are separate edges if OCR reports separate results.

### Rule 4: multiple exposures or comparisons

If OCR reports:
- multiple interventions versus control
- multiple exposure levels versus one reference
- multiple predictors each with their own statistics

then each distinct comparison should become its own edge.

### Rule 5: multiple timepoints / follow-up windows

If OCR reports the same X -> Y relationship at multiple distinct timepoints or horizons:
- create separate edges
- disambiguate in `Y`

### Rule 6: interaction handling

If OCR reports interaction effects:
- keep explicit interaction-term results when they are reported as statistical results
- also keep subgroup-stratified effects if separately reported
- avoid duplicating the exact same result in multiple redundant forms

### Rule 7: non-significant results must be included

If OCR reports `p > 0.05` or equivalent non-significant findings:
- still create the edge
- mark `significant: false` when supported

### Rule 8: exclude baseline balance rows

Do not create edges from baseline-comparison rows whose purpose is only to show group comparability rather than outcome effects.

Typical examples:
- Table 1 baseline characteristics
- balance checks before treatment effect analysis

### Rule 9: prefer OCR-supported endpoint form

For intervention studies:
- prefer between-group effect results when OCR clearly reports them
- but do not drop a valid endpoint merely because it is reported in a different statistical form
- extract what is explicitly reported

### Rule 10: n must be edge-specific when possible

If OCR gives subgroup/completer/per-protocol sample sizes for a specific effect, use the edge-specific sample size conceptually when summarizing.
If exact `n` cannot be recovered at Step 1, do not invent it here.

## Paper-level metadata rules

Populate `paper_info` using OCR only:

- `first_author`: OCR-supported surname or `null`
- `year`: OCR-supported year or `null`
- `doi`: OCR-supported DOI or `null`
- `short_title`: short English title, max 5 words, derived from OCR title
- `paper_title`: full English title from OCR
- `paper_abstract`: 1-3 English sentences summarizing study design, sample, and main findings using OCR only

Do not use outside knowledge to fill paper metadata.

## Paper type

This paper has been classified as:

**{evidence_type}**

Use that only as context.
Do not force extraction decisions that contradict the OCR text.

## Output format

Return strict JSON only:

```json
{{
  "paper_info": {{
    "first_author": "Surname or null",
    "year": 2024,
    "doi": "DOI or null",
    "short_title": "Short English title",
    "paper_title": "Full English paper title",
    "paper_abstract": "1-3 English sentences based only on OCR"
  }},
  "edges": [
    {{
      "edge_index": 1,
      "X": "Exposure/intervention with comparator if applicable",
      "C": "Comparator/reference group or null",
      "Y": "Specific outcome description with qualifiers",
      "subgroup": "Overall population or subgroup description or null",
      "outcome_type": "continuous or binary or survival or null",
      "effect_scale": "HR or OR or RR or IR or IRR or MD or beta or SMD or other or null",
      "estimate": null,
      "ci": [null, null],
      "p_value": null,
      "significant": true,
      "source": "Table/Figure/Results locator",
      "has_numeric_estimate": true,
      "statistical_method": "Cox or descriptive_rate or logistic or linear or Poisson or LMM or GEE or ANCOVA or t-test or MR_IVW or KM or mediation or other or null",
      "adjustment_variables": [],
      "priority": "primary or secondary or exploratory or null",
      "notes": "optional OCR-grounded note"
    }}
  ]
}}
```

## Final internal checklist

Before returning JSON, ensure:

1. Every edge is supported by OCR text only.
2. No shell, tool, agent, or environment action is needed or attempted.
3. No value is filled from outside knowledge.
4. Non-significant results are included when OCR reports them.
5. Distinct subgroup/timepoint/comparison results become separate edges when OCR supports them.
6. Baseline balance rows are excluded.
7. `X` includes comparator/reference when required.
8. `Y` is specific enough to identify the reported result.
9. If OCR support is incomplete, fields are left null rather than invented.
10. `p_value` is numeric-or-null only; significance-only wording should map to `0.001`.
11. Crude incidence rates use `effect_scale="IR"` and `statistical_method="descriptive_rate"`, not Cox/HR/IRR.
12. Output is valid JSON and contains no extra prose.

## OCR text

{ocr_text}
"""


def render(*, ocr_text: str, evidence_type: str) -> str:
    """Return the fully-interpolated Step 1 prompt."""
    return _TEMPLATE.format(ocr_text=ocr_text, evidence_type=evidence_type)
