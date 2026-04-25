"""Step 2 – extract a single minimal edge.

The prompt is heavily simplified from the reference project's
``step2_fill_template.md``:

* All HPP-mapping fields are removed.
* ``epsilon`` sub-tree is removed.
* ``study_cohort`` is removed.
* Only the 7 top-level fields of ``MinimalEdge`` are requested.
* Step 1.5 prevalidation results are injected as "pre-computed fields"
  for deterministic override.

One codex exec call per edge.
"""

from __future__ import annotations

import json
from typing import Any

_TEMPLATE = r"""# 步骤 2: 为单个边提取最小化模板

你是一名医学信息学研究员。你收到：

1. 完整的论文文本
2. **一个**提取的边（X → Y 关系）及汇总统计量
3. **预确定的方程元数据**（equation_type、model、theta_hat、ci — 已验证）

你的任务：**根据论文原文填充以下 JSON 模板中的所有字段，输出一个完整的 JSON 对象。**

---

## ⚠️ 核心约束：一个边 = 一个 X → 一个 Y

> 每次调用此提示词处理恰好**一个**边。
> **不要**混合来自其他边的数据。

---

## 要填充的边

```
Edge #{edge_index}: {X} → {Y}
Control/reference: {C}
Subgroup: {subgroup}
Outcome type: {outcome_type}
Effect scale: {effect_scale}
Estimate: {estimate}
CI: {ci}
P-value: {p_value}
Source: {source}
Statistical method: {statistical_method}
Adjustment variables: {adjustment_variables}
```

## 论文信息

```
Paper title: {paper_title}
Paper abstract: {paper_abstract}
First author: {first_author}
Year: {year}
DOI: {doi}
Evidence type: {evidence_type}
```

---

## 预验证方程元数据（Step 1.5 输出，优先级最高）

以下字段已由确定性逻辑预计算，你的输出中这些字段**必须**与下面的值完全一致，不得修改：

```
equation_type: {prevalidated_equation_type}
model: {prevalidated_model}
theta_hat: {prevalidated_theta_hat}
ci: {prevalidated_ci}
equation_formula skeleton: {prevalidated_formula_skeleton}
```

---

## 你需要从论文填充的字段

### 1. equation_formula
一个对象 `{{"formula": "..."}}`。

- `formula`: 根据论文实际统计方法和上面预确定的 equation_type，编写数学公式。
- **必须使用数学符号**（β, γ, λ 等），严禁纯文字描述。
- 公式中 X 必须使用论文的**实际编码形式**（indicator function / 连续变量名）。
- 如果论文未调整协变量，不要强行加入 `+ γ^T·Z`。
- 如果是 E3 重复测量模型，必须包含 time×group 交互项。
- 可参考预验证提供的 formula skeleton 作为起点。

### 2. equation_formula_reported
包含以下子字段：

- `equation`: 数学公式字符串（与 equation_formula.formula 保持一致）
- `source`: `"extracted"`（论文有明确方程）或 `"reconstructed"`（根据方法描述重构）
- `model_type`: `"Cox"` / `"logistic"` / `"linear"` / `"Poisson"` / `"LMM"` / `"GEE"` / `"ANCOVA"` 等
- `link_function`: `"log"` / `"logit"` / `"identity"` 等
- `effect_measure`: `"HR"` / `"OR"` / `"RR"` / `"IR"` / `"IRR"` / `"MD"` / `"BETA"` 等
- `reported_effect_value`: 论文原始尺度效应值（ratio 类填原值如 0.84）
- `reported_ci`: 论文原始尺度 CI `[下界, 上界]`
- `reported_p`: p 值（**必须是 float 数字或 null**，不是字符串）
- `X`: 完整暴露描述（保留 "vs ..." 对照组信息）
- `Y`: 完整结局描述
- `Z`: 调整变量列表（未调整则为 `[]`）

### 3. literature_estimate
包含以下子字段：

- `theta_hat`: **使用预验证值**
- `ci`: **使用预验证值**
- `ci_level`: 通常为 0.95
- `p_value`: 论文报告的 p 值（**float 数字或 null**）
- `n`: 当前 edge 对应的样本量（亚组用亚组 n）
- `design`: `"RCT"` / `"cohort"` / `"cross-sectional"` / `"case-control"` / `"meta-analysis"` / `"MR"`
- `grade`: `"A"` / `"B"` / `"C"`
- `model`: **使用预验证值**
- `adjustment_set`: 调整变量列表（必须与 equation_formula_reported.Z 一致）
- `equation_type`: **使用预验证值**
- `equation_formula`: 与顶层 equation_formula.formula 相同

---

## ⛔ 硬匹配规则

### R1: 所有数值必须可追溯到论文原文
- 如果论文只报告了 group means 而没有 mean difference，`reported_effect_value` = null, `theta_hat` = null

### R2: 保留 step1 已提取的效应值
- step1 的 Estimate 字段已经从论文里抽出来了，step2 的 `reported_effect_value` 不允许无故填 null

### R3: reported_ci 存在 → reported_effect_value 必须存在

### R4: reported_p / p_value 必须是数字，不是字符串
- `"< 0.001"` → `0.001`（float）
- 如果论文给出明确数值 p 值，直接填该数值
- 如果论文没有明确数值，但明确表示统计学显著（例如 `significant`、`statistically significant`、`with significant P values after Bonferroni correction`），则填 `0.001`
- 如果论文没有明确数值，也没有明确表示显著，则填 `null`

### R5: 公式和 Z 必须一致
- 如果 equation 中无协变量项，则 Z 必须为 `[]`

### R6: crude incidence rate 不能包装成 Cox/HR
- 如果当前边的数值是 `"incidence rate per 1000 person-years"`、`IR`、或粗发生率：
  - `effect_measure` 必须填 `"IR"`
  - `model_type` 必须填 `"descriptive_rate"`
  - `link_function` 必须填 `"identity"`
  - `reported_effect_value` 是原始发生率
  - `reported_ci` 是原始发生率 CI
  - 不允许写 `"Cox"`、`"HR"`、`"IRR"`，除非该同一行明确报告的是 HR/IRR
  - 不允许写 `do(...)` 因果干预公式
- 论文方法部分提到 Cox，并不代表 Table 里的 crude incidence rate 是 Cox 结果。
- 对 crude IR，`theta_hat` 应与原始 IR 同尺度；不要计算 `ln(IR)`。

---

## 输出格式

输出**严格 JSON**，恰好包含以下 7 个顶层字段，不多不少：

```json
{{
  "edge_id": "{edge_id}",
  "paper_title": "{paper_title}",
  "paper_abstract": "{paper_abstract}",
  "equation_type": "{prevalidated_equation_type}",
  "equation_formula": {{
    "formula": "..."
  }},
  "equation_formula_reported": {{
    "equation": "...",
    "source": "extracted 或 reconstructed",
    "model_type": "...",
    "link_function": "...",
    "effect_measure": "...",
    "reported_effect_value": null,
    "reported_ci": [null, null],
    "reported_p": null,
    "X": "...",
    "Y": "...",
    "Z": []
  }},
  "literature_estimate": {{
    "theta_hat": null,
    "ci": [null, null],
    "ci_level": 0.95,
    "p_value": null,
    "n": null,
    "design": "...",
    "grade": "...",
    "model": "...",
    "adjustment_set": [],
    "equation_type": "{prevalidated_equation_type}",
    "equation_formula": "..."
  }}
}}
```

---

## 论文全文

{ocr_text}
"""


def render(
    *,
    ocr_text: str,
    edge_id: str,
    edge_index: int,
    X: str,
    Y: str,
    C: str | None,
    subgroup: str | None,
    outcome_type: str | None,
    effect_scale: str | None,
    estimate: float | None,
    ci: list[float | None] | None,
    p_value: float | str | None,
    source: str | None,
    statistical_method: str | None,
    adjustment_variables: list[str],
    paper_title: str,
    paper_abstract: str,
    first_author: str | None,
    year: int | None,
    doi: str | None,
    evidence_type: str,
    # Step 1.5 prevalidated fields
    prevalidated_equation_type: str,
    prevalidated_model: str,
    prevalidated_theta_hat: float | None,
    prevalidated_ci: list[float | None],
    prevalidated_formula_skeleton: str,
) -> str:
    """Return the fully-interpolated Step 2 prompt for one edge."""
    return _TEMPLATE.format(
        ocr_text=ocr_text,
        edge_id=edge_id,
        edge_index=edge_index,
        X=X,
        Y=Y,
        C=C or "N/A",
        subgroup=subgroup or "overall",
        outcome_type=outcome_type or "unknown",
        effect_scale=effect_scale or "unknown",
        estimate=estimate,
        ci=ci or [None, None],
        p_value=p_value,
        source=source or "unknown",
        statistical_method=statistical_method or "unknown",
        adjustment_variables=adjustment_variables,
        paper_title=paper_title,
        paper_abstract=paper_abstract,
        first_author=first_author or "unknown",
        year=year or "unknown",
        doi=doi or "N/A",
        evidence_type=evidence_type,
        prevalidated_equation_type=prevalidated_equation_type,
        prevalidated_model=prevalidated_model,
        prevalidated_theta_hat=prevalidated_theta_hat,
        prevalidated_ci=prevalidated_ci,
        prevalidated_formula_skeleton=prevalidated_formula_skeleton,
    )
