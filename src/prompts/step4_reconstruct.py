"""Step 4B – LLM-suggested quantitative reconstruction.

Per-edge fallback prompt. Only called when:

* The rule-based path (Step 4A) failed to recover a ``theta_hat``, AND
* ``should_attempt_llm_reconstruction`` decided the edge has enough
  positive signals to be worth a Codex call.

The model's role is **suggester only**. Its output is a *proposal* that
must pass ``validate_llm_reconstruction`` before being applied to the
edge. The model is told this explicitly so it does not try to take
shortcuts.
"""

from __future__ import annotations

import json
from typing import Any

_TEMPLATE = r"""# Step 4B: 单条 edge 的定量重构（兜底）

你是一名医学信息学审查员。前面的规则化重构未能为下面这条 edge 恢复
`theta_hat`。你现在的任务是**仅基于论文 OCR 原文**，判断是否可以
重构这条 edge 的定量信息，并按严格 JSON 输出你的提案。

---

## ⚠️ 规则（务必遵守）

1. 你**只能**使用下方提供的 OCR 原文。禁止访问外部资源、调用工具、
   执行代码、查阅其他论文或数据库。
2. `evidence_text` 必须逐字引用 OCR 原文中支持重构的片段。
   直接报告的数值必须能在 OCR 中逐字找到。由 OCR 数字计算出的派生值
   （例如 `theta_hat=ln(HR)` 或 `6.62 - 6.87 = -0.25`）可以不逐字出现在
   OCR 中，但必须在 `calculation` 里写明来源数字和计算过程。禁止使用
   OCR 中没有出现的数字作为计算输入。
3. 你的输出是**提案**，不是最终结果。下游会做：
   - OCR 证据数字可追溯性校验和派生值计算校验
   - 尺度一致性校验（ratio / difference）
   - CI 必须包住点估计的逻辑校验
   - confidence=low 直接拒绝
   未通过校验的提案会被丢弃。
4. 如果你不能从 OCR 中找到充分证据，请返回 `can_reconstruct=false`，
   其余数值字段填 null / 空数组。**这不是错误**——比起编造一个数值，
   诚实地承认无法重构是正确做法。
5. 若效应量是 ratio 类（HR / OR / RR / IRR）：
   - `reported_effect_value` 是论文报告的原始尺度值（如 0.84）
   - `theta_hat` 是 `ln(reported_effect_value)`（如 -0.1744）
   - `reported_ci` 在原始尺度，`ci` 在 log 尺度
6. 若效应量是 difference 类（MD / BETA / SMD / RD）：
   - `reported_effect_value == theta_hat`（同尺度）
   - `reported_ci == ci`（同尺度）
7. 如果论文直接报告了 effect 数值（如直接给出 HR / OR / β），
   `calculation` 可以填 `"directly reported"` 或简短说明，
   不要求复杂计算式。
8. `reported_p` / `p_value` 必须是数字或 null。若 OCR 给出具体 P 值，
   直接填该数字；若 OCR 没有具体数值但明确写明统计学显著（例如
   `significant`、`statistically significant`、`with significant P values
   after Bonferroni correction`），填 `0.001`，并在 `evidence_text` 中引用
   该显著性表述；若既没有具体数值也没有显著性表述，则填 null。
9. `confidence` 取值：
   - `high`：OCR 直接报告了效应值，或 OCR 明确给出可直接计算的源数字且
     计算非常简单
   - `medium`：OCR 给出关键源数字，但需要简单合并/换算，或部分字段
     （如 CI）缺失
   - `low`：证据不充分，建议拒绝；此时应直接返回
     `can_reconstruct=false`

---

## 当前 edge 元数据

```
edge_id: {edge_id}
X (exposure): {X}
Y (outcome): {Y}
C (control): {C}
subgroup: {subgroup}
outcome_type: {outcome_type}
effect_scale: {effect_scale}
statistical_method: {statistical_method}
adjustment_variables: {adjustment_variables}
source (paper location): {source}
notes: {notes}
```

## Step 1 已抽取的原始数值（可能为 null，正是因为 null 才需要兜底）

```
estimate: {step1_estimate}
ci: {step1_ci}
p_value: {step1_p_value}
has_numeric_estimate: {step1_has_numeric_estimate}
significant: {step1_significant}
```

## Step 1.5 推导的方程元数据

```
equation_type: {prevalidated_equation_type}
model: {prevalidated_model}
mu.family: {prevalidated_mu_family}
mu.type: {prevalidated_mu_type}
mu.scale: {prevalidated_mu_scale}
formula skeleton: {prevalidated_formula_skeleton}
```

---

## 论文 OCR 全文

{ocr_text}

---

## 输出格式

严格 JSON，恰好包含以下 11 个字段：

```json
{{
  "can_reconstruct": true,
  "reported_effect_value": -0.25,
  "reported_ci": [null, null],
  "reported_p": 0.001,
  "theta_hat": -0.25,
  "ci": [null, null],
  "p_value": 0.001,
  "method": "mean_difference_from_two_group_means",
  "evidence_text": "6.62 [0.85] vs 6.87 [0.76] hours; P < .001",
  "calculation": "6.62 - 6.87 = -0.25",
  "confidence": "high"
}}
```

如果无法重构：

```json
{{
  "can_reconstruct": false,
  "reported_effect_value": null,
  "reported_ci": [null, null],
  "reported_p": null,
  "theta_hat": null,
  "ci": [null, null],
  "p_value": null,
  "method": "",
  "evidence_text": "",
  "calculation": "",
  "confidence": "low"
}}
```
"""


def render(
    *,
    ocr_text: str,
    edge_id: str,
    X: str,
    Y: str,
    C: str | None,
    subgroup: str | None,
    outcome_type: str | None,
    effect_scale: str | None,
    statistical_method: str | None,
    adjustment_variables: list[str],
    source: str | None,
    notes: str | None,
    step1_estimate: float | None,
    step1_ci: list[float | None] | None,
    step1_p_value: Any,
    step1_has_numeric_estimate: bool | None,
    step1_significant: bool | None,
    prevalidated_equation_type: str,
    prevalidated_model: str,
    prevalidated_mu_family: str,
    prevalidated_mu_type: str,
    prevalidated_mu_scale: str,
    prevalidated_formula_skeleton: str,
) -> str:
    """Return the fully-interpolated Step 4B prompt for one edge."""
    return _TEMPLATE.format(
        ocr_text=ocr_text,
        edge_id=edge_id,
        X=X,
        Y=Y,
        C=C or "N/A",
        subgroup=subgroup or "overall",
        outcome_type=outcome_type or "unknown",
        effect_scale=effect_scale or "unknown",
        statistical_method=statistical_method or "unknown",
        adjustment_variables=json.dumps(adjustment_variables, ensure_ascii=False),
        source=source or "unknown",
        notes=notes or "",
        step1_estimate=step1_estimate,
        step1_ci=step1_ci or [None, None],
        step1_p_value=step1_p_value,
        step1_has_numeric_estimate=step1_has_numeric_estimate,
        step1_significant=step1_significant,
        prevalidated_equation_type=prevalidated_equation_type,
        prevalidated_model=prevalidated_model,
        prevalidated_mu_family=prevalidated_mu_family,
        prevalidated_mu_type=prevalidated_mu_type,
        prevalidated_mu_scale=prevalidated_mu_scale,
        prevalidated_formula_skeleton=prevalidated_formula_skeleton,
    )
