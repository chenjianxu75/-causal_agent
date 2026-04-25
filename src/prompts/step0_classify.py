"""Step 0 – classify the paper's evidence type.

The prompt is adapted from OLD/causal_agent/prompts/step0_classify.md,
kept bilingual (Chinese body with English JSON keys) to match the
original training signal the model was fine-tuned with.
"""

from __future__ import annotations

_TEMPLATE = r"""# Step 0: 论文研究类型分类

你是医学信息学研究员。请仔细阅读下面的论文全文，判断它属于哪种研究类型。

## 五种类型及判断规则（按优先级排列）

### 0. review（综述 / 叙述性综述 / 系统综述 / meta-analysis）

判断依据——论文中出现以下**任一**信号：

- 标题或摘要明确包含 review, systematic review, meta-analysis, narrative review, scoping review
- 论文主要是在总结多个既往研究，而不是报告本研究原创数据
- 文中大量使用 "we review", "this review", "summarize evidence", "literature search"
- 没有明确的单一研究样本、原创实验/队列/试验结果，而是引用多篇研究结果

注意：如果是 review，即使文中引用了 RCT、cohort、MR 等结果，也应归为 `review`。

### 1. interventional（干预性研究 / RCT / 临床试验）

判断依据——论文中出现以下**任一**信号：

- 方法部分含有关键词：randomized, double-blind, placebo, allocation, clinical trial, crossover
- 有 NCT 注册号或试验注册信息
- 明确描述了干预组 vs 对照组的分组设计
- PubMed 文献类型标注为 "Randomized Controlled Trial" 或 "Clinical Trial"

### 2. causal（观察性因果推断）

判断依据——论文中出现以下**任一**信号（且**不满足** interventional 条件）：

- Mendelian randomization (MR), instrumental variable, 2SLS
- target-trial emulation, front-door/back-door criterion
- difference-in-differences, regression discontinuity
- propensity score, IPTW, g-formula, TMLE, negative control

### 3. mechanistic（机制/中介/通路分析）

判断依据——论文中出现以下**任一**信号（且**不满足**前两种条件）：

- mediation analysis, indirect effect, ACME, ADE
- 明确的 X → M → Y 通路分析
- 论文核心目的是阐释某一生物机制（如通过何种中间变量起作用）

### 4. associational（相关/描述/一般观察性研究）

判断依据——以上三种都不满足时归为此类：

- 队列/横断面研究，仅报告调整后的 OR / HR / β / C statistic
- 没有因果推断方法，没有干预设计
- 仅描述关联性

## 冲突消解（按优先级，高优先级覆盖低优先级）

0. 标题/摘要/正文明确是 review / systematic review / meta-analysis → **review**
1. 非 review 且有 randomized / RCT / crossover / NCT注册号 → **interventional**
2. 非 review 且无干预但有因果识别方法 + 有中介分析 → **mechanistic**
3. 非 review 且无干预但有因果识别方法 → **causal**
4. 非 review 且仅有中介分析但无因果识别 → **mechanistic**
5. 非 review 且其余 → **associational**

## 输出格式（严格 JSON，不要输出任何其他内容）

```json
{
  "primary_category": "review 或 interventional 或 causal 或 mechanistic 或 associational",
  "secondary_tags": [
    "可选的补充标签，如 crossover, MR, mediation, gene-environment-interaction"
  ],
  "category_signals": [
    "信号1：引用论文中的原文片段或具体位置",
    "信号2：引用论文中的原文片段或具体位置"
  ],
  "confidence": "high 或 medium 或 low",
  "rationale": "用1-2句话简要说明你为什么选择这个类型"
}
```

注意：

- `category_signals` 必须引用论文中的具体文字或位置，不要泛泛而谈
- 如果无法确定，confidence 标为 low 并在 rationale 中说明原因

---

## 论文全文

{ocr_text}
"""


def render(*, ocr_text: str) -> str:
    """Return the fully-interpolated Step 0 prompt."""
    return _TEMPLATE.replace("{ocr_text}", ocr_text)
