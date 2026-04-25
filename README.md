# causal_agent_codex

`causal_agent_codex` 是一个基于本地 `codex exec` 的医学文献 OCR 文本因果边抽取流水线。它改造自原始 `causal_agent` 思路，但不再调用 OpenAI API 或其他 API key 后端，而是把所有 LLM 推理统一交给本机 Codex CLI。

本仓库当前目标是从已经 OCR 好的 `.md` / `.txt` 论文全文中抽取精简版 `edges.json`。最终每条边只保留 7 个顶层字段：

```json
{
  "edge_id": "...",
  "paper_title": "...",
  "paper_abstract": "...",
  "equation_type": "E1",
  "equation_formula": { "formula": "..." },
  "equation_formula_reported": { "...": "..." },
  "literature_estimate": { "...": "..." }
}
```

## 核心特点

- **只读 OCR 文本**：本项目不做 OCR，不读取 PDF 图片，不访问外部论文数据库。
- **本地 Codex CLI 后端**：通过 `codex exec` 调用模型，prompt 通过 `stdin` 传入，schema 通过 `--output-schema` 传入。
- **精简字段输出**：只生成项目需要的 MinimalEdge 7 字段结构，移除 HPP mapping、study cohort、epsilon 等字段。
- **Step 1 closed-book extraction**：Step 1 明确禁止模型查外部、开 shell、创建子代理或做 agentic investigation。
- **确定性规则层**：Step 1.5 / Step 1.6 / Step 3 / Step 4 尽量用规则做筛选、审查、修复和保留裁决。
- **可选 Step 4B LLM 重构**：当规则无法补齐定量效应时，可启用 LLM 作为“建议者”，但所有建议必须再经过规则验证。
- **可观测性**：每个文档有 `pipeline.log`、`run_state.json`；每次 Codex 调用保存 prompt/schema/stdout/stderr/raw/parsed/status。
- **并行支持**：支持文档级并行、边级并行、全局 `codex exec` 并发上限，以及动态 edge-budget 调度工具。

## 核心流程

```text
OCR .md / .txt
   |
   v
Step 0: 文献类型分类
   -> review / interventional / causal / mechanistic / associational
   -> review 直接跳过，输出空 edges.json
   |
   v
Step 1: OCR-only 边枚举
   -> 高召回枚举论文中可能有研究意义的 X -> Y 统计关系
   -> 只读 OCR，不查外部，不开 shell，不运行命令
   -> Step 1 固定使用 high reasoning
   |
   v
Step 1.5: 确定性预验证
   -> 数值硬核验
   -> equation_type / model / mu / theta_hat / ci 推导
   -> ratio 类效应做 log 尺度转换
   |
   v
Step 1.6: 研究价值筛选
   -> 从“研究问题是否有意义”出发筛掉重复、低价值、辅助性边
   -> 组间优于组内，充分调整优于粗模型，主分析优于 sensitivity
   -> 综述类文献跳过
   |
   v
Step 2: 每条边独立 MinimalEdge 提取
   -> codex exec + MinimalEdge schema
   -> Step 1.5 的确定性字段强制覆盖
   -> 失败时生成 shell edge
   |
   v
Step 2.5: 预留强模型补值接口
   -> 当前默认关闭，v1 为 no-op
   |
   v
Step 3: 规则化 review
   -> paper_title 一致性
   -> 重复 / 模糊重复
   -> model 与 equation_type 一致性
   -> theta_hat 量级、必填字段、fill-rate
   |
   v
Step 4: 规则化 audit + 自动修复
   -> 数值幻觉检测
   -> reported_effect_value / theta_hat 尺度一致性
   -> CI 包含点估计
   -> p_value 规范化
   -> 低质量边裁决
   |
   v
Step 4B: 可选 LLM 定量重构
   -> 仅在 --enable-step4-llm 时启用
   -> LLM 只提供 proposal
   -> proposal 必须通过 OCR 数字可追溯、尺度、CI、confidence 等规则验证
   |
   v
Final: schema enforcement
   -> 只保留 7 个顶层字段
   -> 写入 edges.json
```

## 项目结构

```text
.
├── batch_run.py                       # 主入口，转发到 src.cli
├── pyproject.toml                     # Python package / 依赖 / console scripts
├── README.md
├── src/
│   ├── cli.py                         # CLI 参数、preflight、batch 调度
│   ├── executors/
│   │   ├── codex_runner.py            # codex exec 封装、artifact、超时、并发 limiter
│   │   └── preflight.py               # codex / 输入目录 / 输出目录检查
│   ├── pipeline/
│   │   ├── orchestrator.py            # Step 0 -> Final 编排
│   │   ├── run_state.py               # run_state.json 实时状态
│   │   ├── doc_logger.py              # 每文档 pipeline.log
│   │   ├── step0_classify.py
│   │   ├── step1_edges.py
│   │   ├── step1_5_prevalidate.py
│   │   ├── step1_6_select.py
│   │   ├── step2_extract.py
│   │   ├── step2_5_reextract.py
│   │   ├── step3_review.py
│   │   ├── step4_audit.py
│   │   ├── step4_llm_reconstruct.py
│   │   ├── quant_reconstruct.py
│   │   └── step17_final.py
│   ├── prompts/
│   │   ├── step0_classify.py
│   │   ├── step1_edges.py
│   │   ├── step2_extract.py
│   │   └── step4_reconstruct.py
│   ├── validation/
│   │   └── models.py                  # Pydantic models / JSON schemas
│   ├── tools/
│   │   └── watch_status.py            # run_state/status 只读监控工具
│   └── evaluation/
│       └── gt_eval.py                 # GT 对照评估工具
├── tools/
│   ├── run_step1_6_only.py            # 只跑 Step 0 -> Step 1.6
│   ├── run_dynamic_edge_budget.py     # 动态 edge-budget 调度
│   ├── stress_codex_concurrency.py    # 短 prompt 并发压力测试
│   └── stress_minimal_edge_concurrency.py
├── tests/                             # pytest 回归测试
└── debug_smoke_tests/                 # 阶段性调试 / smoke 脚本
```

## 环境配置

### 1. 安装 Python

推荐 Python 3.11+。

```powershell
py -3.11 --version
```

### 2. 创建虚拟环境

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 3. 安装依赖

开发模式安装：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

只运行流水线：

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

### 4. 安装并登录 Codex CLI

本项目不需要 OpenAI API key，但需要本机能运行 `codex exec`。

```powershell
codex --version
codex login status
```

如果未登录，请先完成 Codex CLI 登录。

## 输入数据

本项目的输入是已经 OCR 好的文本文件：

```text
input/
├── paper_1.md
├── paper_2.txt
└── ...
```

支持：

- `.md`
- `.txt`
- UTF-8 / UTF-8 with BOM

不支持：

- 直接输入 PDF
- 扫描 PDF OCR
- 自动下载论文

## 基本运行

### 预检

```powershell
.\.venv\Scripts\python.exe -m src.cli .\input -o .\output --preflight-only
```

### 跑完整流程

```powershell
.\.venv\Scripts\python.exe batch_run.py .\input -o .\output --model gpt-5.5 --reasoning-effort xhigh -v
```

等价 console script：

```powershell
.\.venv\Scripts\causal-extract.exe .\input -o .\output --model gpt-5.5 --reasoning-effort xhigh -v
```

### 只跑单篇

```powershell
.\.venv\Scripts\python.exe batch_run.py .\input -o .\output --file "paper_1.md" -v
```

### 只跑前 N 条边

用于快速 smoke test：

```powershell
.\.venv\Scripts\python.exe batch_run.py .\input -o .\output --file "paper_1.md" --max-edges 2 -v
```

### 断点复用

`--resume` 会复用 hash 匹配的阶段产物，避免重复调用 Codex：

```powershell
.\.venv\Scripts\python.exe batch_run.py .\input -o .\output --resume -v
```

## 重要参数

| 参数 | 默认 | 说明 |
|---|---:|---|
| `input_dir` | `input` | OCR `.md/.txt` 输入目录 |
| `-o, --output-dir` | `output` | 输出目录 |
| `--model` | `gpt-5.5` | 传给 `codex exec -m` 的模型名 |
| `--reasoning-effort` | `xhigh` | 默认推理强度 |
| `--codex-timeout` | `600` | 单次 Codex 调用超时秒数 |
| `--resume` | off | 阶段级 hash cache |
| `--file` | none | 只处理某个输入文件 |
| `--max-edges` | none | 只让前 N 条 Step 1.6 选中边进入 Step 2 |
| `--enable-step4-llm` | off | 启用 Step 4B LLM 定量重构 |
| `--enable-step2-5` | off | 预留 Step 2.5 补值接口，当前 v1 no-op |
| `--include-exploratory` | off | Step 1.6 保留 exploratory 边 |
| `--exclude-mechanistic` | off | Step 1.6 删除 mechanistic 边 |
| `--exclude-negative-key-results` | off | Step 1.6 删除关键负结果边 |

### 推理强度规则

主 CLI 的 `--reasoning-effort` 默认是 `xhigh`，但 Step 1 内部固定降为 `high`：

- Step 0：使用 CLI `--reasoning-effort`
- Step 1：固定 `high`
- Step 2：使用 CLI `--reasoning-effort`
- Step 4B：使用 CLI `--reasoning-effort`

这样做是为了降低 Step 1 的 agent 偏航和长尾耗时，同时保留 Step 2 / Step 4B 的强推理能力。

## 并行运行

标准批处理支持三层并发：

```powershell
.\.venv\Scripts\python.exe batch_run.py .\input -o .\output `
  --model gpt-5.5 `
  --reasoning-effort xhigh `
  --doc-workers 2 `
  --edge-workers 50 `
  --max-codex-concurrent 100 `
  -v
```

含义：

- `--doc-workers K`：同时处理 K 篇文档。
- `--edge-workers M`：每篇文档内部 Step 2 / Step 4B 同时跑 M 条边。
- `--max-codex-concurrent N`：全局最多同时存在 N 个 `codex exec`。

总峰值大致是：

```text
min(doc_workers × edge_workers, max_codex_concurrent)
```

如果 `--max-codex-concurrent 0`，则不设置全局上限，不建议压力运行时使用。

### 推荐并发值

本机对 `gpt-5.5 + xhigh + 45KB synthetic OCR prompt + real MinimalEdge schema` 做过压力测试：

| 并发 | 结果 | 建议 |
|---:|---|---|
| 120 | 120/120 通过 | 稳 |
| 140 | 140/140 通过 | 保守推荐 |
| 150 | 150/150 通过 | 激进可用 |
| 155 | 155/155 通过 | 单次通过，接近边界 |
| 158 | 157/158，1 次 rate limit | 不建议 |
| 160 | 出现 timeout / 边界长尾 | 不建议 |

实际论文任务比 synthetic stress 更复杂，建议正式跑时从 `120-140` 开始；如果稳定，再尝试 `150`。

## 动态 edge-budget 调度

当每篇文档的边数差异很大时，推荐使用：

```powershell
.\.venv\Scripts\python.exe tools\run_dynamic_edge_budget.py .\input `
  --output-dir .\output_dynamic `
  --model gpt-5.5 `
  --reasoning-effort xhigh `
  --prep-workers 10 `
  --edge-budget 100 `
  --max-active-docs 10 `
  --schedule-policy largest_fit `
  -v
```

调度逻辑：

1. 所有文档先并行跑到 Step 1.6，得到每篇文档的 selected edge 数量。
2. 下游 Step 2+ 以“整篇文档”为单位进入执行池。
3. 一篇文档占用 `min(selected_edges, edge_budget)` 个 slot。
4. 默认 `largest_fit`：优先放入当前剩余 slot 中能容纳的最大文档，再填洞。
5. 如果剩余 slot 不够新文档进入，则宁愿空闲，等待已有文档释放 slot。

这个工具适合批量压力测试和吞吐优化；标准小批量任务用 `batch_run.py` 即可。

## 输出结构

每篇文档输出目录：

```text
output/
└── paper_1/
    ├── edges.json                       # 最终 7 字段结果
    ├── pipeline.log                     # 文档级日志
    ├── run_state.json                   # 实时状态
    ├── step0_classification.json
    ├── step1_edges.json
    ├── step1_5_prevalidation.json
    ├── step1_6_selection.json
    ├── step2_edges.json
    ├── step3_review.json
    ├── step4_audit.json
    └── artifacts/
        ├── step0/
        ├── step1/
        ├── step2/
        └── step4_reconstruct/
```

每次 `codex exec` 调用会保存：

```text
prompt.txt
schema.json
command_attemptN.json
stdout_attemptN.log
stderr_attemptN.log
status_attemptN.json
raw_output_attemptN.txt
parsed_output_attemptN.json
```

## 实时监控

查看某篇文档的当前运行状态：

```powershell
.\.venv\Scripts\python.exe -m src.tools.watch_status .\output\paper_1 --follow
```

或：

```powershell
.\.venv\Scripts\causal-watch.exe .\output\paper_1 --follow
```

可以看到：

- 当前 stage
- Step 2 当前 edge
- 已完成 edge 数
- 当前 Codex 调用 pid
- stdout/stderr 字节数
- 多久没有输出变化
- 超时 / error 状态

## 测试

运行全部回归测试：

```powershell
.\.venv\Scripts\python.exe -m pytest
```

阶段性 smoke test 位于：

```text
debug_smoke_tests/
```

运行本地阶段 smoke：

```powershell
.\debug_smoke_tests\run_local_stage_smokes.ps1
```

运行 Codex executor smoke：

```powershell
.\.venv\Scripts\python.exe .\debug_smoke_tests\codex_runner_smoke.py
```

## 压力测试工具

短 prompt 并发测试：

```powershell
.\.venv\Scripts\python.exe tools\stress_codex_concurrency.py `
  --output-dir .\stress_short `
  --concurrent 120 `
  --total 120 `
  --model gpt-5.5 `
  --reasoning-effort xhigh
```

更接近真实环境的 MinimalEdge 仿真测试：

```powershell
.\.venv\Scripts\python.exe tools\stress_minimal_edge_concurrency.py `
  --output-dir .\stress_minimal_edge_140 `
  --concurrent 140 `
  --total 140 `
  --prompt-chars 45000 `
  --model gpt-5.5 `
  --reasoning-effort xhigh `
  --timeout 240 `
  --max-retries 1 `
  -v
```

## GT 评估

`tests/fixtures/gt_manifest.json` 保存了测试样本映射。GT 不会注入 prompt，不参与 few-shot；它只用于离线评估和人工对照。

如果需要运行 GT diff：

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.gt_eval --help
```

## 设计边界

当前版本明确不做：

- PDF OCR
- 外部文献检索
- HPP mapping
- API key 后端
- 自动修复所有错误字段
- 把 GT 当训练样本注入 prompt

当前版本重点做：

- 从 OCR 全文抽取精简因果边
- 尽量保留高召回 Step 1
- 用 Step 1.6 控制重复和低价值边
- 用 Step 3 / Step 4 做规则化验证和审计
- 用 Codex CLI 替代 API 调用

## 常见问题

### 为什么 Step 3 / Step 4 默认不用 LLM？

Step 3 / Step 4 默认是规则化审查。原因是这些检查大多是确定性的，例如 CI 是否包住点估计、ratio 是否需要 log、reported_effect_value 与 theta_hat 是否尺度一致。规则更便宜、更稳定，也更容易复现。

如果规则补不齐定量信息，可以打开：

```powershell
--enable-step4-llm
```

这会启用 Step 4B，让 LLM 尝试提出重构方案。但 LLM 不能直接决定保留或修改，所有 proposal 必须通过规则验证。

### 只有 theta_hat 没有 CI 怎么处理？

当前策略：

- `theta_hat == null`：缺乏定量核心，通常会被 Step 4 丢弃。
- `theta_hat != null` 且 `ci == [null, null]`：保留但降级为 `grade = C`。
- `theta_hat != null` 且 CI 完整：正常边。

### reported_p / p_value 怎么处理？

如果论文直接报告数值 P 值，则填入该数值。如果论文只说明显著但没有数值，例如 “significant after Bonferroni correction”，则按项目规则填 `0.001`。如果没有数值也没有显著性描述，则填 `null`。

### 为什么不直接把所有 Step 1 边都送入 Step 2？

Step 1 是高召回阶段，会枚举很多统计表达。直接全送 Step 2 会导致大量重复、低价值、组内变化、粗模型、sensitivity 结果消耗模型调用。Step 1.6 的职责就是保留“对论文研究问题有意义”的边，同时减少重复。
