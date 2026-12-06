# 科研问题账本与竞争实验搜索

本功能接入 Simjecture v0.8.0 的 minimal 工作流，通过原有 Worker 建立问题、比较竞争机制并选择实验。默认关闭；没有新增常驻 Agent、训练任务或额外模型调用。原始假设、算力权限、Director 权限/审查间隔、Reviewer 验收规则和研究完成条件继续由原有系统管理。

## 配置与启动

配置文件示例：

```json
{
  "mode": "active",
  "ledger": true,
  "search": true,
  "weights": {"D": 0.35, "I": 0.30, "U": 0.20, "F": 0.15},
  "tie_tolerance": 0.03,
  "max_cost": null,
  "cost_unit": "USD"
}
```

| 设置 | 行为 |
| --- | --- |
| `off`，默认 | 不建立新增状态，不改变原有科研提示词、实验身份、预算或验收流程 |
| `shadow` | 操作者通过 API 提交隔离的决策评估；不向 Worker/Director 注入指令或记录，不写基线 notebook，不建立基线执行计划 |
| `active` | 将有界问题摘要和推荐放入 Worker/Director 上下文，启用实验计划关联与回执记录 |
| `ledger` | 是否启用 Scientific Issue Ledger |
| `search` | 是否启用 Discriminative Experiment Search；单独启用时使用原有 `question` note 作为目标 |
| `weights` | D/I/U/F 权重，有限、非负、合计为 1；属于项目初始启发式配置 |
| `tie_tolerance` | 与组内最高分相差不超过此值时，优先时间成本更低的合格方案，再比较显式资源费用和候选 ID |
| `max_cost` | 单个候选方案的显式费用上限，不授予新的计算权限；不进行隐式货币换算 |

`estimated_cost`、时间和存储估计由研究者提供；缺失值必须有原因。未知成本不按零计，方案需要先做有界的计时/方法验证或补充信息。实际执行仍需通过原有资源、方法和预算检查。

直接从本源码目录启动时，使用本地源码路径：

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -m conjecture_solver.study \
  --campaign /tmp/my-scientific-study \
  --hypothesis-file hypothesis.txt \
  --instructions-file instructions.txt \
  --backend codex --model "替换为实际已配置的GPT型号" \
  --judge-model "替换为相同对照使用的GPT型号" \
  --capabilities none --wall-seconds 600 \
  --scientific-taste-config development/harness/fixtures/scientific_taste/configs/D-both.json
```

这个启动命令会调用所配置的模型；本次开发没有执行该命令。正式研究应采用原有经过配置的执行后端和工具权限。仅下面的无模型演示显式使用 `process-cooperative`。

Python 入口：

```python
from conjecture_solver.research_service import ResearchService, Lab

service = ResearchService.create(
    "/tmp/new-study", "原始科学假设",
    scientific_taste={"mode": "active", "ledger": True, "search": True},
)
lab = Lab(service.root)
```

在本地 Workspace 的左侧齿轮「设置 → 科研决策辅助」中保存整体模式、账本与实验搜索的选择，以及各扩展模块的模式。工作区首次使用时默认为 off。通过 Workspace 新建或续研时，服务端在启动时读取当前工作区偏好并将其写入 `NativeStudyRequest`；独立 Monitor 的新研究使用个人工作区的偏好。托管公共工作区继续使用其受限的模板启动流程。

配置作为研究启动合同保存，不能在同一研究中切换模式。断点恢复会继承原有配置；同一目录指定不同配置会被拒绝。旧研究没有配置字段时按 off 处理。

## 调用接口

原生 Worker、宿主 Python `Lab`、生成的 `research/lab.py` 和服务 CLI 共享同一 JSON 接口：

```python
lab.taste("schema")  # 所有写入模型的 JSON Schema、评分量表和读操作
state = lab.taste("state", payload={"limit": 20, "offset": 0})
lab.taste("get", payload={"kind": "issues", "id": "issue_core"})
lab.taste("sync")    # 同步完成的实验、方法审查与科学审查；重复同步不增加版本
```

`get.kind` 支持 `issues`、`mechanisms`、`searches`、`feedback`。`state` 返回分页账本、机制和候选排序；`get` 读取完整记录。所有写操作都支持稳定的 `key` 和可选的 `expected_revision`：

```python
lab.taste("issue", payload={
    "issue": {
        "issue_id": "issue_core", "question": "哪个物理机制解释观测到的衰减？",
        "claim_id": "root", "priority": "P0", "status": "open",
        "evidence_gap": "尚无能区分竞争解释的受控实验",
        "resolution_criteria": ["完成受控判别实验，并取得适用的独立科学审查依据"],
        "dependencies": []
    },
    "reason": "初始科研检查点"
}, key="initial-core", expected_revision=state["revision"])
```

相同 key/内容重试会返回原回执，不重复变更；相同 key 用于不同内容会拒绝。新科学变更使用新 key。省略 key 时按操作和完整内容生成稳定请求身份。历史回执可能已经过期，重新使用建议前应通过 `get` 检查 `current`。

### 问题账本

每个问题记录 question、claim_id、priority、status、related_hypotheses、evidence_refs、evidence_gap、resolution_criteria、dependencies、candidate_plans、review_refs 和 revision_history。初次登记和更新使用相同的 `issue` 操作，更新时提供完整问题字段；`get` 结果中的 `revision_history` 是宿主字段，提交更新前移除它。

P0 表示核心答案的阻塞问题，P1 表示机制理解/证据/边界，P2 表示可选扩展。`ready` 按 P0/P1/P2 排序，并要求全部依赖已经 resolved；blocked/resolved 不进入待选队列。检查整个依赖图，拒绝不存在、自依赖和循环引用。

状态可为 open、partial、provisional、resolved、blocked。不能删除问题、降低优先级、改变原问题/claim，或删减已有解决条件、依赖及证据。可增加更严格的条件，或另建有明确关系的新问题。解析器严格拒绝多余字段和非法类型。

resolved 必须引用同一 claim 的独立 approved 科学审查，其实验覆盖该问题登记的证据；宿主重新验证原有证据与方法资格，并要求问题依赖已解决。Worker 的一句“已解决”、成功退出码和方法审查 continue 均不能关闭问题。审查与具体问题条件的语义对应仍须研究者/独立评价者核查，宿主只验证结构、范围关联和已有证据门槛。后续出现冲突反馈或独立审查证据缺口时可重新打开，保留全部历史；已解决前置问题重新打开后，其已解决的依赖结论转为 provisional。账本状态不参与原有研究完成判定。

### 竞争机制与实验搜索

`mechanism` 登记有物理意义的解释、适用条件、可观测预测、共存关系、未知解释可能性及证据。状态区分 untested、consistent、conflicting、indistinguishable、excluded。解释与原始预测不能换用相同 ID 偷改；新解释使用新 ID。支持多个机制共同起作用，不要求虚构互斥机制。excluded 还需将机制绑定到实际 claim，并引用针对该 claim 的独立 falsified 审查。

`search` 登记 2—4 个有实质区别的候选；确实只有一个合理方案时，填写 `single_candidate_reason`。触发类型：initial、mechanisms、anomaly、routes、expensive、review_gap、replan。日常读取、编辑和必要低成本调试无需搜索。

每个候选包含目标、操作/差异、可执行计划、判别预测矩阵、必要数值/物理控制、预期新证据、按结果分支的下一步、时间/资源/费用/存储估计、依赖和更便宜替代方案。各机制的预测必须包含 observable、expected、conditions、numerical_controls、discriminator；未知预测用 null 与 unknown_reason。定量预测可填写用于 `lab.compare()` 的 metric 名及 lower/upper。不得把未知物理量补成虚构精确值。

控制安排必须显式存在，但其科学充分性不能仅凭字段齐全证明。代码检查工具/输入身份、方法资格、依赖、输出路径、资源能力、费用/时间/存储上限和重复执行。方法尚未合格的科学证据方案会被排除；可以另列 exploration 方法验证实验。必要控制是否实际完成，仍通过真实输出与独立审查判断。

通过硬检查后：

\[
S(e)=0.35D+0.30I+0.20U+0.15F.
\]

D 是机制判别，I 是核心重要性，U 是预期知识增量，F 是可行性/成熟度。每项 0—1，必须说明理由和相关实验引用；未知分数保持 null，方案不进行伪精确排序。统一量表由 `schema.rubric` 返回。这不是严格贝叶斯信息增益，也不是任何参考论文的固定权重算法。

已完成的同命令/输入实验默认作为重复过滤；有科学价值的重复测量可以填写 `replication_reason`。排序保留全部候选、评分理由、硬检查结果、推荐、实际选择与未选择原因。外部状态、输入、审查、问题版本或预算变化会使推荐过期；自然流逝的剩余时间不足时也不会显示为当前有效建议。

完整可执行对象见 [无模型示例](../../development/harness/fixtures/scientific_taste/demo.py)，其 `issue()`、`mechanisms()`、`candidate()` 函数可以作为输入结构参考。

```python
choice = lab.taste("select", payload={
    "search": "search_decay", "reason": "选择能区分波数依赖的方案"
})
experiment = lab.run(**choice["run_arguments"])
# 实验回执完成后：
lab.taste("feedback", payload={
    "search": "search_decay", "experiment": experiment["id"],
    "metrics": {"amplitude": ["result.json", "amplitude"]},
    "interpretation": "实测值与预登记范围一致或冲突；仍需独立科学判断"
})
```

select 在 active 下建立原有 next_test note，`run_arguments` 包含其 plan ID；执行仍由原来的 `lab.run()` 完成。回执附带推荐/实际选择、提交时有效性及命令匹配信息。若实际更改命令、stage 或 method，feedback 必须说明 deviation_reason，不能借用原实验预测作科学更新。实际资源成本来自回执；没有测量的 CPU/GPU 时间及金额保持未知。

feedback 使用 `lab.compare()` 的哈希核验结果做已登记数值范围比较，只能产生“与预测一致/存在冲突”的未独立审查解释。定性或缺失预测不自动判定。若新结果与该问题的既有结论冲突，可在 feedback 中填写 `issue_conflict` 说明，宿主在核验真实证据后重新打开问题；竞争解释的预测落空本身不自动等同于核心结论被反驳。失败、超时、缺失指标、探索性输出或未合格方法均不能证伪物理机制。未执行候选的实际结果保持未知，不从被选方案的成功推断其余候选更差。

shadow 模式由操作者或离线评估程序提交相同结构，不自动发起第二次 GPT 调用。其 select 不写 notebook；匹配后来真实执行的命令可以记录 observational_shadow_match，但不会把这种巧合计作建议采纳或因果效果。影子记录不改变基线提示词、Director 状态签名及进展统计。需要自动 GPT 影子评估的后续实验，应另行隔离、授权并计费；当前实现没有这一调用路径。

## 保存、恢复与回退

新增记录位于研究根目录：

```text
research.json                         冻结的 scientific_taste 配置
scientific_taste/versions/             追加的完整版本及前版本身份
notebook/note_*.json                   仅 active 选择时创建的原有 next_test
experiments/exp_*.json                 原有执行回执，active 可带决策关联信息
taste_errors/*.json                    新模块错误与 original_workflow 回退原因
research_brief.json                    active 有界科学问题/候选摘要
```

所有变更复用 `lock()`、`put()` 和 `fingerprint()`，一次版本提交包含问题、机制、选择及请求去重记录。没有就地覆盖已登记的预测。新进程从最新有效版本恢复；版本身份校验失败时不静默伪造空账本。额外生成的孤立 next_test（如写入中断）仍只是原有未执行笔记，不会被当作实验或科学接受。

Worker/Director 只看少量高优先级未解决问题与最近候选，完整历史用 get 检索。Director 增量索引包含 active 版本签名，避免新问题变更被漏掉；没有新增每实验一次的 Director 调用。active 的新 continuation 可携带有界的父研究历史摘要；父 ID 仍属于父研究，不继承验收或新研究有效建议。

自动 checkpoint、上下文生成或可选记录损坏会记录错误并回到原来的科研流程。单个非法 API 请求被拒绝，原有 lab.run/review 仍可使用。新功能可在下一个独立研究选择 A/off 回退；同一研究不修改冻结的对照条件。不要删除损坏版本以伪造“无历史”恢复。

当前实现为低成本研究/试点采用完整版本快照；长研究的全历史索引和输入哈希有额外 I/O，版本总大小也会增长。还没有做大规模长期运行性能验证，且这些辅助记录不计入原有仿真产物额度。正式大规模对照应同时监测磁盘与附加推理开销。

## 无模型、低成本演示

在源码目录、已安装项目及 dev 依赖的环境执行：

```bash
PYTHONPATH=src python3 development/harness/fixtures/scientific_taste/demo.py --output /tmp/scientific-taste-demo-new
PYTHONPATH=src python3 -m conjecture_solver.research_taste_evaluation \
  --root /tmp/scientific-taste-demo-new --output /tmp/scientific-taste-metrics-new.json
```

输出目录必须是新的。演示用周期热方程的显式有限差分演化，比较扩散与按 k=1 标定的均匀阻尼预测；运行 n=64/128 的控制计算，检查细化差异与均值守恒。默认不会伪装一次独立科学验收，问题保持 partial。`--mock-review` 只用于演示/测试原有宿主审查协议，并在 verdict 和摘要中明确标记 MOCK REVIEW，不是实际科学评价。

本次真实演示留存在源码的 `development/harness/demo/demo_summary.json`：细网格振幅约 0.7258926387，粗细网格差 0.0007743815，均值残差约 2.33×10⁻¹⁸；没有 GPT API 调用。这个已知模型算例验证闭环与数值读取，不能证明新 Harness 已提高真实科研水平。

## 评价与 A—D 对照

预置配置在源码的 `development/harness/fixtures/scientific_taste/configs/`：A-baseline、B-ledger、C-search、D-both，另有 shadow。真实对照必须固定 GPT 版本/后端、原始任务、指令、工具环境、执行资源、预算及独立 Reviewer 标准。模式配置不自动启动任何真实对照任务。

评价入口 `python3 -m conjecture_solver.research_taste_evaluation` 从回执及独立标注生成 JSON。原始标注可以是实验标注列表，或：

```json
{
  "experiments": [{
    "experiment": "exp_实际ID", "evaluator": "独立评价者标识",
    "authority": "independent_human", "rationale": "实际检查内容和依据",
    "review_refs": [], "effective_discrimination": true,
    "effective_counterexample": false, "necessary_controls_covered": true,
    "invalid": false, "redundant": false
  }],
  "core_issues": [{
    "issue_id": "fixed_core_1", "claim_id": "root",
    "criterion": "原始任务中固定的核心条件", "evaluator": "独立评价者标识",
    "authority": "independent_human", "resolved": false,
    "evidence_refs": [], "review_refs": []
  }]
}
```

以上 ID 是占位符，须替换为实际回执。用 `--annotations independent.json` 加载。独立标注不会反向修改 Worker 账本。明确标记 authority 是来源声明，不是身份认证；调用者需要确保评价者确实独立。core_issues 用同一份原始问题划分，使 A/C 没有账本时也能公平评价；resolved=true 还必须提供适用的独立 approved 审查及证据。

| 指标 | 分子与分母 | 来源和未知处理 |
| --- | --- | --- |
| 独立科学审查通过率 | approved / resolved 科学 claim review 数 | 原有 reviews；queued 单列 unknown；这不是按研究数计算的成功率 |
| 核心问题解决率 | resolved / 明确评价的核心问题 | 优先用固定独立 core_issues；否则为所有登记 P0，blocked 也算未解决；无账本时 null，不补零 |
| 明确竞争预测实验比例 | 有不同实验前预测的终结实验 / 全部终结实验 | 同时识别原有 next_test alternatives 和精确绑定的新矩阵，避免让 A 组因缺少新字段被机械判零 |
| 有效判别实验比例 | 被独立标注为有效判别 / 有该独立判断的终结实验 | 未标注数量单列 unknown |
| 有效反例发现率 | 独立确认有效反例 / 有该判断的终结实验 | 不从 GPT 分数或数值失败推断 |
| 必要数值控制覆盖率 | 独立确认控制充分 / 已独立评价控制的终结实验 | 字段安排齐全不等于控制实际有效 |
| 无效、冗余实验比例 | 独立标注为无效或冗余 / 对应已评价终结实验 | 两种比例分别报告；有意义的复测不自动判冗余 |
| 仿真实际成本 | 已报告实验 wall_seconds 求和 | 未报告实验计数单列；不是 CPU/GPU 小时或金额，无法测量则 null |
| GPT 调用与 Token | 可观测 provider 请求次数、已有线程去重计数 | 原有 provider 记录及 supervisor usage_by_thread；native 内部调用数不可观测时标 unknown，累计 Token 不按重试线程重复相加 |
| GPT 请求耗时 | 已报告 provider-request seconds 求和 | 未完成或未报告请求单列；native 内部请求耗时未知 |
| 研究总耗时 | 终态 supervisor 的结束/更新时间减 started_at | 活跃研究或缺失时间戳为 null |
| 建议采纳率 | 提交时有效且实际匹配推荐的决策 / 已有实际反馈的 active 选择 | 未执行/无反馈单列 unknown，shadow 观察匹配不算采纳；逐条保留偏离原因 |

所有比例保留 numerator、denominator、unknown、source，空分母返回 null。独立有效性指标不使用 D/I/U/F。新增提示词复用原有 Worker/Director 调用，因此 dedicated calls=0；每次研究的额外嵌入推理 Token 无法从单次 trace 精确剥离，应在配对 A—D 研究中测量总开销差异。演示中未执行真实 GPT 对照，不报告能力提升结论。

## 参考与本项目取舍

- Platt, *Strong Inference*, Science 146, 347–353 (1964)，[DOI](https://doi.org/10.1126/science.146.3642.347)：借鉴竞争解释、事前预测及判别实验闭环。
- Kunz & Rittel, *Issues as Elements of Information Systems* (1970)，[原始报告](https://escholarship.org/uc/item/5cj786v8)：借鉴以问题为中心的组织方式。
- Yamada et al., *The AI Scientist-v2: Workshop-Level Automated Scientific Discovery via Agentic Tree Search*，[论文](https://arxiv.org/abs/2504.08066)：借鉴候选实验探索与选择思想；本项目没有复制其完整树搜索或增加 experiment manager agent。

两个模块及四项评分是针对当前 minimal Harness 的工程化实现；不宣称复现了上述论文的完整算法。
