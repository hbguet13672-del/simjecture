# 科学执行架构与方法接入

本文件描述改进引擎的当前执行路径。建议模型与 Harness 是两个独立部分：强 Worker
负责判断及执行，Qwen3.5-9B step16 提供建议，强模型审议后才可采用。原有 Director、
命题 Reviewer、报告 Reviewer 的科学权限继续保留。

## 源码边界

原先16个扩展模块整合为7个有明确职责的文件；没有保留旧模块的空壳或转发文件。

| 文件（均在 `src/conjecture_solver/`） | 职责 | 原模块 |
|---|---|---|
| `scientific_contracts.py` | 问题、竞争机制、实验组合、宏观目标、原始观测和局部知识协议 | research_issues、research_experiment_search、harness_protocol、harness_science及共享目标协议 |
| `scientific_exploration.py` | 同一棵宏观问题/实验树、MCTS建议、选择、计划、证据回传和综合 | goal_exploration、autonomous_exploration |
| `scientific_workflow.py` | 强Worker的结构决策与原生工具适配；按事件调用其他方法 | harness_workflow |
| `scientific_ideas.py` | SciMON文献灵感/新颖性迭代、保留构想的实现修复、OED、独立构想 | harness_ideas、harness_ideation |
| `scientific_cognition.py` | 科学/工程进展、停滞、战略比较、ACE与上下文可见性 | harness_progress、harness_context |
| `scientific_memory.py` | ExpeL经验、条件化激活、价值反馈、既有评测协议及回流 | harness_evaluation、harness_memory、harness_harvest |
| `scientific_state.py` | 事务日志、active/shadow状态、模块分派与独立的工程维护记录 | research_harness、research_maintenance |

`research_taste.py`保留为旧问题账本及实验搜索接口的适配器，不再拥有另一套探索调度权。
`local_advisor.py`及`advisor_context.py`单独负责9B咨询、上下文与强模型审议。
`ResearchService`、`Lab`、实验准入、隔离执行、数值控制、反例、命题/报告独立审查继续复用
Simjecture原有执行层。这里的文件整合和事件调度是工程重构，不作为科研方法创新。

## 一条执行路径

```text
原问题与预算 → 宏观分解/原始可观测量 → 提出实验
                ↓
重要方法选择：prepare → 比较2—4个实质不同的方案
新科学构想：prepare(novelty=true) → SciMON检索、比较、迭代
                ↓
Worker选取可执行方案 → select冻结计划 → 原有执行器run
                ↓
真实回执/测量 → 批次反思与经验更新 → 原有独立科学审查
                ↓
继续同计划控制 / 新的判别实验 / 战略重审与宏观重分解
```

MCTS提供建议，强Worker可说明理由选择其他合规方向。初始广度用于排序，不再使
一个已可执行的关键实验等待所有子问题都被访问。范围、预算、不可变计划、证据真实性
和原有科学审查仍由宿主执行。不能用廉价代理量冒充原目标的直接检验。

原生工具的调用时点：

| 工作事件 | 调用及行为 |
|---|---|
| 原生文献搜索 | 实际搜索回执增量登记到SciMON；它是来源元数据 |
| 阅读原文 | 来源进入待提取队列；`scientific_record('sources', {})`默认增量提取一页，`max_pages:null`处理完整队列 |
| 重要机制/方法选择 | `research_direction('prepare', {'direction':ID,'novelty':false})`生成并保存2—4候选 |
| 新科研构想 | 上述prepare设`novelty=true`，执行完整SciMON灵感和新颖性迭代 |
| 已就绪的判别实验 | 直接select/run；不附带文献提取、模型反思、战略比较或候选重生成 |
| 同一设计的网格/时间步/零源控制 | 沿用同一不可变计划，完成声明的控制批次 |
| 新测量完成 | 确定性测量、预测及进展状态沿真实回执回流；原始结果可追溯 |
| 一个有意义的实验批次完成 | `scientific_record('settle', {})`做结果反思、ACE局部更新及ExpeL经验；正常Worker回合结束也增量settle |
| 反例或局部实现缺陷 | settle冻结科学核心并调用实现修复搜索，存活方案回到同一棵树等待验证 |
| 新证据改变方向价值/停滞 | `scientific_record('strategy', {})`比较深化、换方法、重构问题、换方向，再交原有Director |
| 独立构想探索 | 原有request_help/independent_scientific_ideas准备来源；Director分配完整与隔离视图，恢复完整证据后审议 |
| 独立审查到达/条件改变 | 增量刷新知识权限、ExpeL经验和可重新激活的历史构想 |

选择不再自动串行执行全文提取、候选生成、反思和战略比较。昂贵方法保留完整实现及
明确触发入口，按科研事件调用；off/shadow/active、冻结配置和原始引擎继续可用。
已完成的候选生成按科学设计、宏观版本、实际证据及来源身份保存，不因倒计时变化而
重新付费。宏观假设与账本机制只接受宿主生成的精确身份映射。

候选的`hypothesis_ids`保留其主检验对象；预测矩阵可以包含同一冻结子问题内的其他
竞争假设。跨子问题或未登记的机制仍被拒绝。复制的宿主状态、探索树和笔记属于派生
上下文，不作为新文献提取，也不因其中的剩余时间变化重算已生成的候选。

## 原问题、输入与知识权限

`decompose.target_observables`登记原问题的物理量、单位和操作性定义。新方向声明：

- `direct`：实际测量登记的目标量与单位；
- `constraint`：给出能区分竞争决策的条件检验；
- `prerequisite`/`numerical_control`：说明`bridge_test`，指出下一步如何回到原目标检验。

例如弓激波脱体距离必须联系障碍物几何；无障碍物的波传播计算可作为先决条件或条件
约束，但不能标为脱体距离的直接对比。已有研究缺失这些字段时仍可读取，不事后伪造
前瞻登记。重新分解保留已登记目标及历史回执。

`scientific_record('schema', {})`提供来源和知识协议。原始观测需要来源、逐字引文、
位置、数值/单位、条件和不确定度。解释、方案偏好和历史报告不进入盲分支的原始观测。
原文分段提取、逐段保存进度；下载目录不会自动成为每次实验的前置任务。独立构想前
仍能准备完整科学输入，未提取范围保留在队列中。

知识分为实际观测、主Worker提出的暂定贡献、原有独立审查支持的局部知识。报告被
接受不自动升级每条贡献；必须有明确的审查身份和适用范围。来源/结果发生变化会
撤回依赖它的知识和经验权限。重复登记同一认识不会新增科学进展。

OED只在有可信机制预测分布时启用。`predictive_designs.json`需要实际模型校准来源或
明确解析模型、参数先验、观测噪声、边缘化方式及适用域，并遵循Rank/Design协议。
实现保留离散互信息或连续自适应积分；启发式分数、单值仿真与模型投票不冒充概率分布。
战略比较支持有界概率单纯形上的期望收益上下界；其主观预测仍不是校准的置信度。

## 上下文与文件生命周期

ACE阶段投影保留原目标、范围、最新干预、实际测量、活动方向、冻结设计、当前实际任务、
未执行计划和工作文件清单，以及至少八组完整的最近工具调用/结果；128 KB为软目标，
不截断尚在完成的操作。较早消息按精确内容寻址保存一次，索引用引用共享它们，避免
每轮再次复制整个不断增长的历史前缀。历史会话读取不会重新登记为盲分支的原始观测；
原始观测继续引用真正来源或实验回执。独立审查保留完整证据权限。

`workspace_protocol.py`集中处理上下文归档。研究终止后将hash命名的context-pages
无损压入`tool_logs/context-cache.sqlite3`，每条写入、提交及字节核验后才删除散文件。
`read_file`及9B归档读取器可按原路径恢复。压缩不修改实验输入、输出、程序或报告，
恢复失败保持可见。活动研究和外部证据不参与这项清理。

原有session、journal和实验回执各自保留其恢复/证据职责；本次只清理可重建缓存和
冗余上下文存储。工程维护仍单独归档，不记成人工科学干预。恢复时归档维护前的工具历史，以当前任务和
真实服务记录继续执行，防止旧错误再次表现为刚刚发生的失败。

执行器从已有事件统计重复读取，包括terminal里改变行号的同一源文件读取；编译、运行及
文件重定向不当作只读循环。没有活动计算、超过既定Director检查间隔且至少八次
重复读取、没有文件编辑或实验执行时，结束当前Worker回合并等待Director作出恢复决策。
活动数值作业不因这项检查被中断。该机制属于执行故障恢复，不计科学进展，也不替代
证据驱动的科学停滞检测。Director去除上下文版本等簿记变化引起的重复审议，真实计划、
证据及执行故障仍可触发审议。

战略比较的输出schema动态列出当前已登记的问题身份；P0/P1/P2是优先级，不能作为
问题ID。无效引用在结构结果进入缓存前被拒绝，不能反复重用同一无效比较。

## 方法来源及边界

本次重构保留最初①—⑰的实现；⑱的科研贡献评测不是工程回归的替代品。

- SciMON（ACL 2024），§3.1–3.3：类型化关系、语义/used-for/引用检索、top-20与
  0.6相似度规则、retrieve–compare–update。来源约束的强模型抽取替代独立IE组件，
  编码器、检索和迭代保留。https://aclanthology.org/2024.acl-long.18/
- Strong Inference（Platt，1964）：竞争假设、关键实验及剩余假设继续分叉。
  https://doi.org/10.1126/science.146.3642.347
- AI Scientist-v2，§3.2：实验议程和树搜索；2—4候选及价值评分为工程适配。
  https://arxiv.org/abs/2504.08066
- Hainy等（2022），§2：模型判别的后验熵/互信息；这里实现已知预测分布分支，
  不声称复现难解似然的分类估计器。https://doi.org/10.1007/s11222-022-10078-2
- ACE（ICLR 2026），§3：Generator/Reflector/Curator、增量delta、grow-and-refine。
  https://arxiv.org/abs/2510.04618
- ExpeL（AAAI 2024），§4：同任务成功/失败对比、跨任务提炼、规则更新及经验召回。
  https://doi.org/10.1609/aaai.v38i17.29936
- IBIS：问题中心化组织适配。https://escholarship.org/uc/item/5cj786v8

构想保持修复、证据机会成本触发、四路战略、选择性可见性、价值反馈和条件激活属于
本项目设计，不能仅凭实现宣称首创。目标量绑定和显式决策时点属于本次工程调整。
科学效果仍需独立对照，文件整合、测试通过和报告通过都不证明科研增益。

## 验证

`tests/test_harness_workflow.py`覆盖完整方法调用及真实本地计算；
`tests/test_goal_harness_integration.py`覆盖同一树/账本/计划/回执；
`tests/test_goal_exploration.py`覆盖目标量、调度及预算；
`tests/test_workspace_protocol.py`覆盖精确历史共享及无损压缩恢复。
原始引擎、服务、报告审查、9B上下文和浏览器回归保留。独立判词采用显式测试替身，
不将脚本化判词称为自主发现能力验证。
