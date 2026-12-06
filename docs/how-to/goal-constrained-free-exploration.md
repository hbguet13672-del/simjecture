# 给定问题下的自由探索（改进版）

新研究默认采用 `science_first` 工作流：由智能体决定是否宏观分解，并选择宏观探索树或简要探索图。宏观树保留 X-pinch 式层次与证据关联；简图按研究问题和动作归纳步骤。用户可在研究准备页或探索图旁选择自动判断、宏观探索树、简要探索图，手动选择会保存并优先于智能体判断。规划记录不作为运行普通计算的前置门槛。接口及示例见[研究 API](research-service.md)。

以下说明保留 `reviewed` 工作流和已有长程研究的宏观调度协议；其中必须登记的计划、MCTS 分数与综合字段不作为新默认工作流的统一要求。

自由探索是对 Simjecture 原有科研执行架构的上层改进。研究者在启动前给定原始问题、允许的假设范围、排除项与资源预算，之后由 AI 自主执行：

> 宏观分解 → 广度验证 → 科学价值筛选 → 深度探索 → 动态重分解 → 独立综合审查。

一个研究分支继续使用原有仿真工具、预登记实验计划、实验执行回执、反例检验、最小假设修复、数值可靠性验证和独立命题审查。新调度器没有把这些机制改成模型自评。研究者可以主动停止或提交新约束，但研究闭环不以研究者中途选择方向为前提。

## 与六项要求的对应

| 要求 | 实现 |
| --- | --- |
| ① 复用 Simjecture | `ResearchService`、`Lab`、原生不可变实验计划、commit/review、数值控制和报告审查继续执行每个分支。 |
| ② 宏观问题优先分解 | 启动阶段必须先登记宏观子问题、目标贡献、候选假设、反证条件和结论建立标准，再为叶子子问题设计实验；初始广度作为调度偏好，已就绪的关键实验可继续执行。 |
| ③ MCTS 与渐进扩展 | 从原始问题经宏观子问题到实验方向选择；实验回执作为 rollout，沿冻结路径回传访问次数与价值；每层扩展受渐进扩展和总分支数约束。 |
| ④ 动态重分解 | `decompose` 支持 split、merge、reorganize、supplement、reprioritize；提交完整新宏观树、前后版本关系、分支重新归属和科学依据。旧计划、回执与原搜索路径保留。 |
| ⑤ 反例及跨分支科学价值 | `assess` 记录解释贡献、机制辨识、反例意义、未决问题与后续潜力；可靠性由宿主证据状态确定。`link_evidence` 让一次实测同时更新相关分支的暂定预测状态并暂停重复检验。 |
| ⑥ 独立综合验证 | Director 必须判断原始问题是否已回答。未解决且尚有资源时，回到宏观重分解；资源耗尽时允许交付有依据的局部结果并列出未知项。最终报告还需独立审查。 |

## 文献依据与实现边界

主要参考与对照为 Agarwal 等，**AutoDiscovery: Open-ended Scientific Discovery via Bayesian Surprise**，NeurIPS 2025，[会议正式页面](https://papers.nips.cc/paper_files/paper/2025/hash/23b127521af7ca7a42f5cdb7507be4f2-Abstract-Conference.html)，DOI [10.52202/085713-0847](https://doi.org/10.52202/085713-0847)。正文第 3.1 节公式 (1)–(5) 定义基于布尔采样的 Beta 先验/后验、KL 与信念跨阈值的惊奇度；第 3.2 节 Algorithm 1 和公式 (6) 给出 MCTS、渐进扩展和 UCT 回传。

Yamada 等，**The AI Scientist-v2: Workshop-Level Automated Scientific Discovery via Agentic Tree Search**，[arXiv:2504.08066](https://arxiv.org/abs/2504.08066)，第 3.1–3.2 节提供宏观想法生成、实验进度管理及实验节点树搜索参考。其树搜索包括调试与基于实验表现的 best-first 节点改进；不能直接将其称为本实现的宏观问题重分解。Nature 2026 正式论文题名为 **Towards end-to-end automation of AI research**，DOI [10.1038/s41586-026-10265-5](https://doi.org/10.1038/s41586-026-10265-5)。本次核对了 arXiv 方法正文、NeurIPS 正文与 Nature 元数据；Nature 网站正文受访问限制。

树搜索、分支筛选、UCT、渐进扩展、信念惊奇度都属于已有方法。动态改变宏观分解结构、以跨分支反例改善面向原始问题的整体决策质量，是本版本要通过对照实验研究的候选机制。代码完成、离线闭环通过或一次模型运行成功都不能证明原创性或科研收益。更全面的相关工作查新与科学效果验证仍需要开展。

## 启动

Windows 副本提供 `Start-Free-Exploration.cmd`，双击启动工作区（默认端口 18775）。先在 Linux/WSL 中按安装说明准备本目录的 `.venv`；启动脚本使用该目录内的环境，通过 `PYTHONPATH` 指定本目录 `src`，不依赖个人机器上的固定路径。`Start-Free-Exploration.ps1 -Check` 检查实际加载路径，`-Distro` 可指定 WSL 发行版。工作区数据保存在本副本的 `artifacts`。

合并到主工作目录后，启动脚本也支持直接从 `\\wsl.localhost\Ubuntu\home\lenovo\src\simjecture` 运行；`-Check` 会打印并核对实际加载的源码路径。在主工作目录运行时使用该目录原有的 `artifacts`，不会复制或覆盖独立探索目录的研究数据。主服务已有的8765端口入口也能启动此模式，无需另开一个工作区。

本模式与[科研Harness方法接入](../research/harness-workflow-integration.md)共享同一实验计划和回执。自动候选方案绑定当前宏观子问题、冻结假设和范围，并受渐进扩展约束；MCTS提供排序建议；Worker说明理由后可选择其他满足范围、预算和计划约束的分支。不同子问题可以使用同名假设，账本用独立身份保存它们。宏观树的显示父节点与实验的科学父节点分别保留，避免将界面上的`macro:`节点误当成可执行实验ID。报告的原问题综合判断与局部知识判断在同一次现有评审中完成。

在工作区选择改进版与“给定问题下的自由探索”，填写问题、证据标准、假设范围、排除项、时间、实验数量与分支上限。独立 Director 在此模式下保持启用。新原生 `explore` 研究默认使用本模式；已有旧研究恢复时保留其原启动合同。

CLI 可以提供更完整的冻结配置：

```json
{
  "hypothesis_scope": {
    "transport": "周期边界下的扩散、均匀阻尼及其有限域适用范围"
  },
  "excluded": ["缺少标定数据时的真实装置因果归因"],
  "max_experiments": 24,
  "max_directions": 64,
  "max_decompositions": 8,
  "max_depth": 6,
  "initial_breadth": 2,
  "widening_constant": 2.0,
  "widening_alpha": 0.5,
  "exploration_constant": 1.4142135623730951,
  "reframe_interval": 6,
  "dynamic_redecomposition": true,
  "cross_branch_evidence": true,
  "reward_policy": "scientific_value"
}
```

```bash
python -m conjecture_solver.study \
  --campaign /tmp/free-exploration-study \
  --hypothesis-file question.txt --instructions-file constraints.txt \
  --completion-policy explore --free-exploration-config exploration.json \
  --wall-seconds 3600 --backend codex --model YOUR_MODEL --director
```

仿真工具的启用方式、执行机器、存储额度和报告预留时间沿用原有启动选项。实验数量是**整个研究**的登记上限，失败、诊断与重试生成的新实验也占用预算；对同一不可变请求重试返回原回执，不重复花费。所有实验必须绑定当前选定方向的计划，不能以无计划执行绕过调度器。

声明的 `scope_refs` 必须属于冻结假设范围；跨范围 pivot 被拒绝。自然语言假设是否真正属于物理范围，仍需要执行代理和独立审查理解判断，字符串标签本身不构成科学语义证明。墙钟时间、存储、数量及结构约束由宿主执行。

## 宏观结构与证据流

`lab.explore('schema')` 返回所有操作的严格模式。新增操作使用原有 `Lab`/原生 `research_direction` 工具，不需要另建一套仿真执行服务。

1. `decompose`：先登记至少两个叶子子问题，每项包含 `question`、`goal_contribution`、`scope_refs`、`hypotheses`、`success_criteria` 和优先级，同时以`target_observables`登记原问题的目标物理量、单位及操作性定义。假设包含命题、适用假定和反证条件。
2. `propose`：为每个叶子方向提交初步实验，绑定 `subproblem`、`hypothesis_ids`、`scope_refs`，并沿用原有预测、控制、可观测量、成本和决策后果字段。`contribution_kind`区分直接检验、条件约束、先决条件与数值控制；先决条件需以`bridge_test`说明通往原目标检验的下一步。
3. 重要机制/方法选择先用原生`research_direction("prepare", {"direction":ID,"novelty":false})`比较2—4方案；新科学构想设置`novelty=true`执行SciMON。`select`参考`recommended`，Worker也可说明理由选择其他合规方向。选择记录冻结宏观版本、候选及UCT。就绪实验直接select/run，同一计划的数值控制不重复规划。
4. 实验、观察与独立 `review`：继续使用原来的反例搜索、数值验证和命题审查。可单独预登记每个分支的子命题，避免把多个分支都当成同一个 root 命题审查。
5. `assess`：用真实科学回执或独立审查更新价值估计。模型估计属于调度依据；不会自授“科学支持”。
6. `decompose`：新科学证据、独立反例、周期性检查或综合审查缺口可触发宏观重分解。新版本保存完整子问题树与 lineage；删除/合并旧子问题时必须给旧分支指定新归属。新实验回传路径采用新版本，历史实验保留原路径。

渐进扩展在每个父节点使用 `max(initial_breadth, ceil(k * max(1, N)^alpha))` 的上限。`N` 来自实际终止实验的访问次数；无结果时保留初始广度。已访问节点使用 AutoDiscovery 公式 (6) 的 UCT；尚未访问节点先获得探索机会，再以预估科学价值及成本区分初始选择。真实实验是科学 rollout，未额外加入以模型自拟结果代替实验的模拟过程。

访问量包括失败计算，体现已消耗资源；科学价值只来自当前有效的证据。重复 checkpoint 不重复回传。输出、来源或审查状态失效后会重新计算相应科学奖励，访问历史和先前决策保留。

## 科学价值与跨分支反例

默认评分为可消融、待验证的启发式：

`可靠性 × (0.30×解释贡献 + 0.30×机制辨识 + 0.20×已独立证实反例×反例意义 + 0.10×后续潜力 + 0.10×未决问题量)`。

未决问题量是继续研究的机会，不是“已回答问题”的分数。可靠性目前分为有效科学观测 0.5、具有当前独立命题审查 1.0。没有区分预登记预测的科学观测、也没有独立科学审查时，奖励为零。诊断成功、输出文件生成、程序无报错等工程进展不能单独取得科学奖励。这组权重与可靠性刻度是实现选择，不是已校准的科学价值量表。

共享证据必须具有相同的声明物理语境、假设范围、观测定义、单位、不确定性、预测条件与数值控制；`metric_map` 显式映射可观测量。系统将匹配实测值与目标分支登记的数值预测比较，标记为相容或矛盾。预先登记的可转移证据会暂停目标分支的重复检验；需要复测时提出有理由的后继方向或原有复现实验。事后建立的关联保留为探索性推断，不直接取消预先安排的独立检验。

共享不是复制独立科学结论：其他分支不会增加实验回执、MCTS 访问量或获得独立命题通过。共享发现仍须在适用范围内接受独立审查。证据源失效会撤回所有相关暂定推断。

## 综合审查与终止

Director 的 `goal_assessment` 必须给出是否回答原始问题、综合答案、未决问题、各叶子子问题的审查覆盖和下一次重分解建议。标记已回答，需要每个当前叶子子问题都有属于本问题的有效独立命题审查；覆盖完整只是必要条件，审查者还要判断其是否满足结论标准以及是否存在矛盾。

若没有回答原问题而预算尚未到上限，不能以“没有可选分支”直接结束，独立审查必须要求继续，并使下一阶段回到宏观重分解。实验数量、宏观修订预算、可用分支预算或计算时间达到约定上限时，可保留诚实的局部结果与未决问题。时间到期的报告审查也必须提供原始问题的综合判断。

最终报告通过与科学问题已解决分别显示。报告通过不会把诊断升级为证据，也不会让所有分支自动获得科学支持。

## 对照、消融与验证

保留原版 v0.8.0 的固定研究引擎，作为原版 Simjecture 对照。可在同一自由探索执行器中配置以下受控比较：

| 比较 | 配置 |
| --- | --- |
| 完整改进版 | 默认科学价值、动态重分解、跨分支证据均开启 |
| 去除宏观重分解 | `dynamic_redecomposition=false` |
| 去除跨分支证据 | `cross_branch_evidence=false` |
| AutoDiscovery 惊奇度对照 | `reward_policy="bayesian_surprise"`，宏观重分解与跨分支证据均关闭 |

惊奇度对照按论文公式 (1)–(5) 实现 Beta 更新、KL 及跨 0.5 阈值的二值 reward。输入是实验前冻结的 `belief_prior_samples` 与读结果后提交的等数量 `posterior_samples` 布尔模型采样。系统不会将手写概率当成论文采样过程。这个入口是**在同一给定问题和 Simjecture 执行器上的方法对照**，不是 AutoDiscovery 完整多代理数据发现系统、独立采样 API、语义去重器或其 21 数据集结果的复现。完整论文基线仍须用作者系统固定版本额外运行。

`development/harness/fixtures/free_exploration/` 提供四份预算一致的示例配置，对应完整实现、两项消融和惊奇度评分对照。更换题目时需要同时改写这四份配置的假设域与排除项。

比较时固定原始问题、可用数据、假设域、仿真工具、执行模型、审查模型、时间/调用/实验预算与随机种子，报告多次运行的离散程度。重点指标是独立审查后的原始问题覆盖、可靠机制辨识、有效反例、重复计算量和单位资源科学收益；不能用程序成功率或最终报告被接受率替代科学效果。原版引擎不接受原生自由探索接口，比较其完成度时需保留这个功能差异。

回归验证入口：

```bash
python -m pytest tests/test_goal_exploration.py tests/test_goal_exploration_launch.py \
  tests/test_goal_exploration_browser.py tests/test_autonomous_exploration.py \
  tests/test_exploration_browser.py tests/test_research_director.py \
  tests/test_research_finalization.py tests/test_exploration_worker_tools.py \
  tests/test_research_taste_launch.py tests/test_workflow_versions.py \
  tests/test_artifact_policy_launch.py tests/test_research_service.py tests/test_research_limits.py -q
```

测试包含真实本地扩散数值计算、计划及回执绑定、重分解历史、预算、跨分支证据、证据失效、默认启动、配置恢复和中英文界面。测试中的独立审查判词是显式测试替身，用于验证宿主规则；不能据此声称模型已经自主完成科研或产生科学收益。
