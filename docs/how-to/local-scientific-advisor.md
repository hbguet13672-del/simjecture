# 本地 step16 科研建议模型与长上下文

Qwen3.5-9B step16 四位量化模型负责提供非约束性建议。主模型继续阅读、推导、编写与运行仿真，并通过既有的 `examine_scientific_advice` 接口决定采纳、修正或拒绝。9B 的可用性、输入容量和推理速度不代表科研增益已经成立。

## 启动本机服务

在 Windows PowerShell 中从仓库运行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\local_advisor\start.ps1
```

含模型的完整发布包优先使用解压目录内的 `local-advisor/`，附带 RL16 Q4_K_M
权重、Windows llama.cpp/CUDA 库、便携 Python 和 Linux CPU 运行时。可以直接运行
`Start-Local-Advisor.cmd`。模型权重及运行时也可从本仓库的
[9B 发布页](https://github.com/hbguet13672-del/simjecture/releases/tag/research-20261206-9b)下载。
从仓库直接安装时，使用 `install.sh --with-9b` 在线选装；已有安装可执行
`~/simjecture-research/install-9b --download`。也可从已有完整 ZIP 导入，完整命令见
仓库根目录的 `INSTALL.md`。在线模型安装阶段，安装分区至少需有 21 GB 可用空间。
原机器目录 `F:\Simjecture_local_inference_20261128` 仍作为旧安装回退。

默认窗口为 131072 token，K/V 缓存均为 `q8_0`，开启 Flash Attention，关闭自动
context shift。`-ModelRoot` 更改模型目录；`-ContextSize`、`-CacheType` 和
`-GpuLayers` 可适配本机配置。无可用 NVIDIA GPU 时可用
`Start-Local-Advisor.cmd -GpuLayers 0 -ContextSize 16384`，CPU 推理速度更慢。
`Start-Local-Advisor.cmd -Check` 检查所有模型及运行时文件的哈希。服务只绑定回环地址。

Linux x64 或纯 WSL 可使用包内 CPU 服务，无需 Windows 桥接：

```bash
python3 scripts/local_advisor/verify_bundle.py --root local-advisor
SIMJECTURE_ADVISOR_CONTEXT=16384 bash scripts/local_advisor/start.sh
```

Windows GPU 模式需要主机 NVIDIA 驱动；包内不安装显卡驱动。主科研智能体仍按工作区
所选后端运行。这里附带的 9B 是原有建议模型，保留完整建议、分页读取及主模型审查流程。

Windows 模型端口为 18766，WSL 桥接端口为 18765，两者必须不同。已有服务的模型或上下文不匹配时，启动脚本会报错，需要先停止对应的旧模型进程再以新参数启动。脚本复用现有服务时不改变其 KV 类型；实际参数以该进程的命令行为准。

在「设置 → 工作流版本」选择增强版，并在「科研决策辅助」启用本地建议模型。原始版本仍使用原始工作流。`off` 不咨询；`shadow` 记录建议；`active` 把建议交给主模型审查。报告撰写和独立报告评审的保留预算继续用于原有角色。

## 完整输入与分页输入

普通请求继续使用 `full_executor_request_v1`，完整保留 Executor 的请求字段、工具定义和消息。Chat Completions 的 `messages` 只在序列化观察时重命名为 `input`，原请求可精确恢复，哈希绑定完整内容。

本机的默认完整输入上限为 16384 个实际模板 token。超过此值，或加上 1024 token 输出预留后超过服务物理窗口时，使用独立的 `paged_executor_request_v1`。这是明确的推理协议变更，不把部分上下文宣称为 step16 训练时的完整输入。128K 是服务容量。六小时弓激波研究中，约 62K token 的输入处理到 40K 后，平均预处理速度已低于 170 token/s，仍需继续读取并生成建议；原 65536 上限无法给咨询留出可靠时间。这次下调是本机测量驱动的工程调整，容量本身没有降低。

分页会把原请求、逐消息可读原文、完整工具定义及来源索引保存在研究目录 `tool_logs/context-pages/`。目标、当前决策及近期材料以带字节范围的原文进入初始窗口。较早的工具输出和大型 assistant 代码参数均能检索；主模型恢复上下文时已生成的分页原文，也在路径、字节数与哈希相符时纳入冻结档案。缺失或身份不符的引用会显式列出。

9B 可以浏览完整索引、按科学关键词搜索全部档案、按来源 ID 和 UTF-8 字节偏移读取原文。搜索采用词项覆盖和时间顺序的简单排序，返回原文片段；排序不表示科学正确性或语义完备性。读取接口只接受冻结索引中的来源，不开放任意文件路径、终端、写文件或科学实验工具。

长科研输入中，这份 checkpoint 对自由工具调用的服从性不稳定。因此分页操作使用受 JSON grammar 约束的 `advisor_archive_control_v1`，由宿主解析和执行封闭的只读操作。至少成功取得一次原文片段后才开放 `finish`；最后单独生成建议。这与从模型普通文字中识别并执行科学工具调用不同。

每次咨询最多四轮检索，随后生成不超过 1024 token 的建议；工具调用、返回原文字节数和时间也受限。初始分页窗口目标不超过 8192 token，并为读取结果留出空间；完整原文继续保存在冻结档案中，后续读取会扩展可见范围。遇到读取失败、截断、长度不符或服务故障时，Worker 保持可运行，未完成的输出不会当作已审查建议。

## 记录与审查

`local_scientific_advisor` 事件记录原请求身份、分页触发原因、输入协议、每轮实际用量、原文读取范围、来源覆盖和完整回放路径。`usage` 是全部检索控制及建议推理的累计用量，不能只计算最后一次生成。

交给主模型的建议包含来源清单路径、已检索来源的原文文件与哈希、完整和未完整可见的来源数量。主模型先审查，之后才执行选定的科研工具。存档、索引可见、片段进入窗口和理解原文是不同的状态；未读材料可能仍包含关键反例，不能把来源覆盖率当作科研质量评分。

## 方法来源与适用边界

[MemGPT 原文](https://arxiv.org/abs/2310.08560)，第 2 节、图 3，提供了有限主上下文、外部存储、主动读取、分页返回及有界函数链的设计依据。[ACE 原文](https://arxiv.org/abs/2510.04618)，第 2–3 节，说明了单体摘要反复改写造成信息丢失的风险，并使用结构化、增量维护的上下文。这里保存原文与来源，而不以递归摘要代替科学证据。

本项目的两类输入协议、只读冻结索引、来源范围回执、受约束的分页控制和 Worker 审查接续属于工程设计，不声称复现了完整 MemGPT 或 ACE，也不声称构成已验证的新算法。分页改变了 step16 的输入分布，仍需根据实际建议及后续科研结果判断效果。
