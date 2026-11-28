# 文献驱动的构想生成、命题保持修复及模型判别设计

## 方法依据与适用范围

Wang 等在 ACL 2024 SciMON §3.1–3.3 和附录 B.1 以问题及带类型的 used-for 模板作为语义查询，用 all-mpnet-base-v2 检索至多 20 个相似背景的目标词，从规范化 used-for 图中取一跳邻居，用原论文语境在已引用的旧文献中检索至多 5 个标题。生成器据此提出构想，再以构想检索既有论文中的 idea sentences，取前 20 个，余弦相似度达到 0.6 的句子作为负例返回生成器，重新生成并重新检索。我们复用既有 Worker 作为生成器，将每轮输入、邻居、输出与退出原因保存在研究中。输入语料来自带文献来源和逐字引文的策展记录，支持按年份截断。需要对照论文的实验数据时，应另行导入对应历史语料。局部语料的低相似度不能证明全球首创。机器阈值需要在新领域校准。[SciMON 原文](https://aclanthology.org/2024.acl-long.18/)

Hainy 等的 2022 年论文 *Optimal Bayesian design for model discrimination via classification* §2.1、式 (2.1)–(2.3) 先边缘化模型参数，再根据模型混合预测对后验熵积分。固定先验时最大化模型和观测之间的互信息与最小化预期多项式偏差损失给出同一排序。该文也研究只可仿真、难以求密度时的分类估计。此处针对用户明确指定的已有预测分布，直接计算模型判别信息。概率质量表支持按实验预登记的指标分箱，已知高斯混合在各箱的质量由累积分布积分获得。信息以 nat 计，另报每单位成本的信息和硬预算；资源单位按每次比较锁定。观测更新使用匹配既有实验回执的同一指标、同一分箱，支持继承后验并要求用条件于历史的新预测。[出版原文](https://doi.org/10.1007/s11222-022-10078-2) · [开放全文](https://arxiv.org/pdf/1809.05301)

## 修复搜索设计

固定命题、机制、条件、判别观测和可证伪条件，在搜索期间不可修改。替代求解器、网格、观测实现和校准实现等仅限登记的执行槽位。每种替代有单次资源成本与变更代价。来自审查或实验的局部失效被编码为带来源的禁止赋值组合，也适用于条件依赖。例如在显式时间推进与粗时间步同时出现时排除该组合。核心被反例直接否证时终止本轮修复；资源不足和待补充候选域有各自的结局。对有限离散域进行分支定界搜索，部分赋值若已触发局部冲突立即剪枝，剩余槽位的最小成本提供预算下界。输出按最小改动、最小成本排序，列明修改与判别测试，保留 k 个可回溯备选。在明确的节点上限内未穷尽时标记结果非完备。新增反例只能追加新约束并建立新修复轮次；通过形式约束表示可供验证，原有 Reviewer 继续裁决科学有效性。

## 从空研究建立语料

在研究的对应模式启用 novelty。操作员给出可公开发送的文献查询，宿主复用项目已有的 PublicLiteratureSearchClient，从 OpenAlex、Crossref 和 DuckDuckGo 取得带时间、查询、来源和各提供方状态的原生回执。Worker 的 search_sources 只按查询读同模式已冻结回执。没有相应回执时得到 awaiting_operator_search，亦可直接导入本地策展文献。操作员调用示例：

```bash
python -m conjecture_solver.research_harness --root "$STUDY" --mode active \
  --search-literature "SciMON Scientific Inspiration Machines Optimized for Novelty" --max-results 5
```

在 Worker 的 lab.taste("extension_schema", {"module":"novelty"}) 获取可直接使用的 schema/examples。对 search_sources 返回的研究论文，index 的 receipt、receipt_source_id、source、title、year 绑定来源身份，idea_sentence 须逐字出现于原始摘要（连续空白归一化）。目标词、关系方向和 used-for 边由策展者提取，因此保留来源供复核。本地导入需提供可定位出处并标明 curated_import。搜索失败、空结果和部分提供方失败均有独立诊断。随后依次调用 inspire 和 compare，保持同一个 session，冻结检索 cutoff、编码器版本、引用集合和负例，复用实际 Worker 构想生成与修订。若反复生成相同句子或迭代预算耗尽，检查结果中的 cycle / round_budget_exhausted。

## 编码器与可重复运行

安装项目可选依赖 harness-novelty。将官方 sentence-transformers/all-mpnet-base-v2 固定修订 e8c3b32edf5434bc2275fc9bab85f82640a19130 的 onnx/model.onnx 和 tokenizer.json 放入 ~/.local/share/simjecture/models/scimon-mpnet，下方分别命名 model.onnx 和 tokenizer.json。也可设置 SIMJECTURE_MPNET_DIR 指向同结构目录。载入时验证模型 SHA256 为 74187b16d9c946fea252e120cfd7a12c5779d8b8b86838a2e4c56573c47941bd，tokenizer Git blob 为 7c8e194053bc80e27e19bb2125469e4f289ab2b3。FP32 CPU 推理按原 SentenceTransformer 预处理截断至 384 tokens，masked mean pooling 后 L2 归一化。[固定模型文件](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130)

## 数值与实验边界

未分箱的高斯混合预测在每个成分的标准正态坐标下，对模型条件密度与边缘密度的对数比自适应积分，返回连续互信息、积分误差估计及归一化密度更新后的后验。固定分箱时直接按箱计算离散互信息。新一轮设计可继承已核验观测的后验，所有预测要声明已条件化的完整实验 ID 序列。模型空间需要说明哪些机制互斥及可能遗漏哪些机制。在实际选定的设计上，从预登记的输出与 JSON 路径重新读取并校验标量观测。统计结果条件于登记的模型、先验与预测，仍须通过既有的独立科学审查。

正常 ResearchService.taste 入口的示例验证如下。以 Wang 和 Hainy 两篇论文为限定语料，重提交 Wang 原句的余弦相似度为 1.0000，修订候选的最高相似度为 0.25917。执行原有有限差分周期扩散算例，实际首模振幅 0.725892638682465。示范的两模型、等权先验、预登记离散预测给出 0.368064207 nat 和 0.9 比 0.1 的后验；连续高斯预测给出 0.336830820 nat 和 0.81489669 比 0.18510331 的后验。这些预测参数预先用于验证计算和回执链；它们的物理校准、生成质量与跨任务收益需单独评估。修复搜索在小域实验中与独立穷举的排序一致，追加已知局部缺陷、扩展已穷尽的候选域后，核心结构哈希保持一致。

在真实 WSL 的公开题名检索，OpenAlex 与 Crossref 各返回 3 条，DuckDuckGo 出现 ConnectError，去重后的 3 条资料包含摘要。网络状态与文献索引会随时间变化。

```bash
python -m pytest -q -s tests/test_harness_ideas.py
```
