# 科研决策回归测试夹具

此目录用于内部开发与测试，不属于发布给用户的科研示例。发布示例目录只保留
官方示例和课题组的一个 X-pinch 案例。

从仓库根目录执行，使用已安装项目依赖的 Python 3.11+：

```bash
PYTHONPATH=src python3 development/harness/fixtures/scientific_taste/demo.py --output /tmp/scientific-taste-new
PYTHONPATH=src python3 -m conjecture_solver.research_taste_evaluation --root /tmp/scientific-taste-new
python3 -m pytest tests/test_research_taste.py tests/test_research_taste_launch.py -q
```

目录必须未存在。实验复用原有 `process-cooperative` 执行器，运行周期扩散方程 n=64/128 的低成本计算；不调用模型，不启动 FLASH/WarpX。候选比较是“k=2 判别试验”和“k=1 标定试验”，后者的两种机制预测相同，前者能区分扩散的 k² 依赖与均匀阻尼。

输出包含原有实验源快照、输出文件及哈希、`next_test` 计划、版本化问题/机制/预测/排序、实际反馈及 `demo_summary.json`。默认只更新到 partial，等待实际独立审查。`--mock-review` 明确使用模拟审查回执，只验证宿主协议，不代表科学接受。

`configs/` 保存 A 原始流程、B 仅账本、C 仅搜索、D 两模块，以及隔离 shadow 配置。此演示并不是 A—D 能力对照；正式比较需要固定任务、模型、资源、预算与独立审查，并统计附加推理开销。

完整 API、启动方式、统计分母和回退说明见 [使用说明](../../../../docs/how-to/scientific-taste.md)。实际已运行结果见 [demo_summary.json](../../demo/demo_summary.json)。
