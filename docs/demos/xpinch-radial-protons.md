# X-pinch：区分电场供能与磁偏转

课题组 2026-12-05 的单轨研究以 Klir 等人观测到的近径向高能质子为研究对象，
比较径向电场直接加速与轴向加速后的磁偏转。研究保留了宏观子问题、实验分支、
数值控制与独立审查记录。

指定场模型中存在轴向供能后近径向逃逸的条件数值反例，因此发射方向本身不足以
确定供能方向。该模型还未在实验约束下自洽复现所需场源；原始实验问题仍未解决。
2026-12-06 的报告重写仅使用既有结果，没有新的仿真或独立科学验收。

仓库中的
[X-pinch 示例](https://github.com/hbguet13672-del/simjecture/tree/feat/research-workflow-versions/demos/xpinch_radial_protons)
包含报告、图表、关联代码与数据、61 条原始回执（55 成功、6 失败），以及用于保留
宏观探索树的科学日志数据库。省略的大型原始数据逐项记录在清单中，完整实验
归档另行保留。

```bash
python demos/xpinch_radial_protons/verify_record.py
simjecture web demos/xpinch_radial_protons/record --read-only
```

第一个命令检查文件身份和记录中的状态，不调用模型或求解器；第二个命令需要
workspace 安装依赖。结果范围、数值误差与未解决问题以示例内报告为准。
