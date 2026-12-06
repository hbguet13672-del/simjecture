# 保留输出纠错审计

原始证据不改写；本表及JSON给出更正与supersession。独立评估前不解除hold。

|原断言|已检来源|更正|信用影响|
|---|---|---|---|
|K_i=p_i v_i/(gamma+1)|analyze_fixed_voltage.py and fixed_voltage_findings.json; exp_68a393d4294903ed87111701|K_i=mc^2 u_i^2/(gamma+1)=gamma p_i v_i/(gamma+1), since p_i=mc u_i and v_i=c u_i/gamma|仅注释有误；所存数值与正确实现相符，无需更正。可加分量是坐标分配约定，不是分量电功。|
|全部同B零Ez控制在1ns未首逃逸|voltage_inputs/voltage_controls.json zero_e_checks; exp_66c29cf430cff670f88fbd70|case1/5在1ns超时；case229在0.186396642231ns(DOP853)、0.186396642380ns(Boris)经下轴孔。每例只支持截至实际停止时的约10eV及零电功。|撤回全体1ns域内存活叙述；controls_pass=true保留，能量守恒/首事件一致不等于边界存活。|
|discriminating_constraint=true|data_audit.json exp_14db772b885bb52da18d2316 -> constraint_control.json exp_d7c71b5f41d373c7d6c308eb -> shared_formula_control.json exp_990cdf121174b3599543b59e|后继明确supersede为false。已查内容未建立有标定局域场映射或实际诊断配准。共享公式读取修复不提供物理时序误差。|撤回机制判别信用；211文件完整性核验与已查子集物理解释范围分开，炮号/标定/延迟适用性冲突保留。|
|将径向中断胜出及轴向不足称原始问题，或把缺乏支持当反驳|RESULTS.md及global_5f6047e44c57ca94f10e13b5|原始目标是检验竞争解释、自洽复现和独立预测；存储main_proposition仅为待检验候选。|四项原始目标仍insufficient；对候选的中性支持/反驳分值不构成物理裁决。|

正确动能分配：$K_i=mc^2u_i^2/(\gamma+1)=\gamma p_iv_i/(\gamma+1)$。$K=\sum_iK_i$为坐标分配约定；方向电功仍须$q\int E_i v_i dt$。

|case|原电压标签MV|DOP首事件|t/ns|K/MeV|Wz,Wr/MeV|Boris首事件|t/ns|K/MeV|Wz/MeV|
|---|---|---|---|---|---|---|---|---|---|
|1|3.0|timeout|1|1.0000000000000016e-05|0.0,0.0|timeout|1|9.999999999973919e-06|0.0|
|1|3.3|timeout|1|1.0000000000000016e-05|0.0,0.0|timeout|1|9.999999999973919e-06|0.0|
|5|3.0|timeout|1|9.9999999999998941e-06|0.0,0.0|timeout|1|9.9999999999990792e-06|0.0|
|5|3.3|timeout|1|9.9999999999998941e-06|0.0,0.0|timeout|1|9.9999999999990792e-06|0.0|
|229|3.0|lower_aperture|0.186396642231233|9.9999999999999585e-06|0.0,0.0|lower_aperture|0.186396642379798|9.9999999999922776e-06|0.0|
|229|3.3|lower_aperture|0.186396642231233|9.9999999999999585e-06|0.0,0.0|lower_aperture|0.186396642379798|9.9999999999922776e-06|0.0|

Boris Wr未独立存储；Er=0是模型定义。两个原电压标签在去Ez后对应相同控制设置，不是独立物理重复。
所存分配数值最大差 8.8818e-16 MeV；全时序分量和最大残差 1.3323e-15 MeV。仅代数/存储复核，不增加物理时长。

3.3MV case1保留K=3.298747205MeV、Wz=3.298737205MeV、Wr=0、76.946778°、0.234746490ns条件见证。连续解析场无PIC网格；轴对称u_phi=0缺失方位模；锥面是损失面而非已求解的真实导体边界。数值误差不等于实验误差。

3MV在原高斯尾场延拓下仍缺至少0.150371855MeV；3.15MeV仅为3366指定膜层的入射必要能量。3.3MV是指定输入，不能作为独立预测。

已有finite_gap_gate及两条来源路线均未提供合格自生场与探测桥。PIC完整残差/干预耦合限制保留；资料字节恢复不证实局域物理映射。原四项目标均insufficient，优先实际供能、局域极性/路径功/持续时间及真实回流和探测映射的新约束。

本审计仅属既有综合分配，不重置原2800秒累计周期、已关闭分配或独立review状态，保持900秒报告余量。
