# 可读取的既有冻结判据

此文件只索引已存在的承诺，不新增或追认阈值。原始方向JSON和实验冻结绑定优先。

- axial_direction.json，方向axial_cold_start：首逃逸r=5 mm，K≥1 MeV，60≤θ≤120°；每条轨道max|K−K0−Wz|/(3 MeV)<10^-7；独立Boris角差<0.2°、位置差<2 μm，事件一致。原始主回执exp_35f0f72c478f6347343b4c04，控制exp_d01b413d3cf6bc0069e4f12d，独立审查review_d04c77dd7df797146564429d。没有沿程势能误差的独立冻结阈值，必须保留其绝对值。
- direction_4ps.json和WINDOW_PLAN.md：末态能量配对差1%为时间步配置检查，不是完整账本残差阈值。时间配对主回执exp_f402cacde1e9e0b97439e4c2、exp_9ffac3ed223fd178b6dbf36d，分析exp_8bdcc42b38e0eec400df36b5。
- boundary_direction.json，方向xpinch_boundary_gate：三分量电功L1相对差>10%或主分量改变触发sensitive出口。10%是资源分配判据，不是物理归因误差资格。比较回执exp_fa2a97257012090ddaf3cad5。
- 原finite_gap_orbits的全扫描正则动量误差3.628e-7超过1e-7；选例细化只能支持选例，不能追认整张扫描合格。该失败项保留，不为标签重复全扫描。

对完整能量残差没有在本文件新增容许百分比；残差相对被归因能量的大小及敏感性决定结果是否可识别。
