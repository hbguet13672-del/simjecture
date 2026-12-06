"""Report integration only. Advice 76912abeb801470683851a03b6d2e6dd (revise).
Does not run a solver or change any frozen output.
"""
from pathlib import Path
import json
c=json.loads(Path('return_inputs/return_controls.json').read_text())
lines=['|case|场/损失面|R/H (mm)|事件一致|最细Boris角差 (deg)|位置差 (μm)|功一致性量（无量纲）|','|---:|---|---|---|---:|---:|---:|']
for row in c['checks']:
 b=row['reference'];lines.append(f"|{b['case_id']}|{b['kind']}/{b['geometry']}|{b['return_radius_mm']:g}/{b['closure_length_mm']:g}|{row['event_match']}|{row['angle_errors_deg'][-1]:.9g}|{row['position_errors_um'][-1]:.9g}|{row['fine_work_error']:.9g}|")
Path('RETURN_CONTROL_COVERAGE.md').write_text('# 既有32配置的独立推进控制覆盖\n\n来源exp_71179d2d3d826c2ca844fa78；仅给定场数值控制。功一致性量定义为max|K−K0−Wz|/3 MeV，不是系统能量闭合残差。\n\n'+'\n'.join(lines)+'\n')
r=Path('RESULTS.md').read_text()
r=r.replace('预算结束后没有启动新模拟；proof轨始终关闭。','本阶段仅复用已保存轨迹与输出并核验公开资料；proof轨始终关闭。')
r=r.replace('8小时单轨，proof关闭；计算截止1796474937.5416996，研究截止1796475837.5416996，保留900秒报告余量。','8小时单轨，proof关闭；按主机补偿中断后的当前执行窗口，计算截止1796485461.0605636，研究截止1796486361.0605636，保留900秒报告余量。旧快照中的预算耗尽判断不适用于当前窗口；已有子周期与科学门控不重置。')
old='新增轨迹、Wz历史和分类误差PNG的后处理脚本summarize_return.py已保存，但执行准入被周期预算/规划出口拒绝，未产生合格回执或新图。报告没有把未执行脚本当结果。既有下文轨迹、场分布、能量时间演化和误差图继续交付；有限回流专属PNG缺项明确保留。无新增场切面数据，不为图重跑求解器。'
new='''已完成后处理exp_d1d3481882bdd1f76bb68df8（exploration），原生执行约1.815秒，登记三张PNG及return_findings.json；此前准入拒绝属于历史状态，已由该实际回执取代。后处理没有重新积分任何轨迹。原生选中计划为note_0a014c7d219d66a75a008380；JSON内plan=note_36fa253d62b596d34c80c634是前序实施引用，parent_experiment=exp_f4f5ee67554740b0487d6171。两种plan引用不混同，冻结文件未被改写。源、数据、图及哈希见[紧凑不可变引用](RETURN_IMMUTABLE_REFERENCES.json)，每个配置的数值控制见[覆盖表](RETURN_CONTROL_COVERAGE.md)。

![有限回流代表轨迹；实际有符号x、z单位mm，子午面y=0，截止各轨迹首次事件；探索性给定场](return_trajectories.png)

图为静态给定场的测试粒子轨迹，不是场切面或实验重建。灰线为损失面，孔内平面为代理首事件；实际结束时间逐配置列于上表。柱场与闭合场、case229的孔内离开和近径向首逃逸保持分开。

![闭合场R=H=5mm的轴向功、动能增量、角度及功残差历史；时间ps、能量MeV与eV](return_work_histories.png)

来源exp_f4f5ee67554740b0487d6171的保存历史，后处理exp_d1d3481882bdd1f76bb68df8。各曲线截止首次事件；Wr=0是模型条件。端点重算差8.881784197e−16 MeV仅为数据一致性差，沿程最大|K−K0−Wz|约1.187761e−11 MeV也只是给定场功一致性量，不是场误差、系统闭合或PIC归因误差。

![闭合场角分类及独立Boris对DOP853推进差异；角度deg、位置μm、步长ps](return_classification_controls.png)

图中六个R/H包络为条件样本，阴影60–120°为代理分类；未映射实验探测器接受度。32行包括24个closed配置；18个存活均来自cases1、2、9各六配置，case229六个均为孔内离开。pilot_survivors=1是两配置可行性pilot中的单个closed成功，不能与主survivors=18合并。controls_pass=true是32配置数值检查的汇总，不扩大解析极限控制覆盖范围。原柱场case1的99.453590°不能冒称某一闭合场结果。

源码核查：finite_return.py的rhs显式调用静态fields(...)[1]作为Ez，byfield乘静态g(r)h(z)；没有感应场演化或等离子体反馈。删除Ez会在静态B中使磁力不做功，不能检验实验感应场形成。现有边界是损失面而非等势导体求解。保持0.000539855141 J冻结PIC配对门限，禁止用以上轨迹残差替代。此解释追溯revise意见76912abeb801470683851a03b6d2e6dd及director_9806d917c54fd1c1806acd54；没有删除Ez或启动未通过门控PIC。'''
assert old in r
r=r.replace(old,new)
r=r.replace('补充材料链接是待取得的新约束候选；本轮一次访问返回HTTP 403，未取得正文，不能声称它测到或未测到局域极性。','''补充材料链接及论文数据DOI为待取得的约束。针对既往APS路径403，本阶段实际使用公开Figshare API articles/30860120和articles/30860120/versions恢复路径；两端均HTTP 403，分别用时1.1101和1.0015秒，2026-12-05T13:43:41–42 UTC开始请求。各响应118字节、SHA256均为58bf2215b395dcac74c009aa98701854e43cbe54a1cd3a95fee6a647ca9910d4。响应、URL、UTC及错误见[访问记录](figshare_access.json)，原始响应见figshare_recovery/；空files是访问失败的结果，不表示实际文件清单为空。原生分析调用在执行前因缺少活动计划绑定被拒绝；随后脚本由terminal执行，仅为可追溯访问记录，不是原生测量回执或物理实验。

|待约束量|当前实际证据|分类|
|---|---|---|
|局域Ez相对电流极性|施加模型sign=−；未取得相关数据内容|实验未知|
|质子实际路径积分|轨迹模型Wz约3MeV；3MV由目标能量选定|条件计算，非独立实测|
|局域场持续时间|模型静态；论文<1ns为发射持续时间上界|场持续时间未知|
|回流位置及闭合几何|R=2/5/10mm、H=2.5/5mm为条件包络|实验未知|

资料访问失败不建立任何物理量不存在。新增内容未取得，因此没有新约束可改变当前机制选择；不据此启动同类扫描。恢复条件为可读的数据版本与内容，或独立局域场/回流诊断。''')
start=r.index('本报告是预算截止时的当前有界综合，保留失败分支和未决问题。')
end=r.index('\n\n关键源文件：',start)
r=r[:start]+'''本报告纳入已完成的exp_d1d3481882bdd1f76bb68df8及实际API访问记录，保留失败分支和未决问题。三张有限回流专属PNG现已登记并嵌入，均复用保存轨迹；有限回流场切面与实验探测器映射仍缺失，不伪造。原1800秒后处理/范围审查及2400秒资料累计额度不重新起算。旧报告评估report_db2bb4bbbaa636a465ccbfe5接受旧快照的有界表述，不涵盖本次新增图件，也不改变root未决。此前预算耗尽和PNG未执行表述只适用于旧快照。'''+r[end:]
Path('RESULTS.md').write_text(r)
print(json.dumps({'figures_embedded':3,'control_rows':len(c['checks']),'report_bytes':len(r.encode())}))
