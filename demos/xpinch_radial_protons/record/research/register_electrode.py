import json
from pathlib import Path
from lab import lab
d={
'id':'finite_electrode_source_budget','title':'有限锥电极与轴孔对局域电荷源需求的条件检验',
'question':'论文几何是否使105um指定球源的平均电势相对孤立球改变超过10%？',
'mechanism':'轴对称静电边界元求等势导体诱导电荷；球外势等同中心点源，诱导势在球内调和，其球面均值等于中心值。冻结源与等势条件，仅检验静电需求，不能解释电荷形成和动态电功。',
'observable':'平均电势比、修正需求电荷nC、面板细化差、像电荷解析差及导体面残差。',
 'test':'R=105um，gap=2.5mm，孔半径0.5mm，外径参数5mm，锥半角30deg；比较有孔平面、锥及孤立球。变间隙2.1/2.8mm、z/L=.1/.5/.9及外半径2.5/10mm。64/128/256面板加密，独立回执以大圆盘逼近接地平面的像电荷解析解。',
'controls':['独立回执对接地平面像电荷解析解，最终误差<1%。','面板加密后修正需求电荷差<1%；导体面非配点残差单列。','零源与电荷反号；保持原动态完整残差，不扣真空残差。'],
'estimated_seconds':1100,'contribution_kind':'constraint','bridge_to':'xpinch_em','bridge_test':'变化>10%则后续有限几何源预算保留电极和位置；≤10%仅允许声明静电域的孤立球近似。原动态桥接保持未决。',
'decision_target':'决定下一源预算使用孤立球近似还是优先纳入有限导体与源位置。',
'discrimination_test':{'parameter':'max_geometry_shift','threshold':'10%几何电势变化；网格及像电荷误差各≤1%。','opposite_decisions':'超过10%则有限导体和源位置必须进入下一需求预算；低于10%仅在所测静电域继续孤立球近似。'},
'distinctness':'首次有限锥电极和轴孔静电源需求比较，不重复dt或旧PIC边界控制。','goal_link':'约束原命题自洽机制比较的场源输入。','subproblem':'experimental_bridge','hypothesis_ids':['h_bridge_local','h_bridge_boundary'],'scope_refs':['goal'],
'evidence_context':'首项后继明确追溯已revise的03e752a12c2440dab83c037521612c98。初始能审计无缺陷，完整残差仍阻断归因。EXPERIMENT_INPUT_MAP.md区分测量、推断与未知；不自动1D，不重复旧资格。完整1100s计入原3000s桥接累计分配。',
'evidence_refs':['exp_39f094ed60ba585efc0646ce','exp_8ba5065bcd75e21c1de97901','exp_bd19610b4d3ca14083c9c3e9','review_d04c77dd7df797146564429d'],
'metrics':{'reference_voltage_ratio':['electrode_budget.json','reference.voltage_ratio'],'max_geometry_shift':['electrode_budget.json','max_geometry_shift'],'mesh_relative':['electrode_budget.json','mesh_relative']},
'measurement_definitions':{'reference_voltage_ratio':{'unit':'1','definition':'参考两等势接地锥电极中，指定正球的平均源面电势除以孤立球势。'},'max_geometry_shift':{'unit':'1','definition':'冻结条件域内max abs(Vmean/Visolated-1)。'},'mesh_relative':{'unit':'1','definition':'参考和最敏感几何下两档加密需求电荷相对差最大值。'}},
'outcomes':{'local':{'probability':.45,'knowledge_value':.5,'prediction':'控制合格且全部几何变化≤10%。','decision':'仅声明静电域继续孤立球近似。'},'boundary':{'probability':.4,'knowledge_value':.65,'prediction':'控制合格且至少一项变化>10%。','decision':'下一源预算纳入有限导体及源位置。'},'unresolved':{'probability':.15,'knowledge_value':.35,'prediction':'控制不足。','decision':'不授予代理机制资格。'}},
'discrimination_cycle':{'target':'experimental_bridge','scope':{'kind':'conditional_electrostatic_geometry','radius_um':105,'gap_mm':2.5,'source_fitted':False},'steps':[{'id':'mapping','phase':'preparation','seconds':150,'purpose':'固定来源与条件域。'},{'id':'bem','phase':'execution','seconds':200,'purpose':'导体源需求比较。'},{'id':'image','phase':'control','seconds':150,'independent':True,'purpose':'独立解析像电荷控制。'},{'id':'interpret','phase':'analysis','seconds':200,'purpose':'误差、图及范围解释。'},{'id':'review','phase':'review','seconds':300,'purpose':'独立范围审查。'}],'reserve_seconds':100,'cost_basis':'小型轴对称静电问题，完整1100s计入原桥接，不重置预算；不推进PIC。','exits':[{'outcome':'local','conditions':[{'metric':'max_geometry_shift','upper':.1},{'metric':'mesh_relative','upper':.01}],'action':'complete','requires_steps':['bem','image','interpret'],'next_action':'仅保留声明静电域的孤立源近似。'},{'outcome':'boundary','conditions':[{'metric':'max_geometry_shift','lower':.1},{'metric':'mesh_relative','upper':.01}],'action':'complete','requires_steps':['bem','image','interpret'],'next_action':'有限导体及源位置纳入下一预算。'}],'inconclusive_action':'误差不合格保留未识别，不重开旧PIC。'}}
Path('electrode_direction.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
r=lab.explore('propose',{'directions':[d]});Path('electrode_proposed.json').write_text(json.dumps(r,ensure_ascii=False));print('proposed',r.get('ok',True))
r=lab.explore('select',{'direction':d['id'],'reason':'承接03e752a12c2440dab83c037521612c98，具体初始能漏项假说已未获支持；几何源需求可改变下一模型选择且无重复动态控制。'});Path('electrode_selected.json').write_text(json.dumps(r,ensure_ascii=False));print('selected',r.get('plan'))
