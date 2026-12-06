"""Read-only retained-implementation gate; no field solve and no new physical evidence."""
import json, hashlib, math
from pathlib import Path
review='1806394a67f245e0bf898213f6c8a033'
files=['xpinch_transport.py','transport_source.py','transport_hooks.py','xpinch_repaired.py','xpinch_diagnostic.py','EXPERIMENT_INPUT_MAP.md','transport_pair_audit.json','finite_gap_gate_plan.json']
source={}
for n in files:
 p=Path(n); text=p.read_text(); source[n]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'lines':len(text.splitlines())}
def cite(n,token):
 lines=Path(n).read_text().splitlines()
 return [{'file':n,'line':i,'text':v.strip()} for i,v in enumerate(lines,1) if token in v]
a=json.loads(Path('transport_pair_audit.json').read_text())
gates=[
 {'name':'finite_conducting_electrodes_reservoir_return','pass':False,'reason':'Submitted driver explicitly uses periodic axial fields/particles and absorbing transverse boundaries. No conducting cones, holes, reservoir or driven return path is instantiated. This is a statement about these submitted drivers, not all WarpX capabilities.','locations':cite('xpinch_transport.py','Cartesian3DGrid')+cite('xpinch_diagnostic.py','boundary_model')},
 {'name':'neutral_localized_CH2_redistribution','pass':False,'reason':'The implemented intervention changes electron momentum inside a 105 um sphere; it is not neutral CH2 inventory redistribution over a 270 um axial segment.','locations':cite('transport_source.py','if args.transport')+cite('transport_source.py','u1[mask]')+cite('xpinch_transport.py','density_expression')},
 {'name':'explicit_intervention_charge_energy_momentum','pass':True,'reason':'The original electron impulse records zero external charge, kinetic energy and momentum changes, and domain current. This passes only the old impulse bookkeeping presence check, not finite-gap circuit closure.','locations':cite('transport_source.py','source_record=')},
 {'name':'actual_charge_surface_flux_and_synchronized_Maxwell_balance','pass':False,'reason':'Volume current moments divided by a diameter are not charge flux through the sphere. Synchronized surface continuity is not recoverable from retained observations.','locations':cite('transport_hooks.py',"'sphere_current_z_a'")},
 {'name':'attribution_energy_gate','pass':bool(a['residual_gate']),'reason':'Original paired absolute complete residual must be below 20% of absolute hydrogen response; no subtraction of vacuum residual.','values':{'response_j':a['radial_minus_axial_h_gain_j'],'paired_residual_j':a['paired_abs_residual_sum_j'],'threshold_j':a['required_max_residual_j']}},
 {'name':'relevant_field_accuracy_and_detected_work_history','pass':False,'reason':'The resolved-field qualification is absent: Debye/grid=0.00238 and skin/grid=0.170 on the coarse mesh; doubled mesh does not establish the energetic tail or component work. Only final cumulative sample work is retained, not trajectories for detected protons.','locations':cite('xpinch_transport.py','ne=1e24')+cite('transport_hooks.py',"Path('particle_work.json')")},
 {'name':'complete_cost_supported_for_new_geometry','pass':False,'reason':'Existing 12 ps costs belong to periodic-column drivers, not a qualified finite-gap circuit. No matching new-geometry pilot or complete-cycle throughput exists. Do not infer universal infeasibility from this absence.'}
]
# Same-source duration-only extrapolation, explicitly restricted to old geometry.
cost_low=324.71622983703855*2*(300/12)
cost_high=344.60212858900195*2*(300/12)
out={'review_ref':review,'global_plan':'global_102a7ac0524fa4b78b4481b7','scope':'retained submitted drivers and retained data only; exploratory implementation audit','all_gates_pass':int(all(g['pass'] for g in gates)),'gates':gates,'source_identities':source,'old_periodic_pair_300ps_execution_only_s':[cost_low,cost_high],'new_geometry_cost_s':None,'new_geometry_cost_unknown_reason':'Boundary, circuit, redistribution and relevant field accuracy are not implemented and qualified in these scripts.','budget_reset':False,'new_solver_evolution':False,'old_failure_preserved':'exp_3aea2456b564c149df5c7ccb remains failed; its retained partial data are diagnostic only.','physical_verdict':'Original experimental mechanism unresolved; gate failure does not refute it.','decision':'Stop dynamic escalation under the active global plan and synthesize bounded findings.','restart_conditions':['Instantiate finite conducting geometry, explicit electrode reservoir and return current, with charge/current/external-work accounting.','Specify conditional local CH2 inventory and plasma state; implement inventory-preserving 270 um neutral redistribution.','Qualify accelerating fields, detected-particle trajectories and component work under these boundaries with errors below the discriminatory response.','Measure matching pilot throughput and demonstrate an affordable complete comparison including sensitivity, analysis and independent review.']}
Path('finite_gap_gate.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
rows=['# 有限间隙动态门控：实际源码审计','',f'明确继承 revise `{review}`；全局计划 `global_102a7ac0524fa4b78b4481b7`。仅审计现有实现，不新增场求解。','', '|必要门控|结果|依据|','|---|---|---|']
translations=[('有限导体、电极储库和回流','周期端面及横向吸收，没有实例化有限导体或外电路。'),('270 μm中性CH2局域重分配','只有105 μm球内电子动量脉冲。'),('旧干预的电荷/能量/动量记录','记录齐全，但不构成新电路闭合。'),('真实表面电流与同步连续性','体积电流矩不是球面通量；保存数据不能恢复。'),('原能量归因门限','完整残差1.498115088 J，门限0.000539855141 J。'),('相关场精度及探测粒子做功历史','关键电子尺度未解析，未保留探测粒子轨迹和分量功时序。'),('新几何完整成本','现有吞吐只属于旧周期柱，不能转用于新电路。')]
for g,(title,why) in zip(gates,translations): rows.append(f'|{title}|'+('通过局部记录检查' if g['pass'] else '未通过')+f'|{why}|')
rows += ['', '决定：不启动动态升级，综合原始目标未决。该退出是实现和资源分配判断，不是物理机制证伪。', '',f'仅对原源码、网格、硬件及周期柱增加时长的外推：0.3 ns双轨迹仅执行约{cost_low:.1f}–{cost_high:.1f} s，不含必要控制、分析和审查。新有限几何完整成本未知；没有把旧吞吐当作新求解器不可行证明。','', '全部源码行号和SHA256见 finite_gap_gate.json。保留旧失败回执、完整残差及既有独立审查效力；没有重置原3000秒桥接累计额度。']
Path('FINITE_GAP_GATE.md').write_text('\n'.join(rows)+'\n')
