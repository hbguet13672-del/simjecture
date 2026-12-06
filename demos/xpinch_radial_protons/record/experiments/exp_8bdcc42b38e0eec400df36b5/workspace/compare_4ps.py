import json, math, hashlib
from pathlib import Path
ids=['exp_f402cacde1e9e0b97439e4c2','exp_9ffac3ed223fd178b6dbf36d']
rows=[]
for ident in ids:
 p=Path('pair_inputs')/ident
 r=json.loads((p/'diagnostic_result.json').read_text()); w=json.loads((p/'particle_work.json').read_text())
 rows.append((r,w))
a,b=[x[0] for x in rows]
fields=['initial_total_j','final_total_j','absorbed_energy_j','poynting_out_j','energy_closure_error_j','energy_relative_residual','work_relative_l1_error','work_max_abs_error_mev','actual_end_ns','actual_steps','stepping_seconds','diagnostic_seconds','output_archive_bytes']
out={'advice_ref':'75902e94a5634681bdaa0b7fc6ab464c','source_experiments':ids,'cases':{i:{k:r[k] for k in fields} for i,(r,w) in zip(ids,rows)}}
out['energy_pair_difference']=abs(b['final_total_j']-a['final_total_j'])/abs(a['final_total_j'])
out['initial_relative_difference']=abs(b['initial_total_j']-a['initial_total_j'])/a['initial_total_j']
out['end_time_difference_ns']=abs(a['actual_end_ns']-b['actual_end_ns'])
out['ledger_available']=all(math.isfinite(r[k]) for r,w in rows for k in ['initial_total_j','final_total_j','absorbed_energy_j','poynting_out_j','energy_closure_error_j'])
out['reconstructed_residuals_j']=[r['final_total_j']+r['absorbed_energy_j']+r['poynting_out_j']-r['initial_total_j'] for r,w in rows]
wa,wb=[{v['idcpu']:v for v in w} for r,w in rows]; common=sorted(set(wa)&set(wb))
out['tracked_common_ids']=len(common)
out['work_component_comparison']={}
for k in ['wr_j','wphi_j','wz_j','final_k_j','work_error_j']:
 numerator=sum(abs(wb[i][k]-wa[i][k])*wa[i]['weight'] for i in common)
 denominator=sum(abs(wa[i][k])*wa[i]['weight'] for i in common)
 out['work_component_comparison'][k]={'weighted_absolute_difference_j':numerator,'baseline_weighted_absolute_sum_j':denominator,'relative_l1_difference':numerator/denominator if denominator else None}
out['frozen_energy_threshold']=0.01
out['passes_pair_threshold']=out['energy_pair_difference']<0.01
out['decision']='close_local_timestep_control' if out['passes_pair_threshold'] and out['ledger_available'] else 'retain_failure_and_locate_error'
out['limitations']=['4 ps同窗时间一致性不等于空间收敛或物理资格。','全吸收边界和初始库存尚未映射实验。','能量残差已含Poynting流出，不能重复扣除。']
Path('pair_4ps.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
base_wall=84.90278622496407
raw=sum(a['raw_files'].values()); archive=a['output_archive_bytes']
budget={'advice_ref':out['advice_ref'],'baseline_experiment':ids[0],'baseline_steps':2000,'baseline_wall_seconds':base_wall,'target_ns':0.3,'dt_fs':2,'target_steps':150000,'single_baseline_seconds':base_wall*75,'pair_baseline_seconds':base_wall*150,'steps_phases_seconds':{'preparation':600,'execution_pair':base_wall*150,'control':3000,'analysis':1000,'independent_review':1400,'reserve':1900},'baseline_raw_bytes':raw,'baseline_archive_bytes':archive,'per_experiment_limit_bytes':4294967296,'total_limit_bytes':42949672960,'storage_forecast':{'raw_bytes':250000000,'temporary_bytes':250000000,'archive_bytes':150000000},'qualification':'条件性线性成本外推；没有实验复现或方法通过的含义。'}
budget['full_cycle_seconds']=sum(budget['steps_phases_seconds'].values())
Path('window_budget.json').write_text(json.dumps(budget,ensure_ascii=False,indent=2)+'\n')
Path('WINDOW_PLAN.md').write_text(f'''# 有界长窗方案与门控\n\n承接审查 {out['advice_ref']}；时间配对回执：{', '.join(ids)}。\n\n2 fs、0.3 ns需要150000步。基线2000步端到端{base_wall:.3f}秒，单轨迹线性外推{base_wall*75:.1f}秒，两条{base_wall*150:.1f}秒。包括准备600秒、控制3000秒、分析1000秒、独立审查1400秒、机动1900秒，完整周期{budget['full_cycle_seconds']:.1f}秒。所有执行受compute_deadline=1796474937.5416996及7200秒健康审查约束；另外保留900秒报告余量。规划额度不是停止计时器。\n\n基线实测raw={raw} bytes，压缩档={archive} bytes。预测单实验峰值raw 250 MB、临时250 MB、归档150 MB（包含同时存在的副本）；4 GiB单实验及40 GiB总限额不变。稀疏场输出，保留稳定身份、粒子吸收能、Wr/Wphi/Wz及场粒子边界账本。\n\n4 ps配对末态相对差={out['energy_pair_difference']:.8g}，冻结门限1%；初态相对差={out['initial_relative_difference']:.8g}，真实终时差={out['end_time_difference_ns']:.8g} ns。详细分量与所有失败保留于pair_4ps.json。\n\n只有时间配对不足以启动具有物理归因资格的长窗。全局门控优先：先核对CH2质量库存与电流回路，比较有补充的边界与全吸收边界，并在关键时间段进行空间控制。全吸收模型中产生的场仅属条件探索；不得将边界耗尽当作实验电流中断。若门控未通过，先执行有界边界敏感性测试而非未经资格的0.3 ns机制归因。\n''')
Path('DIAGNOSTIC_REPAIR.md').write_text(f'''# 4 ps诊断与时间配对\n\n来源：{', '.join(ids)}；审查{out['advice_ref']}。原2 fs×2000步与独立1 fs×4000步均覆盖0.004 ns。相同初态能量及实际终时已在pair_4ps.json逐项核对。\n\n账本为E_final+K_absorbed+S_out-E_initial。S_out已经计入，不再扣除第二次。逐粒子电功独立使用插值电场与速度积分，三分量之和与动能增量比较；稳定idcpu匹配{len(common)}个跟踪质子。末态能量差{out['energy_pair_difference']:.8g}，原1%门限通过={out['passes_pair_threshold']}。这不代表绝对守恒误差通过，也不解决欠解析的电子尺度。\n\n全部原值、账本残差和分量差存于pair_4ps.json。\n''')
print(json.dumps({'energy_pair_difference':out['energy_pair_difference'],'passes':out['passes_pair_threshold'],'full_cycle_seconds':budget['full_cycle_seconds']}))
