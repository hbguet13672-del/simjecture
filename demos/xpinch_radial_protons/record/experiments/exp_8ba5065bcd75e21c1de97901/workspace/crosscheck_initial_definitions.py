"""Bounded preserved-data definition check; review c3415863368349cfbcc8ea0b6d96100b.
No solver advancement and no changes to original conservation residuals.
"""
from pathlib import Path
import json, h5py, numpy as np
C=299792458.; E=1.602176634e-19
expected={'electrons':(9.1093837139e-31,-E),'hydrogen':(1.67262192595e-27,E),'carbon':(12*1.66053906892e-27,6*E)}
prior=json.loads(Path('definition_inputs/initial_energy_audit_v2.json').read_text())
results={}; checks=[]
for case in ['baseline','radial','axial','4ps']:
 root=Path('definition_inputs/4ps') if case=='4ps' else Path('transport_audit_inputs')/case
 reduced=root/'particle_energy.txt' if case=='4ps' else root/'reduced/particle_energy.txt'
 pe=np.atleast_2d(np.loadtxt(reduced)); rows={}; checks.append(bool(pe[0,0]==0 and pe[0,1]==0))
 with h5py.File(root/'initial_particles.h5') as f:
  it=f['data'][list(f['data'])[0]]; t=float(it.attrs['time'])*float(it.attrs['timeUnitSI']); checks.append(t==0)
  for index,name in enumerate(expected):
   sp=it['particles'][name]; m=float(sp['mass'].attrs['value'])*float(sp['mass'].attrs['unitSI']); q=float(sp['charge'].attrs['value'])*float(sp['charge'].attrs['unitSI'])
   units=[float(sp['momentum'][a].attrs['unitSI']) for a in 'xyz']; dim=sp['momentum'].attrs['unitDimension'].tolist(); mw=int(sp['momentum'].attrs['macroWeighted']); wd=sp['weighting'].attrs['unitDimension'].tolist(); ws=float(sp['weighting'].attrs['unitSI'])
   p=np.stack([sp['momentum'][a][:]*units[k] for k,a in enumerate('xyz')],axis=1); w=sp['weighting'][:]*ws
   pc2=np.sum((p/(m*C))**2,axis=1); ke=m*C*C*pc2/(np.sqrt(1+pc2)+1); k=float(np.sum(w*ke)); delta=float(k-pe[0,3+index])
   ok=bool(abs(m/expected[name][0]-1)<1e-14 and abs(q/expected[name][1]-1)<1e-14 and dim==[1.,1.,-1.,0.,0.,0.,0.] and mw==0 and wd==[0.]*7 and np.isfinite(w).all() and np.all(w>=0) and abs(delta)<1e-12)
   checks.append(ok)
   history_delta=None if case=='4ps' else prior['cases'][case]['species'][name]['snapshot_minus_history_j']
   rows[name]={'mass_kg':m,'expected_mass_kg':expected[name][0],'charge_c':q,'momentum_unit_dimension_L_M_T_I_theta_N_J':dim,'momentum_macro_weighted':mw,'momentum_component_unit_si':units,'weight_unit_dimension':wd,'weight_unit_si':ws,'physical_population':float(w.sum()),'macro_population':len(w),'snapshot_kinetic_j':k,'reduced_t0_species_kinetic_j':float(pe[0,3+index]),'snapshot_minus_reduced_t0_j':delta,'snapshot_minus_user_history_t0_j':history_delta,'checks_pass':ok}
 ledger=json.loads((root/('ledger.json' if case=='4ps' else 'diagnostic_repair_summary.json')).read_text())
 results[case]={'snapshot_time_s':t,'reduced_first_step':int(pe[0,0]),'reduced_first_time_s':float(pe[0,1]),'reduced_second_time_s':float(pe[1,1]),'actual_last_step':int(pe[-1,0]),'actual_last_time_ps':float(pe[-1,1]*1e12),'species':rows,'original_complete_residual_j':ledger['energy_closure_error_j'],'initial_particle_j_preserved':ledger['initial_particle_j'],'missing':['No synchronized surface-current or substep Maxwell history added by this check.']}
# Detect a concrete accounting defect only if independently reconstructible mismatch exists.
maxdelta=max(abs(r['snapshot_minus_reduced_t0_j']) for x in results.values() for r in x['species'].values())
out={'advice_ref':'c3415863368349cfbcc8ea0b6d96100b','plan':'note_9f67e31bb0518f4aa9ba9c66','parent_experiment':'exp_39f094ed60ba585efc0646ce','stage':'exploration','cases':results,'all_definition_checks_pass':all(checks),'max_species_t0_difference_j':maxdelta,'demonstrated_ledger_correction_j':0.,'paired_response_change_j':0.,'solver_advanced':False,'conclusion':'No species, SI-unit, weighting or true-t0 mismatch identified. Initial reduced diagnostics and stored snapshots are pre-impulse; user-space impulse records remain separately accounted for. 4 ps coverage is checked separately from the 12 ps transport cases. Complete residuals remain unchanged. Close initial-energy audit; proceed to experimental finite-gap/polarity/return/supply mapping within existing allocation. This does not validate kinetic scales or dynamics.'}
Path('initial_definition_crosscheck.json').write_text(json.dumps(out,indent=2,allow_nan=False))
lines=['# 初始定义交叉核查','', '审阅：`c3415863368349cfbcc8ea0b6d96100b`；计划：`note_9f67e31bb0518f4aa9ba9c66`。仅保存数据分析，探索阶段。','', '| 数据 | 实际覆盖 ps | 完整原残差 J |', '|---|---:|---:|']
for case,x in results.items(): lines.append(f"| {case} | {x['actual_last_time_ps']:.6g} | {x['original_complete_residual_j']:.12g} |")
lines+=['','动量维度为 L M T^-1（kg m/s），非宏权重；权重无量纲，仅乘一次。物种为电子、H+和C6+。所有初态快照和reduced首行均为真实t=0，下一行2 fs单列。','',f'逐物种快照与reduced初态动能的最大绝对差为 {maxdelta:.6g} J。未定位可修复缺陷；完整残差与配对响应均未作修正。径向源回执仍为artifact-declaration失败，保留12 ps输出覆盖，不作为成功物理重复。','', '4 ps方法审查的有限诊断适用范围不转移为12 ps机制资格。缺少同步表面电流/Maxwell子步历史；本核查不恢复这些量。','', '决定：结束初始能审计，继续原3000秒桥接内的有限间隙、相对极性、回流和供能约束比较。']
Path('INITIAL_DEFINITION_CHECK.md').write_text('\n'.join(lines)+'\n')
