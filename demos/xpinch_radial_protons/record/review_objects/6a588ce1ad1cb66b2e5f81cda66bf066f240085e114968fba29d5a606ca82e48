"""Receipt-bound synthesis following revised advice d59a889559294dc9b59b884a2c49e3de.
No new trajectories or retrospective physical acceptance criterion.
"""
import json, math, hashlib
from pathlib import Path
from collections import defaultdict, Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=json.loads(Path('cold_axial_table.json').read_text())
base=json.loads(Path('cold_axial_result.json').read_text())
boris=json.loads(Path('axial_boris_checked.json').read_text())
def qualifies(r):
 return r['event']=='radial_boundary' and r['end_energy_mev']>=1 and 60<=r['exit_angle_deg']<=120

def span(rs,k):
 return [min(r[k] for r in rs),max(r[k] for r in rs)] if rs else None

def summary(rs):
 es=[r for r in rs if qualifies(r)]
 return dict(cases=len(rs),events=dict(Counter(r['event'] for r in rs)),mev_radial=len(es),escape_ids=[r['case_id'] for r in es],escape_energy_mev=span(es,'end_energy_mev'),escape_angle_deg=span(es,'exit_angle_deg'),escape_time_ns=span(es,'end_ns'),escape_z_mm=span(es,'end_z_mm'),escape_initial_r_um=span([dict(r,initial_r_um=r['a_um']*r['r_over_a']) for r in es],'initial_r_um'),escape_axial_work_mev=span(es,'axial_work_mev'),max_abs_radial_work_mev=max(abs(r['radial_work_mev']) for r in rs),max_work_error=max(r['work_error'] for r in rs))
# Group by the frozen independent variables; no weighting of the chosen scan points.
groups=[]
for sign in [-1,1]:
 for profile,sigma in sorted(set((r['profile'],r['sigma_um']) for r in rows)):
  rs=[r for r in rows if r['sign']==sign and r['profile']==profile and r['sigma_um']==sigma]
  groups.append(dict(sign=sign,profile=profile,sigma_um=sigma,**summary(rs)))
fullgroups=[]
keys=['sign','profile','sigma_um','I_kA','a_um','z0_mm']
g=defaultdict(list)
for r in rows:g[tuple(r[k] for k in keys)].append(r)
for key,rs in sorted(g.items()):fullgroups.append(dict(zip(keys,key),**summary(rs)))
worst=max(boris['controls'],key=lambda r:r['boris'][-1]['potential_error'])
errs=[r['potential_error'] for r in worst['boris']]
ratios=[errs[i]/errs[i+1] for i in range(2)]
orders=[math.log(v,2) for v in ratios]
conv=dict(case_id=worst['case_id'],parameters=worst['parameters'],event=worst['boris'][-1]['event'],dt_ns=boris['dt_ns'],potential_error_normalized_to_3mev=errs,potential_error_ev=[v*3e6 for v in errs],halving_ratios=ratios,observed_orders=orders,finest_endpoint_energy_error_ev=worst['energy_error_mev']*1e6,finest_angle_error_deg=worst['angle_error_deg'],finest_position_error_um=worst['position_error_um'],note='Maximum along trajectory differs from endpoint error. No potential_error threshold was frozen; finest work and event/angle/position controls meet existing thresholds. No extra orbit rerun justified by these values.')
es=[r for r in rows if qualifies(r)]
result=dict(advice_ref='d59a889559294dc9b59b884a2c49e3de',source_experiments=['exp_35f0f72c478f6347343b4c04','exp_d01b413d3cf6bc0069e4f12d'],hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['cold_axial_table.json','cold_axial_result.json','axial_boris_checked.json']},all=summary(rows),polarity={str(sign):summary([r for r in rows if r['sign']==sign]) for sign in [-1,1]},profile_groups=groups,full_groups=fullgroups,worst_potential_control=conv,event_all_match=boris['event_all_match'],max_angle_error_deg=boris['max_angle_error_deg'],max_position_error_um=boris['max_position_error_um'],max_fine_work_error=boris['max_fine_work_error'],parallel_mev_radial=sum(qualifies(r) for r in rows if r['sign']==1),reverse_mev_radial=len(es),work_error=base['work_error'],scope='Static prescribed Btheta and one-dimensional Ez; 3 MV external potential; no Er or plasma feedback. Signs refer to I relative to +Ez. Grid counts are existence witnesses, never probabilities or continuous-domain exclusions.')
Path('axial_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for sign,col,label in [(-1,'tab:orange','opposite I and Ez'),(1,'tab:blue','parallel I and Ez')]:
 rr=[r for r in rows if r['sign']==sign]
 ax[0].scatter([r['exit_angle_deg'] for r in rr],[r['end_energy_mev'] for r in rr],s=12,alpha=.55,c=col,label=label)
ax[0].scatter([r['exit_angle_deg'] for r in es],[r['end_energy_mev'] for r in es],s=45,facecolors='none',edgecolors='black',label='radial first-exit witnesses')
ax[0].axvspan(60,120,alpha=.08,color='green');ax[0].axhline(1,color='gray',lw=.8)
ax[0].set(xlabel='Momentum angle to +z (deg)',ylabel='First-event kinetic energy (MeV)',title='320 conditional prescribed-field orbits');ax[0].legend(fontsize=7)
ax[1].loglog(boris['dt_ns'],errs,'o-',label='Maximum potential residual / 3 MeV')
ax[1].loglog(boris['dt_ns'],[errs[-1]*(t/boris['dt_ns'][-1])**2 for t in boris['dt_ns']],'--',label='Second-order reference')
ax[1].set(xlabel='Boris dt (ns)',ylabel='Dimensionless residual',title=f'Worst potential residual, case {worst["case_id"]}')
ax[1].legend(fontsize=7);fig.savefig('axial_summary.png',dpi=180)
print(json.dumps({k:result[k] for k in ['parallel_mev_radial','reverse_mev_radial','work_error','worst_potential_control']},ensure_ascii=False))
