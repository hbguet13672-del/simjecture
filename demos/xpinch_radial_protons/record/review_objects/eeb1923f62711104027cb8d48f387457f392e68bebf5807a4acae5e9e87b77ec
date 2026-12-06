"""Existing data only. Shot-specific necessary energy; no orbit integration."""
import json, math, hashlib
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from axial_cold_start import gained
T=3.15;K0=1e-5
params=json.loads(Path('timing_inputs/axial_table.json').read_text())
rows=json.loads(Path('return_inputs/return_summary.json').read_text())['rows']
out=[]
for r in rows:
 p=params[r['case_id']];k=r['energy_mev'];z=r['end_z_mm'];v=p.get('voltage_mv',3.);remaining=None;bound=None
 if p['profile']=='gaussian':
  sig=p['sigma_um']*.001;zc=p['z0_mm']+3*sig;norm=ndtr((2.5-zc)/sig)-ndtr(-zc/sig)
  remaining=float(v*ndtr((zc-z)/sig)/norm);bound=k+remaining
 out.append(dict(r,voltage_mv=v,profile=p['profile'],sigma_um=p['sigma_um'],z0_mm=p['z0_mm'],minimum_additional_net_work_mev=max(0,T-k),remaining_original_ez_upper_mev=remaining,maximum_energy_original_ez_mev=bound,energy_ledger_error_mev=abs(k-K0-r['wz_mev']),eligible_first_escape=bool(r['survives'])))
sur=[r for r in out if r['eligible_first_escape']];bs=[r['maximum_energy_original_ez_mev'] for r in sur if r['maximum_energy_original_ez_mev'] is not None]
assert len(bs)==len(sur)
result=dict(shot=3366,paper_page='145101-3',paper_text_lines='242-251',threshold_mev=T,threshold_reference='Lower bound on incident/source endpoint energy inferred by paper from passage through 10um Al and 109um HD-V2 to CR-39; not residual kinetic energy at CR-39.',threshold_uncertainty='Not quantified in inspected paper text; caption >3.2MeV not treated as uncertainty.',energy_accounting='K_CR39=Kexit+Wext-L_Al-L_HDV2-Lother. Use paper-inferred 3.15MeV pre-stack bound: Kexit+Wext-Lother>=3.15; do not subtract Al/HDV2 again.',tail_assumptions=['Same prescribed static Gaussian Ez continued beyond 5mm radial proxy with no new fields; electrostatic net work depends only on endpoint z.','Maximum obtained formally at z->+infinity; any actual conductor loss, finite domain, finite time, passive loss or lower endpoint can only lower this bound.','This continuation is a conditional upper bound, not experimentally demonstrated external work.','Uniform-field indefinite continuation has no finite bound and is not counted as experimental supply.'],rows=out,total_rows=len(out),survivors=len(sur),min_shortfall_mev=min(r['minimum_additional_net_work_mev'] for r in sur),max_shortfall_mev=max(r['minimum_additional_net_work_mev'] for r in sur),max_extended_energy_mev=max(bs),minimum_deficit_after_original_tail_mev=T-max(bs),max_ledger_error_mev=max(r['energy_ledger_error_mev'] for r in out),sources={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['klir2026.txt','timing_inputs/axial_table.json','return_inputs/return_summary.json','axial_cold_start.py']},status='exploratory conditional necessary bound; no claim approval',limitations=['No detector acceptance, yield or virtual-source reconstruction.','Only retained specified fields/configurations; no global exclusion of axial acceleration.','No physical Ez availability or source identity inferred.'])
Path('energy_necessity.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(9,4))
for cid in sorted(set(r['case_id'] for r in sur)):
 rr=[r for r in sur if r['case_id']==cid];x=[i for i,r in enumerate(sur) if r['case_id']==cid]
 ax.scatter(x,[r['energy_mev'] for r in rr],label=f'case {cid}: exit K')
 ax.scatter(x,[r['maximum_energy_original_ez_mev'] for r in rr],marker='_',color='black')
ax.axhline(T,color='red',linestyle='--',label='Shot 3366: paper pre-stack bound 3.15 MeV')
ax.set(xlabel='Retained qualifying configuration index (not probability)',ylabel='Proton kinetic energy / MeV',title='Exploratory prescribed-field energy necessity\nSource exp_f4f5ee67554740b0487d6171; black ticks: original Gaussian tail upper bound')
ax.legend(fontsize=8);fig.tight_layout();fig.savefig('energy_necessity.png',dpi=150);plt.close(fig)
print(json.dumps({k:result[k] for k in ['survivors','min_shortfall_mev','max_shortfall_mev','max_extended_energy_mev','minimum_deficit_after_original_tail_mev','max_ledger_error_mev']}))
