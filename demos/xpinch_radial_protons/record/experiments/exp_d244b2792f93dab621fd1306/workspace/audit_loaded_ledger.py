import json
from pathlib import Path
import numpy as np
import h5py
p=Path('ledger_audit_inputs')
r=json.loads((p/'diagnostic_result.json').read_text());s=json.loads((p/'sample_coverage.json').read_text());w=json.loads((p/'particle_work.json').read_text())
fe=np.loadtxt(p/'raw/reduced/field_energy.txt');pe=np.loadtxt(p/'raw/reduced/particle_energy.txt');pf=np.loadtxt(p/'raw/reduced/poynting.txt')
weights=np.array([v['statistical_weight'] for v in w]);dk=np.array([v['final_k_j']-v['initial_k_j'] for v in w]);works=np.array([[v[k] for k in ['wr_j','wphi_j','wz_j']] for v in w]);err=works.sum(axis=1)-dk
field_export=[]
for step in [0,2000]:
 with h5py.File(p/f'raw/fields/fields/openpmd_{step:06d}.h5') as h:
  group=h[f'data/{step}/fields'];e=sum(np.sum(group['E'][k][...]**2) for k in 'xyz')*0.5*8.8541878128e-12*(3.125e-5)**3;b=sum(np.sum(group['B'][k][...]**2) for k in 'xyz')*0.5/1.25663706212e-6*(3.125e-5)**3
  native=float(fe[0 if step==0 else -1,2]);field_export.append({'step':step,'exported_cell_center_energy_j':float(e+b),'native_yee_energy_j':native,'export_minus_native_j':float(e+b-native)})
res=float(fe[-1,2]+pe[-1,2]+r['absorbed_energy_j']+pf[-1,8:14].sum()-r['initial_total_j']);gain=float(pe[-1,4]-pe[0,4])
o={'source_experiment':'exp_f96f105d9f0eed20b0f5f3ad','advice_ref':'493fad68d4274451b4cc4fbbd0da94c9','actual_end_ns':float(fe[-1,1]*1e9),'actual_steps':int(fe[-1,0]),'finite':bool(np.isfinite(fe).all() and np.isfinite(pe).all() and np.isfinite(pf).all()),'closure_residual_j':res,'hydrogen_gain_j':gain,'abs_residual_over_hydrogen_gain':abs(res)/gain,'weighted_work_l1_relative_error':float(np.sum(weights*abs(err))/np.sum(weights*abs(dk))),'sample_estimated_work_components_j':(weights[:,None]*works).sum(axis=0).tolist(),'sample_estimated_delta_k_j':float(weights@dk),'sample_estimated_work_error_j':float(weights@err),'sample_weight_relative_error':s['estimated_population_weight']/s['population_weight']-1,'sample_radius_relative_error':s['radius_relative_difference'],'effective_sample_n':s['effective_sample_n'],'flux_faces_j':dict(zip(['xlo','ylo','zlo','xhi','yhi','zhi'],pf[-1,8:14].tolist())),'periodic_z_net_flux_j':float(pf[-1,10]+pf[-1,13]),'export_field_integrals':field_export,'field_integral_limitation':'openPMD fields are already cell-centered: no duplicated nodal planes. Squaring exported interpolation is not the native staggered Yee energy. Native initial physical-volume integration from repaired_hooks uses half weights on nodal boundary planes; no final staggered arrays were retained, so final nodal re-integration is unavailable in this receipt. Export-native difference is not electrode work.','wall_seconds':r['wall_seconds'],'stepping_seconds':r['stepping_seconds'],'long_pair_linear_stepping_seconds':r['stepping_seconds']*150,'qualification':'diagnostic exploration; no subtraction of pure-field residual and no mechanism attribution'}
Path('loaded_ledger_audit.json').write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
