"""Read-only independent consistency check; no trajectory integration or field solver."""
import hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path('timing_inputs');receipt=json.loads((base/'source_receipt.json').read_text())
timing=json.loads(Path('orbit_timing.json').read_text());table=json.loads((base/'axial_table.json').read_text());byid={r['case_id']:r for r in table}
hashes={n:hashlib.sha256((base/n).read_bytes()).hexdigest() for n in ['axial_cold_start.py','axial_table.json','axial_traces.npz']}
identity=receipt['id']==timing['source_experiment'] and all(h==receipt['artifacts'][n]['sha256']==timing['source_sha256'][n] for n,h in hashes.items())
z=np.load(base/'axial_traces.npz');ids=sorted(int(n.split('_')[1]) for n in z.files if n.endswith('_state'))
selected=sorted(r['case_id'] for r in table if r['end_energy_mev']>=1 and r['event']=='radial_boundary' and 60<=r['exit_angle_deg']<=120)
# Physical constants and relativistic kinetic energy computed directly, without importing solver.
rest=1.67262192595e-27*299792458.**2/(1e6*1.602176634e-19)
rows=[]
def bracket(t,v,threshold):
 hit=np.flatnonzero(v>=threshold)
 if len(hit)==0:return None
 i=int(hit[0]);return [float(t[max(0,i-1)]),float(t[i])]
fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
for cid in ids:
 t=z[f'case_{cid}_t_ns']*1e3;y=z[f'case_{cid}_state'];u2=y[2]**2+y[3]**2;k=rest*u2/(np.sqrt(1+u2)+1);angle=np.degrees(np.arctan2(np.abs(y[2]),y[3]));r=byid[cid]
 tb=bracket(t,k,.9*k[-1]);ab=bracket(t,angle,60.);delay=None if tb is None or ab is None else [ab[0]-tb[1],ab[1]-tb[0]]
 w=y[4];k0=r['initial_energy_mev'];err=np.abs(k-k0-w)
 row={'case_id':cid,'selected':cid in selected,'finite':bool(np.isfinite(y).all() and np.isfinite(t).all()),'time_increasing':bool(np.all(np.diff(t)>0)), 'delay_interval_ps':delay,'t90_interval_ps':tb,'t60_interval_ps':ab,'endpoint_k_error_mev':float(abs(k[-1]-r['end_energy_mev'])),'endpoint_time_error_ps':float(abs(t[-1]-1000*r['end_ns'])),'endpoint_position_error_um':float(1000*np.hypot(y[0,-1]-r['end_x_mm'],y[1,-1]-r['end_z_mm'])),'endpoint_angle_error_deg':float(abs(angle[-1]-r['exit_angle_deg'])),'endpoint_wz_error_mev':float(abs(w[-1]-r['axial_work_mev'])),'max_independent_work_error_mev':float(err.max()),'work_history_available':True}
 rows.append(row)
 if cid in [1,2,9,5]:
  axes[0].plot(t,w,label=f'case {cid}, sign={r["sign"]}');axes[1].plot(t,err,label=f'case {cid}')
axes[0].set(xlabel='Actual time (ps)',ylabel='Recorded axial electric work Wz (MeV)');axes[0].legend(fontsize=8);axes[1].set(xlabel='Actual time (ps)',ylabel='|K - K0 - Wz| (MeV)',yscale='log');axes[1].legend(fontsize=8)
for a in axes:a.grid(alpha=.2)
fig.suptitle('Exploratory retained-data check | exp_35f0f72c478f6347343b4c04\nWz is an independently integrated state, not inferred from delta K; Er=0 prescribed model')
fig.savefig('retained_work_history.png',dpi=150);plt.close(fig)
sel=[r for r in rows if r['selected']];lower=min(r['delay_interval_ps'][0] for r in sel);allvalid=all(r['finite'] and r['time_increasing'] for r in rows)
out={'source_experiment':receipt['id'],'parent_analysis':'exp_0deb5e55e360859f26dae706','source_sha256':hashes,'source_identity_pass':identity,'all_saved_checked':len(ids),'selected_table_ids':selected,'selected_saved_ids':[r['case_id'] for r in sel],'missing_selected_ids':sorted(set(selected)-set(ids)),'all_saved_valid':allvalid,'selected_min_delay_lower_ps':lower,'max_endpoint_k_error_mev':max(r['endpoint_k_error_mev'] for r in rows),'max_independent_work_error_mev':max(r['max_independent_work_error_mev'] for r in rows),'max_endpoint_angle_error_deg':max(r['endpoint_angle_error_deg'] for r in rows),'max_endpoint_position_error_um':max(r['endpoint_position_error_um'] for r in rows),'max_endpoint_time_error_ps':max(r['endpoint_time_error_ps'] for r in rows),'separated_for_saved_subset':bool(identity and allvalid and len(sel)==3 and lower>10 and max(r['endpoint_k_error_mev'] for r in rows)<1e-6),'ensemble_separation_unknown':bool(set(selected)-set(ids)),'rows':rows,'limitations':['No new physical repetition or solver run.','No claim about missing 25 histories.','First 60 degrees is a turning proxy, not the onset of magnetic deflection.','Threshold brackets assume no missed transient excursion between retained points; they are not certified continuous-root or integration error bounds.','Independent Wz state exists in the source, but experimental work and self-generated fields remain unknown.']}
Path('timing_verification.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print(json.dumps({k:out[k] for k in ['source_identity_pass','all_saved_checked','all_saved_valid','selected_min_delay_lower_ps','separated_for_saved_subset','ensemble_separation_unknown','max_independent_work_error_mev']}))
