"""Same-orbit canonical reconstruction; implements revised advice 9225ba4c9358469cba0a4f751de57318.
No new physical scan, no retrospective certification of unrefined rows.
"""
import json, math
from pathlib import Path
import numpy as np
from finite_gap_orbits import integrate, Q,M,C,MU
s=json.loads(Path('scan_result.json').read_text()); table=json.loads(Path('scan_table.json').read_text()); b=json.loads(Path('boris_checked.json').read_text())
rows=[]
for p in s['controls']:
 row,(t,y)=integrate(p,rtol=2e-13)
 a=p['a_um']*1e-6; bc=MU*p['I_kA']*1e3*p['sign']/(2*math.pi)
 r=np.abs(y[0])*1e-3; r0=p['a_um']*1e-6*p['r_over_a']
 def az(r):return -bc*np.where(r<=a,r*r/(2*a*a),.5+np.log(np.maximum(r,a)/a))
 g=1+p['K_MeV']*1e6*Q/(M*C*C);p0=M*C*math.sqrt((g-1)*(g+1))
 uz_from_pz=1+Q*(az(r0)-az(r))/p0
 angle=np.degrees(np.arctan2(np.abs(y[2]),y[3])); reconstructed=np.degrees(np.arccos(np.clip(uz_from_pz,-1,1)))
 rows.append(dict(case_id=p['case_id'],sign=p['sign'],event=row['event'],exit_angle_deg=row['exit_angle_deg'],max_angle_deg=row['max_angle_deg'],end_x_mm=row['end_x_mm'],end_z_mm=row['end_z_mm'],end_ns=row['end_ns'],canonical_error=row['canonical_error'],energy_error=row['energy_error'],reconstruction_angle_error_deg=float(np.max(np.abs(reconstructed-angle)))))
# arccos is ill-conditioned at exactly axial velocity; report that conditioning rather than hide it.
groups=[]
for sign in [1,-1]:
 for refonly in [False,True]:
  rr=[r for r in table if r['sign']==sign and (not refonly or (r['I_kA']==300 and r['a_um']==30 and r['K_MeV']==3 and r['L_mm']==2.5 and r['z_fraction']<.01))]
  groups.append(dict(sign=sign,reference_only=refonly,cases=len(rr),max_angle_deg=max(r['max_angle_deg'] for r in rr),radial_count=sum(r['event']=='radial_boundary' and 60<=r['exit_angle_deg']<=120 for r in rr),max_canonical_error=max(r['canonical_error'] for r in rr)))
result=dict(advice_ref='9225ba4c9358469cba0a4f751de57318',source_experiments=['exp_ffb1942f18a80230a14c836f','exp_0bb914ef0999de2ae185ab44'],groups=groups,selected=rows,max_reconstruction_error_deg=max(r['reconstruction_angle_error_deg'] for r in rows),selected_max_canonical_error=max(r['canonical_error'] for r in rows),full_scan_canonical_pass=s['canonical_error']<1e-7,boris_event_all_match=b['event_all_match'],boris_angle_error_deg=b['max_fine_angle_difference_deg'],boris_position_error_um=b['max_fine_position_difference_um'],radial_electric_work_J=0,limitations=['E=0: preassigned energy; no physical acceleration mechanism established.','Canonical reconstruction shares the static field model and is not an independent integrator.','Arccos reconstruction ill-conditioned near 0 and 180 deg.','Only selected trajectories refined; original full scan failure retained.','Sign=+1 means current parallel to initial positive proton momentum; sign=-1 antiparallel.'])
Path('orbit_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
