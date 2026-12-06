"""Receipt-bound postprocessing; advice f46424145a3d44c69643839492d253e4 revise.
No integration or changed thresholds. Audit all 28 existing Boris witnesses.
"""
import json, hashlib, math
from pathlib import Path
import numpy as np
b=json.loads(Path('axial_boris_checked.json').read_text())
s=json.loads(Path('cold_axial_table.json').read_text())
rows=[]
for x in b['controls']:
 p=x['parameters']; q=x['boris'][-1]
 if p['event']!='radial_boundary' or p['end_energy_mev']<1 or not 60<=p['exit_angle_deg']<=120:continue
 ux,uz=q['end_u']; g=math.sqrt(1+ux*ux+uz*uz)
 rows.append(dict(case_id=x['case_id'],relative_polarity=p['sign'],event=q['event'],x_mm=q['end_x_mm'],ux=ux,x_dot_u_mm=q['end_x_mm']*ux,radial_velocity_m_s=math.copysign(1,q['end_x_mm'])*299792458*ux/g,end_energy_mev=q['end_energy_mev'],axial_work_mev=q['axial_work_mev'],radial_work_mev=0.,work_error=q['work_error']))
assert len(rows)==28
assert all(q['event']=='radial_boundary' and q['x_dot_u_mm']>0 for q in rows)
r=dict(advice_ref='f46424145a3d44c69643839492d253e4',source_receipts=['exp_35f0f72c478f6347343b4c04','exp_d01b413d3cf6bc0069e4f12d'],witnesses=len(rows),all_outward=all(q['x_dot_u_mm']>0 for q in rows),all_reverse=all(q['relative_polarity']==-1 for q in rows),min_radial_velocity_m_s=min(q['radial_velocity_m_s'] for q in rows),max_witness_work_error=max(q['work_error'] for q in rows),full_scan_work_error=max(q['work_error'] for q in s),radial_work_mev=0.,explanation='sign denotes I relative to positive Ez. Ex=Ey=0 by model definition, Wr=0 exactly. Radial momentum arises from v cross B; does not establish field source or experimental feasibility.',analytic_controls=b['analytic_controls'],rows=rows,hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['axial_boris_checked.json','cold_axial_table.json']})
Path('axial_event_audit.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False))
