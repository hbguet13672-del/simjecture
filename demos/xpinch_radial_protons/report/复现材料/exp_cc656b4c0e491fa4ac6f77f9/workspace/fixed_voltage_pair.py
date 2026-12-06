"""Fixed case1, case5, case229; advice f0cf3832b5dd43568a1c8a586a7376fb revised.
Conditional kinematic reachability only. mm/ns/u=p/(mp*c)/MeV.
No new initial-state scan. Frozen closed return R=H=5 mm, conical losses.
"""
import json,time,hashlib
from pathlib import Path
import numpy as np
from finite_return import solve

def qualifies(r):
 return r['event']=='radial_boundary' and r['energy_mev']>=3.15 and 60<=r['angle_deg']<=120

def main():
 start=time.monotonic()
 params=json.loads(Path('timing_inputs/axial_table.json').read_text())
 old=json.loads(Path('return_inputs/return_summary.json').read_text())['rows']
 oldtr=np.load('return_inputs/return_traces.npz')
 rows=[];traces={}
 for cid in [1,5,229]:
  for voltage in [3.,3.3]:
   p=dict(params[cid],voltage_mv=voltage)
   assert p['case_id']==cid and p['sigma_um']==10 and p['z0_mm']==.001
   reuse=next((r for r in old if r['case_id']==cid and r['kind']=='closed' and r['return_radius_mm']==5. and r['closure_length_mm']==5. and r['geometry']=='cone'),None) if voltage==3 else None
   if reuse is not None:
    row=dict(reuse);key=f'case{cid}_closed_R5.0_H5.0_cone';ts=oldtr[key+'_t'];ys=oldtr[key+'_y']
    row['source_experiment']='exp_f4f5ee67554740b0487d6171';row['reused']=True
   else:
    row,(ts,ys)=solve(p,'closed',R=5.,H=5.,geometry='cone')
    row['source_experiment']='this_receipt';row['reused']=False
   row.update(voltage_mv=voltage,parameters=p,initial_energy_mev=1e-5,qualifies_315=qualifies(row),aperture_loss='aperture' in row['event'],conductor_loss='electrode' in row['event'],axis_crossed=bool(np.any(ys[0]<0)),trace_initial_energy_mev=float(__import__('axial_cold_start').energy(ys[2,0],ys[3,0])))
   assert abs(row['trace_initial_energy_mev']-1e-5)<1e-14
   key=f'case{cid}_V{voltage:.1f}'
   traces[key+'_t_ns']=ts;traces[key+'_state']=ys
   rows.append(row)
 out=dict(rows=rows,qualifying_33=sum(r['qualifies_315'] for r in rows if r['voltage_mv']==3.3),wall_seconds=time.monotonic()-start,reference_threshold_mev=3.15,threshold_reference='Shot3366 upstream of stated Al and HD-V2 stack; no duplicate subtraction. Experimental uncertainty not supplied.',advice_ref='f0cf3832b5dd43568a1c8a586a7376fb revise',scope='Conditional prescribed-field transport only; conical surfaces terminate trajectories. Ez does not obey conducting-cone boundary potentials. Actual return current, local field generation and circuit dynamics unresolved. Axis crossings retained; no initial-state scan.',input_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['timing_inputs/axial_table.json','return_inputs/return_summary.json','return_inputs/return_traces.npz']})
 Path('voltage_pair.json').write_text(json.dumps(out,indent=2,allow_nan=False));np.savez_compressed('voltage_traces.npz',**traces)
 print(json.dumps({k:v for k,v in out.items() if k not in ['rows','input_sha256']}))
if __name__=='__main__':main()
