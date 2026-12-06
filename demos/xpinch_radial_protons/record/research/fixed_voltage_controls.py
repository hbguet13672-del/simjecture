"""Independent controls for frozen fixed_voltage_transport. No physical repetitions."""
import json,time,math
from pathlib import Path
from finite_return import solve
from voltage_boris import boris

def qualifies(r):return r['event']=='radial_boundary' and r['energy_mev']>=3.15 and 60<=r['angle_deg']<=120

def main():
 start=time.monotonic();refs=json.loads(Path('voltage_inputs/voltage_pair.json').read_text())['rows']
 ps=[r['parameters'] for r in refs];dts=[2e-5,1e-5,5e-6]
 runs=[boris(ps,refs,dt) for dt in dts];checks=[]
 for i,r in enumerate(refs):
  half,_=solve(ps[i],'closed',R=5.,H=5.,geometry='cone',step=.00025)
  seq=[v[i] for v in runs];fine=seq[-1]
  ae=[abs(v['angle_deg']-r['angle_deg']) for v in seq];pe=[1000*math.hypot(v['end_x_mm']-r['end_x_mm'],v['end_z_mm']-r['end_z_mm']) for v in seq]
  check=dict(case_id=r['case_id'],voltage_mv=r['voltage_mv'],reference=r,boris=seq,dop_half=half,angle_errors_deg=ae,position_errors_um=pe,dop_half_angle_error_deg=abs(half['angle_deg']-r['angle_deg']),dop_half_position_error_um=1000*math.hypot(half['end_x_mm']-r['end_x_mm'],half['end_z_mm']-r['end_z_mm']),fine_work_error=fine['work_error'],fine_energy_error_mev=abs(fine['energy_mev']-r['energy_mev']),classification_match=all(v['event']==r['event'] and qualifies(v)==qualifies(r) for v in seq+[half]))
  check['pass']=check['classification_match'] and ae[-1]<.2 and pe[-1]<2 and fine['work_error']<1e-7 and check['dop_half_angle_error_deg']<.2 and check['dop_half_position_error_um']<2
  checks.append(check)
 # zero_e preserves exactly the same B, initial state, loss surfaces and window.
 zeros=boris(ps,refs,5e-6,mode='zero_e');zero_checks=[]
 for i,r in enumerate(refs):
  p=dict(ps[i],voltage_mv=0.)
  z,_=solve(p,'closed',R=5.,H=5.,geometry='cone',step=.00025,em=True)
  b=zeros[i]
  zero_checks.append(dict(case_id=r['case_id'],parent_voltage_mv=r['voltage_mv'],initial_energy_mev=1e-5,magnetic_sign=p['sign'],current_ka=p['I_kA'],return_radius_mm=5.,closure_length_mm=5.,dop=z,boris=b,energy_drift_mev=max(abs(z['energy_mev']-1e-5),abs(b['energy_mev']-1e-5)),wz_abs_mev=max(abs(z['wz_mev']),abs(b['wz_mev'])),event_match=z['event']==b['event'],position_error_um=1000*math.hypot(z['end_x_mm']-b['end_x_mm'],z['end_z_mm']-b['end_z_mm']),angle_error_deg=abs(z['angle_deg']-b['angle_deg'])))
 zero_pass=all(r['energy_drift_mev']<1e-8 and r['wz_abs_mev']==0 and r['event_match'] for r in zero_checks)
 out=dict(dt_ns=dts,checks=checks,zero_e_checks=zero_checks,controls_pass=all(r['pass'] for r in checks) and zero_pass,zero_pass=zero_pass,max_fine_angle_error_deg=max(r['angle_errors_deg'][-1] for r in checks),max_fine_position_error_um=max(r['position_errors_um'][-1] for r in checks),max_fine_work_error=max(r['fine_work_error'] for r in checks),max_dop_half_angle_error_deg=max(r['dop_half_angle_error_deg'] for r in checks),max_dop_half_position_error_um=max(r['dop_half_position_error_um'] for r in checks),max_zero_energy_drift_mev=max(r['energy_drift_mev'] for r in zero_checks),wall_seconds=time.monotonic()-start,scope='Exploratory numerical controls of prescribed static fields only. Boris has independent field evaluation and drift/rotate electric-work accumulation. u=p/(mp*c). Zero E has identical 10eV initial energy and unchanged nonzero B. No new initial-state scan or experimental field generation claim.')
 Path('voltage_controls.json').write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in out.items() if k not in ['checks','zero_e_checks']}))
if __name__=='__main__':main()
