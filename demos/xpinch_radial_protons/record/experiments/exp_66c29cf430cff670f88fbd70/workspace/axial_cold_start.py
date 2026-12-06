"""Review a8af2751f4ec401cb7d6e8462ebeea7a: conditional cold-start reachability.
Prescribed STATIC Ez(z), Btheta(x); no field-generation inference.
Units x,z mm; time ns; momentum p/(mp c); accumulated W in MeV.
"""
import json,math,time,itertools
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ndtr
C=299792458.; Q=1.602176634e-19; M=1.67262192595e-27; MU=1.25663706212e-6
REST=M*C*C/(1e6*Q); L=2.5

def fields(p,x,z):
 a=p['a_um']*.001; b=MU*p['I_kA']*1000*p['sign']/(2*math.pi)
 by=b*x*.001/max((x*.001)**2,(a*.001)**2)
 if p['profile']=='uniform': ez=p.get('voltage_mv',3.)*1e9/L
 else:
  sig=p['sigma_um']*.001; zc=p['z0_mm']+3*sig
  norm=ndtr((L-zc)/sig)-ndtr(-zc/sig)
  ez=p.get('voltage_mv',3.)*1e9*math.exp(-.5*((z-zc)/sig)**2)/(sig*math.sqrt(2*math.pi)*norm)
 return by,ez

def gained(p,z):
 if p['profile']=='uniform':return p.get('voltage_mv',3.)*(np.asarray(z)-p['z0_mm'])/L
 sig=p['sigma_um']*.001;zc=p['z0_mm']+3*sig
 norm=ndtr((L-zc)/sig)-ndtr(-zc/sig)
 return p.get('voltage_mv',3.)*(ndtr((np.asarray(z)-zc)/sig)-ndtr((p['z0_mm']-zc)/sig))/norm

def energy(ux,uz):
 u2=ux*ux+uz*uz
 return REST*u2/(np.sqrt(1+u2)+1)

def integrate(p,rtol=3e-12):
 def rhs(t,y):
  x,z,ux,uz,w=y;g=math.sqrt(1+ux*ux+uz*uz);vx=C*ux/g;vz=C*uz/g
  by,ez=fields(p,x,z); k=Q/M/C*1e-9
  return [vx*1e-6,vz*1e-6,-k*vz*by,k*(ez+vx*by),ez*vz*1e-15]
 def lower(t,y):return y[1]
 def upper(t,y):return L-y[1]
 def outer(t,y):return 5-abs(y[0])
 for f in [lower,upper,outer]:f.terminal=True;f.direction=-1
 k0=1e-5;u0=math.sqrt(k0/REST*(2+k0/REST))
 y0=[p['a_um']*.001*p['r_over_a'],p['z0_mm'],0,u0,0]
 sol=solve_ivp(rhs,(0,1),y0,method='DOP853',rtol=rtol,atol=[1e-13,1e-13,1e-15,1e-15,1e-13],max_step=.0005,events=[lower,upper,outer],dense_output=True)
 ts=np.unique(np.r_[sol.t,(sol.t[1:]+sol.t[:-1])/2]);ys=sol.sol(ts);ks=energy(ys[2],ys[3]);ev='timeout'
 for j,name in enumerate(['lower_electrode','upper_electrode','radial_boundary']):
  if len(sol.t_events[j]):ev=name
 end=ys[:,-1];r=dict(p,success=bool(sol.success),event=ev,end_ns=float(ts[-1]),end_x_mm=float(end[0]),end_z_mm=float(end[1]),exit_angle_deg=math.degrees(math.atan2(abs(end[2]),end[3])),end_energy_mev=float(ks[-1]),initial_energy_mev=k0,axial_work_mev=float(end[4]),radial_work_mev=0.,work_error=float(np.max(abs(ks-k0-ys[4]))/3),potential_error=float(np.max(abs(ks-k0-gained(p,ys[1])))/3),nfev=sol.nfev)
 return r,(ts,ys)

def main():
 start=time.monotonic(); rows=[];traces={}
 combos=itertools.product([260,300],[30,150],[.1,.5,1,2,5],[.001,1.25],[-1,1],['uniform',10.,100/3,500/3])
 for n,(I,a,r,z,s,prof) in enumerate(combos):
  p=dict(I_kA=I,a_um=a,r_over_a=r,z0_mm=z,sign=s,profile='uniform' if prof=='uniform' else 'gaussian',sigma_um=0 if prof=='uniform' else prof,voltage_mv=3.)
  row,tr=integrate(p);row['case_id']=n;rows.append(row)
  if n%40==0:Path('axial_progress.json').write_text(json.dumps(dict(completed_cases=n+1,wall_seconds=time.monotonic()-start)))
 esc=[r for r in rows if r['event']=='radial_boundary' and r['end_energy_mev']>=1 and 60<=r['exit_angle_deg']<=120]
 # Select existence witnesses per polarity/profile plus worst energy errors; do not use scan count as probability.
 selected={}
 for s in [-1,1]:
  for prof in ['uniform','gaussian']:
   candidates=[r for r in esc if r['sign']==s and r['profile']==prof]
   for r in candidates[:3]:selected[r['case_id']]=r
 for r in sorted(rows,key=lambda r:r['work_error'],reverse=True)[:4]:selected[r['case_id']]=r
 for s in [-1,1]:
  for prof in ['uniform','gaussian']:
   r=next(r for r in rows if r['sign']==s and r['profile']==prof);selected[r['case_id']]=r
 for cid,p in selected.items():
  _,tr=integrate(p,rtol=5e-14);traces[f'case_{cid}_t_ns']=tr[0];traces[f'case_{cid}_state']=tr[1]
 result=dict(completed=all(r['success'] for r in rows),cases=len(rows),parallel_mev_radial=sum(r['sign']==1 for r in esc),reverse_mev_radial=sum(r['sign']==-1 for r in esc),work_error=max(r['work_error'] for r in rows),potential_error=max(r['potential_error'] for r in rows),selected=list(selected.values()),escape_examples=esc[:20],wall_seconds=time.monotonic()-start,review_ref='a8af2751f4ec401cb7d6e8462ebeea7a',limitations=['STATIC prescribed fields, externally supplied 3MV, no field-generation claim.','Grid sampling provides existence witnesses, not global exclusion.','Plane absorbing electrodes, no return current, no measured Ez.','Counts are sampled trajectories, not emission probabilities.'])
 Path('axial_table.json').write_text(json.dumps(rows,indent=2,allow_nan=False));Path('axial_result.json').write_text(json.dumps(result,indent=2,allow_nan=False));np.savez_compressed('axial_traces.npz',**traces)
 print(json.dumps({k:v for k,v in result.items() if k not in ['selected','escape_examples']}))
if __name__=='__main__':main()
