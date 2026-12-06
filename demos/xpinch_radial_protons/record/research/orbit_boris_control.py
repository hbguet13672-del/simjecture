"""Independent drift/rotate/drift relativistic Boris control of finite-gap scan.
Static magnetic field only. First boundary event refined by partial-step bisection.
Input scan_result.json and scan_table.json are frozen original evidence outputs.
"""
import json, math, time
from pathlib import Path
from finite_gap_orbits import integrate
C=299792458.; Q=1.602176634e-19; M=1.67262192595e-27; MU=1.25663706212e-6

def boris(p,dt,uniform=None):
 a=p['a_um']*.001; b=MU*p['I_kA']*1e3*p['sign']/(2*math.pi)
 g=1+p['K_MeV']*1e6*Q/(M*C*C); p0=M*C*math.sqrt((g-1)*(g+1)); v=p0/(g*M)*1e-6
 x=a*p['r_over_a']; z=p['L_mm']*p['z_fraction']; ux=0.;uz=1.;t=0.;maxang=0.;ce=0.;ee=0.
 def az(x):
  r=abs(x)
  return -b*(r*r/(2*a*a) if r<=a else .5+math.log(r/a))
 canon0=uz+Q*az(x)/p0
 def step(x,z,ux,uz,h):
  xm=x+.5*h*v*ux;zm=z+.5*h*v*uz
  by=uniform if uniform is not None else b*(xm*1e-3)/max((xm*1e-3)**2,(a*1e-3)**2)
  tau=Q*by/(g*M)*h*1e-9*.5
  cs=(1-tau*tau)/(1+tau*tau);sn=2*tau/(1+tau*tau)
  unx=cs*ux-sn*uz;unz=sn*ux+cs*uz
  return xm+.5*h*v*unx,zm+.5*h*v*unz,unx,unz
 event='timeout';first_turn=None; prevuz=uz
 while t<1.-1e-14:
  h=min(dt,1.-t); old=(x,z,ux,uz); new=step(*old,h)
  def label(s):
   if s[1]<=0:return 'lower_electrode'
   if s[1]>=p['L_mm']:return 'upper_electrode'
   if abs(s[0])>=5:return 'radial_boundary'
   return None
  ev=label(new)
  if ev:
   lo=0.;hi=h
   for _ in range(42):
    mid=(lo+hi)*.5
    if label(step(*old,mid)):hi=mid
    else:lo=mid
   h=hi;new=step(*old,h);event=label(new) or ev
  x,z,ux,uz=new;t+=h
  ang=math.degrees(math.atan2(abs(ux),uz));maxang=max(maxang,ang)
  if first_turn is None and prevuz*uz<0:
   # Bisection of momentum zero within the already accepted step.
   lo=0.;hi=h
   for _ in range(35):
    mid=(lo+hi)/2
    if step(*old,mid)[3]*prevuz>0:lo=mid
    else:hi=mid
   st=step(*old,(lo+hi)/2);first_turn={'t_ns':t-h+(lo+hi)/2,'z_mm':st[1]}
   maxang=max(maxang,90.)
  prevuz=uz
  ee=max(ee,abs(ux*ux+uz*uz-1))
  if uniform is None:ce=max(ce,abs(uz+Q*az(x)/p0-canon0))
  if ev:break
 return dict(event=event,end_ns=t,end_x_mm=x,end_z_mm=z,exit_angle_deg=ang,max_angle_deg=maxang,canonical_error=ce,momentum_norm_error=ee,first_turn=first_turn)

def main():
 start=time.monotonic();s=json.loads(Path('scan_result.json').read_text());rows=json.loads(Path('scan_table.json').read_text())
 selected={r['case_id']:r for r in s['controls']}
 for r in sorted(rows,key=lambda r:r['canonical_error'],reverse=True)[:4]:selected[r['case_id']]=r
 out=[]
 for cid,p in selected.items():
  ref,_=integrate(p,rtol=2e-14)
  runs=[boris(p,h) for h in [5e-5,2.5e-5,1.25e-5]]
  out.append({'case_id':cid,'parameters':p,'refined_dop853':ref,'boris':runs,'event_matches':all(r['event']==ref['event'] for r in runs),'fine_angle_difference_deg':abs(runs[-1]['exit_angle_deg']-ref['exit_angle_deg']),'half_angle_difference_deg':abs(runs[-1]['exit_angle_deg']-runs[-2]['exit_angle_deg']),'fine_position_difference_um':1000*math.hypot(runs[-1]['end_x_mm']-ref['end_x_mm'],runs[-1]['end_z_mm']-ref['end_z_mm'])})
  Path('boris_progress.json').write_text(json.dumps({'completed_cases':len(out),'total_cases':len(selected),'wall_seconds':time.monotonic()-start}))
 # Analytic tests use boundaries far beyond the 1ns window, a zero field and a constant 1T field.
 p=dict(I_kA=0.,a_um=30.,K_MeV=3.,L_mm=1000.,r_over_a=0.,z_fraction=.5,sign=1)
 zero=boris(p,1e-4); uni=boris(p,1e-4,uniform=1.)
 g=1+3e6*Q/(M*C*C);v=C*math.sqrt(1-1/g**2)*1e-6; om=Q/(g*M)*1e-9
 # Uniform case crosses radial boundary if long enough; compare at actual end time.
 t=uni['end_ns'];xe=v/om*(math.cos(om*t)-1);ze=500+v/om*math.sin(om*t)
 result={'completed':True,'cases':len(out),'event_all_match':all(r['event_matches'] for r in out),'max_fine_angle_difference_deg':max(r['fine_angle_difference_deg'] for r in out),'max_half_angle_difference_deg':max(r['half_angle_difference_deg'] for r in out),'max_fine_position_difference_um':max(r['fine_position_difference_um'] for r in out),'max_boris_fine_canonical_error':max(r['boris'][-1]['canonical_error'] for r in out),'max_boris_norm_error':max(r['boris'][-1]['momentum_norm_error'] for r in out),'max_refined_canonical_error':max(r['refined_dop853']['canonical_error'] for r in out),'zero_position_error_um':1000*math.hypot(zero['end_x_mm'],zero['end_z_mm']-(500+v*zero['end_ns'])),'uniform_position_error_um':1000*math.hypot(uni['end_x_mm']-xe,uni['end_z_mm']-ze),'controls':out,'wall_seconds':time.monotonic()-start,'limitations':['Static E=0 prescribed field; does not generate proton energy.','Original full-scan tolerance failure remains retained; selected refinements do not certify every unrefined case.','Infinite absorbing planes; no return current or realistic electrodes.']}
 Path('boris_result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 print(json.dumps({k:v for k,v in result.items() if k!='controls'}))
if __name__=='__main__':main()
