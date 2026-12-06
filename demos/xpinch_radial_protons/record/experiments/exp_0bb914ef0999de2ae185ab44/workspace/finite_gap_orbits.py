"""Conditional planar relativistic orbits; E=0, static cylindrical current.
Reviews bfbe6f665d9e459fac513fc3ce07a380, 8dfcbaa76bb7491e98db8a1a7aacfa50 revised.
x,z in mm, t in ns, u=p/p0. Az continuous, Az(0)=0.
No self-consistent generation, collisions, conical electrodes or return-current model.
"""
import json, time, math, itertools, argparse
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
C=299792458.; Q=1.602176634e-19; M=1.67262192595e-27; MU=1.25663706212e-6

def parameters(I,a,K,L,r,zf,sign):
 return dict(I_kA=float(I),a_um=float(a),K_MeV=float(K),L_mm=float(L),r_over_a=float(r),z_fraction=float(zf),sign=int(sign))

def integrate(p,rtol=2e-11):
 I=p['I_kA']*1e3*p['sign']; a=p['a_um']*1e-6; K=p['K_MeV']*1e6*Q
 g0=1+K/(M*C*C); p0=M*C*math.sqrt((g0-1)*(g0+1)); alpha=p0/(M*C)
 vcoef=p0/M*1e-6 # mm/ns per u/gamma
 bcoef=MU*I/(2*math.pi)
 def az(x):
  r=np.abs(np.asarray(x))*1e-3
  return -bcoef*np.where(r<=a,r*r/(2*a*a),.5+np.log(np.maximum(r,a)/a))
 def rhs(t,y):
  x,z,ux,uz=y; xm=x*1e-3
  by=bcoef*xm/max(xm*xm,a*a)
  g=math.sqrt(1+alpha*alpha*(ux*ux+uz*uz)); om=Q*by/(g*M)*1e-9
  return [vcoef*ux/g,vcoef*uz/g,-om*uz,om*ux]
 def lower(t,y):return y[1]
 def upper(t,y):return p['L_mm']-y[1]
 def outer(t,y):return 5-abs(y[0])
 def turn(t,y):return y[3]
 for f in [lower,upper,outer]: f.terminal=True; f.direction=-1
 turn.terminal=False; turn.direction=0
 y0=[p['a_um']*1e-3*p['r_over_a'],p['L_mm']*p['z_fraction'],0,1]
 sol=solve_ivp(rhs,(0,1.),y0,method='DOP853',rtol=rtol,atol=[1e-12,1e-12,1e-13,1e-13],max_step=.002,events=[lower,upper,outer,turn],dense_output=True)
 # Dense samples improve maxima near axis-crossing and turning points; pz zero events exact.
 ts=np.unique(np.r_[sol.t, (sol.t[:-1]+sol.t[1:])/2,sol.t_events[3]])
 ys=sol.sol(ts); u2=ys[2]**2+ys[3]**2
 # Stable kinetic energy: (gamma-1)=alpha^2 |u|^2/(gamma+1).
 gs=np.sqrt(1+alpha**2*u2); krat=alpha**2*u2/((gs+1)*(g0-1))
 canon=ys[3]+Q*az(ys[0])/p0; canon0=1+Q*az(y0[0])/p0
 angles=np.degrees(np.arctan2(np.abs(ys[2]),ys[3])); end=ys[:,-1]
 ev='timeout'
 for j,label in enumerate(['lower_electrode','upper_electrode','radial_boundary']):
  if len(sol.t_events[j]):ev=label
 firstturn=float(sol.t_events[3][0]) if len(sol.t_events[3]) else None
 firstz=float(sol.sol(firstturn)[1]) if firstturn is not None else None
 row=dict(p,success=bool(sol.success),event=ev,end_ns=float(ts[-1]),end_x_mm=float(end[0]),end_z_mm=float(end[1]),exit_angle_deg=float(angles[-1]),max_angle_deg=float(np.max(angles)),energy_error=float(np.max(np.abs(krat-1))),canonical_error=float(np.max(np.abs(canon-canon0))),first_turn_ns=firstturn,first_turn_z_mm=firstz,nfev=int(sol.nfev))
 return row,(ts,ys)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--reference-only',action='store_true');args=ap.parse_args()
 start=time.monotonic(); rows=[]; traces={}
 # Upstream z=1um and mid-gap starts; centered axis r=0 is exactly straight.
 combos=itertools.product([210,260,300,330],[15,30,75,150],[.5,1,3,3.3],[1.5,2.5,3.3],[0,.1,.5,1,2,5],[-1,1],[0,.5])
 if args.reference_only:combos=itertools.product([300],[30],[3],[2.5],[0,.1,.5,1,2,5],[-1,1],[0,.5])
 ref=[]
 for n,(I,a,K,L,r,s,z) in enumerate(combos):
  p=parameters(I,a,K,L,r,1e-3/L if z==0 else z,s); row,tr=integrate(p);row['case_id']=n; rows.append(row)
  isref=(I==300 and a==30 and K==3 and L==2.5 and z==0)
  if isref:ref.append(row);traces[f'ref_{n}_t_ns']=tr[0];traces[f'ref_{n}_xz_u']=tr[1]
  if n%200==0:Path('orbit_progress.json').write_text(json.dumps({'completed_cases':n+1,'wall_seconds':time.monotonic()-start}))
 # Select reproducible controls before exporting: full reference set + extrema and first radial escapes.
 selected={r['case_id']:r for r in ref}
 for r in sorted(rows,key=lambda r:r['max_angle_deg'],reverse=True)[:8]:selected[r['case_id']]=r
 escapes=[r for r in rows if r['event']=='radial_boundary' and 60<=r['exit_angle_deg']<=120]
 for r in escapes[:12]:selected[r['case_id']]=r
 # Refine integration tolerance independently within same run for selected extrema, but not a separate control receipt.
 refinements=[]
 for r in list(selected.values()):
  fine,tr=integrate(r,rtol=2e-13);refinements.append({'case_id':r['case_id'],'angle_diff_deg':abs(fine['max_angle_deg']-r['max_angle_deg']),'event_same':fine['event']==r['event'],'event_position_diff_um':1000*math.hypot(fine['end_x_mm']-r['end_x_mm'],fine['end_z_mm']-r['end_z_mm'])})
  traces[f'control_{r["case_id"]}_t_ns']=tr[0];traces[f'control_{r["case_id"]}_xz_u']=tr[1]
 # Zero field independent analytic straight line benchmark in same ODE implementation.
 zero,ztr=integrate(parameters(0,30,3,2.5,1,1e-3/2.5,1))
 gamma=1+3e6*Q/(M*C*C);v=C*math.sqrt(1-1/gamma**2)*1e-6
 zerr=abs(zero['end_ns']-(2.5-.001)/v)
 result={'completed':all(r['success'] for r in rows),'cases':len(rows),'reference_max_angle_deg':max(r['max_angle_deg'] for r in ref),'energy_error':max(r['energy_error'] for r in rows),'canonical_error':max(r['canonical_error'] for r in rows),'radial_escape_count':len(escapes),'radial_boundary_count':sum(r['event']=='radial_boundary' for r in rows),'timeouts':sum(r['event']=='timeout' for r in rows),'reference':ref,'escape_examples':escapes[:12],'controls':list(selected.values()),'rtol_refinements':refinements,'zero_field_time_error_ns':zerr,'wall_seconds':time.monotonic()-start,'assumptions':{'E':'0','current':'static uniform cylinder inside a; 1/r exterior; no return current','electrodes':'absorbing z=0,L infinite planes; no conical holes','radial_escape_mm':5,'initial_energy':'preassigned; not field-generated','time_limit_ns':1,'z_starts':'1um and L/2','injection':'p_z positive, p_x=0; r0/a=0,.1,.5,1,2,5','polarity':'positive I focuses initial +z proton; negative I defocuses','scope':'conditional test of preaccelerated particle bending only'},'review_refs':['bfbe6f665d9e459fac513fc3ce07a380','8dfcbaa76bb7491e98db8a1a7aacfa50']}
 Path('orbit_table.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
 Path('orbit_result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 np.savez_compressed('orbit_traces.npz',**traces)
 print(json.dumps({k:v for k,v in result.items() if k not in ['reference','controls','rtol_refinements','escape_examples']},ensure_ascii=False))
if __name__=='__main__':main()
