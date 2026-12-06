"""Conditional static axisymmetric transport; review 14a3050214c54411acef8cf5e00fd790.
mm, ns, u=p/(mp*c), MeV. No plasma feedback or measured return geometry.
Bphi=mu0 I f(r) g(r) h(z)/(2pi*r). g=(1-r^2/R^2)^2 on r<R;
h=cos^2(pi*(z-L/2)/H) on |z-L/2|<H/2. Closed divergence-free current
Jz=(2pi*r)^-1 dIenc/dr, Jr=-(2pi*r)^-1 dIenc/dz.
Thin conical sheets recede from gap: z=-max(r-hole,0)/tan(30deg),
z=L+max(r-hole,0)/tan(30deg); r<hole plane crossing is aperture escape.
"""
import json,math,time,sys
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp,quad
from scipy.optimize import brentq
from axial_cold_start import C,Q,M,MU,REST,L,fields,gained,energy

HOLE=.5;TAN=math.tan(math.pi/6)
def byfield(p,x,z,kind='closed',R=5.,H=5.):
 b,_=fields(p,x,z)
 if kind=='zero':return 0.
 if kind=='column':return b
 r=abs(x);g=max(0.,1-(r/R)**2)**2
 w=(z-L/2)/H
 h=math.cos(math.pi*w)**2 if abs(w)<.5 else 0.
 return b*g*h

def margins(x,z,geometry):
 ext=max(abs(x)-HOLE,0)/TAN if geometry=='cone' else 0.
 return [z+ext,L+ext-z,5-abs(x)]

def event_name(j,x,geometry):
 if j==2:return 'radial_boundary'
 if geometry=='cone' and abs(x)<HOLE:return ['lower_aperture','upper_aperture'][j]
 return ['lower_electrode','upper_electrode'][j]

def solve(p,kind='closed',R=5.,H=5.,geometry='cone',step=.0005,rtol=3e-12,em=True):
 def rhs(t,y):
  x,z,ux,uz,w=y;ga=math.sqrt(1+ux*ux+uz*uz);vx=C*ux/ga;vz=C*uz/ga
  b=byfield(p,x,z,kind,R,H);ez=fields(p,x,z)[1] if em else 0.
  k=Q/M/C*1e-9
  return [vx*1e-6,vz*1e-6,-k*vz*b,k*(ez+vx*b),ez*vz*1e-15]
 events=[]
 for j in range(3):
  def ev(t,y,j=j):return margins(y[0],y[1],geometry)[j]
  ev.terminal=True;ev.direction=-1;events.append(ev)
 k0=1e-5 if em else 3.
 u0=math.sqrt(k0/REST*(2+k0/REST));y0=[p['a_um']*.001*p['r_over_a'],p['z0_mm'],0,u0,0]
 so=solve_ivp(rhs,[0,1.],y0,method='DOP853',rtol=rtol,atol=[1e-13,1e-13,1e-15,1e-15,1e-13],events=events,max_step=step,dense_output=True)
 ts=np.unique(np.r_[so.t,(so.t[1:]+so.t[:-1])/2]);ys=so.sol(ts);end=ys[:,-1];K=energy(ys[2],ys[3]);ev='timeout'
 for j in range(3):
  if len(so.t_events[j]):ev=event_name(j,end[0],geometry)
 row=dict(case_id=p['case_id'],kind=kind,return_radius_mm=R,closure_length_mm=H,geometry=geometry,event=ev,end_ns=float(ts[-1]),end_x_mm=float(end[0]),end_z_mm=float(end[1]),angle_deg=math.degrees(math.atan2(abs(end[2]),end[3])),energy_mev=float(K[-1]),wz_mev=float(end[4]),wr_mev=0.,work_error=float(np.max(abs(K-k0-ys[4]))/3),nfev=so.nfev,success=bool(so.success))
 row['survives']=ev=='radial_boundary' and K[-1]>=1 and 60<=row['angle_deg']<=120
 return row,(ts,ys)

def analytic_one(I=300.,a=.03,r0=.03,sign=-1,K=3.):
 # For outward anti-parallel branch from zero radial momentum. No crossing of axis.
 b=MU*I*1e3*sign/(2*math.pi);coef=Q*b/(M*C)
 u=math.sqrt(K/REST*(2+K/REST))
 def F(r):return .5*(r/a)**2 if r<a else .5+math.log(r/a)
 def invF(f):return a*math.sqrt(2*f) if f<.5 else a*math.exp(f-.5)
 def uz(r):return u+coef*(F(r)-F(r0))
 rt=invF(F(r0)-u/coef);rmax=invF(F(r0)-2*u/coef)
 def dz_to(r,eps):
  d=r-r0
  def f(s):
   if s<1e-7:
    derivative=coef*(r0/a**2 if r0<a else 1/r0)
    return 2*d*u/math.sqrt(-2*u*derivative*d)
   xx=r0+d*s*s;zz=uz(xx);return 2*d*s*zz/math.sqrt(max(1e-300,(u-zz)*(u+zz)))
  return quad(f,0,1,epsabs=eps,epsrel=eps,limit=200)
 z90,e=dz_to(rt,1e-10);z90b,eb=dz_to(rt,1e-12)
 # exact transformed angle quadrature: uz=u cos theta, r=invF(F0+u*(cos theta-1)/coef)
 def x_theta(th):return invF(F(r0)+u*(math.cos(th)-1)/coef)
 def ztheta(th):
  def f(v):
   r=x_theta(v);fp=r/a**2 if r<a else 1/r
   return -u*math.cos(v)/(coef*fp)
  return quad(f,0,th,epsabs=1e-11,epsrel=1e-11,limit=200)[0]
 return dict(I_ka=I,a_mm=a,r0_mm=r0,sign=sign,K_mev=K,r90_mm=rt,rmax_mm=rmax,z90_mm=z90,quad_error_mm=e,refinement_difference_mm=abs(z90-z90b),independent_substitution_difference_mm=abs(z90-ztheta(math.pi/2)),z_radial_return_mm=ztheta(math.pi),scope='outward antiparallel branch only; no E; no electrode; planar survival needs z0+z90<L; later loss must also be tested')

def main():
 start=time.monotonic();mode=sys.argv[1] if len(sys.argv)>1 else 'main'
 rows=json.loads(Path('timing_inputs/axial_table.json').read_text());ps=[rows[i] for i in [1,2,9,229]]
 if mode=='analytic':
  aa=[analytic_one(I=I,r0=r) for I in [260.,300.] for r in [.003,.03,.15]]
  out=dict(cases=aa,wall_seconds=time.monotonic()-start,limitations=['Only static E=0, axisymmetric column, zero azimuthal momentum.','Analytic outward branch applies antiparallel; parallel crosses axis and requires a separate piecewise branch; no global exclusion claimed.','Turning radius at pz=0 differs from radial turning pr=0.','No generation, source or experimental qualification.'])
  Path('column_reachability.json').write_text(json.dumps(out,indent=2,allow_nan=False));return
 configurations=[('column',5.,5.,'plane'),('column',5.,5.,'cone')]+[('closed',R,H,'cone') for R in [2.,5.,10.] for H in [2.5,5.]]
 if mode=='pilot':configurations=[('column',5.,5.,'cone'),('closed',5.,5.,'cone')];ps=ps[:1]
 traces={};rr=[]
 for p in ps:
  for kind,R,H,geom in configurations:
   row,tr=solve(p,kind,R,H,geom);rr.append(row);key=f"case{p['case_id']}_{kind}_R{R}_H{H}_{geom}"
   traces[key+'_t']=tr[0];traces[key+'_y']=tr[1]
   Path('return_progress.json').write_text(json.dumps(dict(completed=len(rr),wall_seconds=time.monotonic()-start)))
 out=dict(rows=rr,survivors=sum(r['survives'] for r in rr if r['kind']=='closed'),cases=len(rr),max_work_error=max(r['work_error'] for r in rr),wall_seconds=time.monotonic()-start,review_trace='14a3050214c54411acef8cf5e00fd790 revise',limitations=['Static prescribed B/E; not plasma feedback.','Return radii and closure lengths conditional unmeasured inputs; no angular probabilities.','Thin conical sheets and apertures are loss surfaces only; imposed Ez does not obey conductor boundary potentials.','r=5mm is a proxy exit, not experimental detector acceptance.','Smooth axial closure retains J divergence-free, not plasma force equilibrium or circuit dynamics.'])
 prefix='return_pilot' if mode=='pilot' else 'return'
 Path(prefix+'_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False));np.savez_compressed(prefix+'_traces.npz',**traces)
 print(json.dumps({k:v for k,v in out.items() if k not in ['rows','limitations']}))
if __name__=='__main__':main()
