"""Controls for finite_return_witness, advice ed94020a3f784070a91751d605b43641 (revise).
Independent vectorized drift/kick/rotate/kick/drift Boris. mm, ns, u=p/mpc, MeV.
No CFL condition: prescribed-field particle ODE. Work is independently accumulated.
"""
import json,math,time,sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from finite_return import solve
C=299792458.; Q=1.602176634e-19; M=1.67262192595e-27; MU=1.25663706212e-6
REST=M*C*C/(1e6*Q);K0=1e-5;L=2.5

def kinetic(u):
 s=np.sum(u*u,axis=1);return REST*s/(np.sqrt(1+s)+1)

def boris(params,configs,dt,mode='main',window=1.):
 n=len(params);a=np.array([p['a_um']*.001 for p in params]);b=np.array([MU*p['I_kA']*1000*p['sign']/(2*math.pi) for p in params]);sig=np.array([max(p['sigma_um']*.001,1e-20) for p in params]);z0=np.array([p['z0_mm'] for p in params]);zc=z0+3*sig;gauss=np.array([p['profile']=='gaussian' for p in params]);norm=ndtr((L-zc)/sig)-ndtr(-zc/sig)
 R=np.array([r['return_radius_mm'] for r in configs]);H=np.array([r['closure_length_mm'] for r in configs]);closed=np.array([r['kind']=='closed' for r in configs]);cone=np.array([r['geometry']=='cone' for r in configs])
 pos=np.column_stack([a*np.array([p['r_over_a'] for p in params]),z0]);u=np.tile([0,math.sqrt(K0/REST*(2+K0/REST))],(n,1));w=np.zeros(n);terr=np.zeros(n);times=np.zeros(n);event=np.zeros(n,dtype=int);active=np.ones(n,dtype=bool)
 def field(x,idx):
  by=b[idx]*x[:,0]*.001/np.maximum((x[:,0]*.001)**2,(a[idx]*.001)**2)
  g=np.maximum(0,1-(x[:,0]/R[idx])**2)**2;v=(x[:,1]-L/2)/H[idx];h=np.where(abs(v)<.5,np.cos(np.pi*v)**2,0)
  by*=np.where(closed[idx],g*h,1)
  ez=np.full(len(idx),3e9/L);gg=gauss[idx]
  ez[gg]=3e9*np.exp(-.5*((x[gg,1]-zc[idx[gg]])/sig[idx[gg]])**2)/(sig[idx[gg]]*math.sqrt(2*math.pi)*norm[idx[gg]])
  if mode=='zero':by[:]=0;ez[:]=0
  if mode=='constant_b':by[:]=1;ez[:]=0
  return by,ez
 def step(x,v,h,idx):
  h=np.broadcast_to(h,(len(idx),));mid=x+.5*h[:,None]*C*1e-6*v/np.sqrt(1+np.sum(v*v,axis=1))[:,None];by,ez=field(mid,idx)
  k=Q/(M*C)*1e-9*h*.5;um=v.copy();um[:,1]+=k*ez
  tau=Q/M*1e-9*h*.5*by/np.sqrt(1+np.sum(um*um,axis=1));cs=(1-tau*tau)/(1+tau*tau);sn=2*tau/(1+tau*tau)
  un=np.column_stack([cs*um[:,0]-sn*um[:,1],sn*um[:,0]+cs*um[:,1]]);un[:,1]+=k*ez
  xn=mid+.5*h[:,None]*C*1e-6*un/np.sqrt(1+np.sum(un*un,axis=1))[:,None]
  return xn,un,ez*(xn[:,1]-x[:,1])*1e-9
 def margins(x,idx):
  ext=np.where(cone[idx],np.maximum(abs(x[:,0])-.5,0)/math.tan(math.pi/6),0)
  return np.column_stack([x[:,1]+ext,L+ext-x[:,1],5-abs(x[:,0])])
 for it in range(int(math.ceil(window/dt))):
  idx=np.flatnonzero(active)
  if not len(idx):break
  h=np.minimum(dt,window-times[idx]);xx=pos[idx].copy();uu=u[idx].copy();xn,un,ww=step(xx,uu,h,idx);cross=np.any(margins(xn,idx)<=0,axis=1)
  if cross.any():
   ii=idx[cross];lo=np.zeros(len(ii));hi=h[cross].copy()
   for _ in range(36):
    mid=(lo+hi)/2;xt,_,_=step(xx[cross],uu[cross],mid,ii);outside=np.any(margins(xt,ii)<=0,axis=1);hi=np.where(outside,mid,hi);lo=np.where(outside,lo,mid)
   h[cross]=hi;xt,ut,wt=step(xx[cross],uu[cross],hi,ii);xn[cross]=xt;un[cross]=ut;ww[cross]=wt
   event[ii]=1+np.argmin(margins(xt,ii),axis=1);active[ii]=False
  pos[idx]=xn;u[idx]=un;w[idx]+=ww;times[idx]+=h;terr[idx]=np.maximum(terr[idx],abs(kinetic(un)-K0-w[idx])/3)
 out=[]
 for i in range(n):
  ev=['timeout','lower_electrode','upper_electrode','radial_boundary'][event[i]]
  if cone[i] and event[i] in [1,2] and abs(pos[i,0])<.5:ev=['lower_aperture','upper_aperture'][event[i]-1]
  angle=float(np.degrees(np.arctan2(abs(u[i,0]),u[i,1])));ke=float(kinetic(u[i:i+1])[0])
  out.append(dict(event=ev,end_ns=float(times[i]),end_x_mm=float(pos[i,0]),end_z_mm=float(pos[i,1]),angle_deg=angle,energy_mev=ke,wz_mev=float(w[i]),work_error=float(terr[i]),survives=ev=='radial_boundary' and ke>=1 and 60<=angle<=120,end_u=u[i].tolist()))
 return out

def main():
 start=time.monotonic();mode=sys.argv[1] if len(sys.argv)>1 else 'paired'
 rows=json.loads(Path('timing_inputs/axial_table.json').read_text());refs=json.loads(Path('return_inputs/return_summary.json').read_text())['rows'];dts=[2e-5,1e-5,5e-6]
 if mode=='paired':
  params=[rows[r['case_id']] for r in refs];runs=[]
  for dt in dts:
   runs.append(boris(params,refs,dt));Path('return_control_progress.json').write_text(json.dumps(dict(dt_ns=dt,wall_seconds=time.monotonic()-start)))
  checks=[]
  for i,r in enumerate(refs):
   half,_=solve(params[i],r['kind'],r['return_radius_mm'],r['closure_length_mm'],r['geometry'],step=.00025)
   rr=[v[i] for v in runs];fine=rr[-1]
   ae=[abs(v['angle_deg']-r['angle_deg']) for v in rr];pe=[1000*math.hypot(v['end_x_mm']-r['end_x_mm'],v['end_z_mm']-r['end_z_mm']) for v in rr]
   checks.append(dict(reference=r,boris=rr,dop_half=half,event_match=all(v['event']==r['event'] and v['survives']==r['survives'] for v in rr+[half]),angle_errors_deg=ae,position_errors_um=pe,dop_half_angle_error_deg=abs(half['angle_deg']-r['angle_deg']),dop_half_position_error_um=1000*math.hypot(half['end_x_mm']-r['end_x_mm'],half['end_z_mm']-r['end_z_mm']),fine_work_error=fine['work_error'],fine_energy_error_mev=abs(fine['energy_mev']-r['energy_mev'])))
  out=dict(cases=len(checks),dt_ns=dts,event_all_match=all(r['event_match'] for r in checks),max_angle_error_deg=max(r['angle_errors_deg'][-1] for r in checks),max_position_error_um=max(r['position_errors_um'][-1] for r in checks),max_fine_work_error=max(r['fine_work_error'] for r in checks),max_dop_half_angle_error_deg=max(r['dop_half_angle_error_deg'] for r in checks),max_dop_half_position_error_um=max(r['dop_half_position_error_um'] for r in checks),checks=checks)
  out['controls_pass']=out['event_all_match'] and out['max_angle_error_deg']<.2 and out['max_position_error_um']<2 and out['max_fine_work_error']<1e-7 and out['max_dop_half_angle_error_deg']<.2 and out['max_dop_half_position_error_um']<2
  name='return_controls.json'
 else:
  p=dict(rows[1],r_over_a=0,z0_mm=1.25)
  conf=dict(kind='column',return_radius_mm=5.,closure_length_mm=5.,geometry='plane')
  zz=boris([p],[conf],5e-6,mode='zero',window=.1)[0];bb=boris([p],[conf],5e-6,mode='constant_b',window=.1)[0]
  u=math.sqrt(K0/REST*(2+K0/REST));gam=math.sqrt(1+u*u);v=C*u/gam*1e-6;omega=Q/M/gam*1e-9;t=bb['end_ns']
  err0=1000*math.hypot(zz['end_x_mm'],zz['end_z_mm']-1.25-v*zz['end_ns']);errb=1000*math.hypot(bb['end_x_mm']-v/omega*(math.cos(omega*t)-1),bb['end_z_mm']-1.25-v/omega*math.sin(omega*t))
  limits=[]
  for cid in [1,2,9,229]:
   col,_=solve(rows[cid],'column',geometry='cone')
   seq=[]
   for size in [100.,1000.,10000.]:
    r,_=solve(rows[cid],'closed',R=size,H=size,geometry='cone')
    seq.append(dict(size_mm=size,event=r['event'],angle_error_deg=abs(r['angle_deg']-col['angle_deg']),position_error_um=1000*math.hypot(r['end_x_mm']-col['end_x_mm'],r['end_z_mm']-col['end_z_mm']),energy_error_mev=abs(r['energy_mev']-col['energy_mev'])))
   limits.append(dict(case_id=cid,column=col,sequence=seq))
  out=dict(zero=zz,constant_b=bb,zero_position_error_um=err0,constant_b_position_error_um=errb,limits=limits,limit_event_all_match=all(v['event']==r['column']['event'] for r in limits for v in r['sequence']),max_limit_angle_error_deg=max(r['sequence'][-1]['angle_error_deg'] for r in limits),max_limit_position_error_um=max(r['sequence'][-1]['position_error_um'] for r in limits))
  out['controls_pass']=err0<2 and errb<2 and out['limit_event_all_match'] and out['max_limit_angle_error_deg']<.2 and out['max_limit_position_error_um']<2
  name='return_limits.json'
 out.update(wall_seconds=time.monotonic()-start,advice_ref='ed94020a3f784070a91751d605b43641',limitations=['Prescribed static fields only; no plasma/circuit or detector qualification.','Independent integrators are numerical controls, not independent physical repetitions.','Work consistency is not a trajectory truncation error; no CFL condition.','Finite z-dependent B does not conserve canonical Pz.'])
 Path(name).write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in out.items() if k not in ['checks','zero','constant_b','limits']}))
if __name__=='__main__':main()
