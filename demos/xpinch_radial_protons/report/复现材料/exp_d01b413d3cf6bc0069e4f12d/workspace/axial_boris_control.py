"""Independent relativistic drift-kick-rotate-kick-drift Boris control.
Advice c018ca8e4cd346238aeb1ca9d6d91548 (revise). All 28 witnesses + matched signs.
Units mm, ns, u=p/(mp*c), work MeV. No mechanical momentum conservation asserted.
"""
import json,math,time,hashlib
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from axial_cold_start import integrate
C=299792458.; Q=1.602176634e-19; M=1.67262192595e-27; MU=1.25663706212e-6
REST=M*C*C/(1e6*Q); K0=1e-5; L=2.5

def kinetic(u):
 s=np.sum(u*u,axis=1);return REST*s/(np.sqrt(1+s)+1)

def run(params,dt,mode='column'):
 n=len(params);a=np.array([p['a_um']*.001 for p in params]);b=np.array([MU*p['I_kA']*1e3*p['sign']/(2*math.pi) for p in params]);sig=np.array([max(p['sigma_um']*.001,1e-20) for p in params]);z0=np.array([p['z0_mm'] for p in params]);zc=z0+3*sig;gauss=np.array([p['profile']=='gaussian' for p in params]);norm=ndtr((L-zc)/sig)-ndtr(-zc/sig)
 pos=np.column_stack([a*np.array([p['r_over_a'] for p in params]),z0]);u=np.tile([0,math.sqrt(K0/REST*(2+K0/REST))],(n,1));work=np.zeros(n);terr=np.zeros(n);perr=np.zeros(n);times=np.zeros(n);event=np.zeros(n,dtype=int);active=np.ones(n,dtype=bool)
 def field(x,idx):
  by=b[idx]*x[:,0]*.001/np.maximum((x[:,0]*.001)**2,(a[idx]*.001)**2)
  ez=np.full(len(idx),3e9/L);g=gauss[idx]
  ez[g]=3e9*np.exp(-.5*((x[g,1]-zc[idx[g]])/sig[idx[g]])**2)/(sig[idx[g]]*math.sqrt(2*math.pi)*norm[idx[g]])
  if mode=='zero_b':by[:]=0
  if mode=='uniform_b':by[:]=1.;ez[:]=0
  if mode=='zero_e':ez[:]=0
  return by,ez
 def potential(z,idx):
  ans=3*(z-z0[idx])/L;g=gauss[idx]
  ans[g]=3*(ndtr((z[g]-zc[idx[g]])/sig[idx[g]])-ndtr((z0[idx[g]]-zc[idx[g]])/sig[idx[g]]))/norm[idx[g]]
  if mode in ['uniform_b','zero_e']:ans[:]=0
  return ans
 def step(x,v,h,idx):
  h=np.broadcast_to(h,(len(idx),));gam=np.sqrt(1+np.sum(v*v,axis=1));mid=x+.5*h[:,None]*C*1e-6*v/gam[:,None];by,ez=field(mid,idx)
  k=Q/(M*C)*1e-9*h*.5;um=v.copy();um[:,1]+=k*ez
  tau=Q/M*1e-9*h*.5*by/np.sqrt(1+np.sum(um*um,axis=1));cs=(1-tau*tau)/(1+tau*tau);sn=2*tau/(1+tau*tau)
  un=np.column_stack([cs*um[:,0]-sn*um[:,1],sn*um[:,0]+cs*um[:,1]]);un[:,1]+=k*ez
  xn=mid+.5*h[:,None]*C*1e-6*un/np.sqrt(1+np.sum(un*un,axis=1))[:,None]
  w=ez*(xn[:,1]-x[:,1])*1e-9
  return xn,un,w
 def outside(x):return (x[:,1]<=0)|(x[:,1]>=L)|(abs(x[:,0])>=5)
 for it in range(int(math.ceil(1/dt))):
  idx=np.flatnonzero(active)
  if not len(idx):break
  h=np.minimum(dt,1-times[idx]);oldx=pos[idx].copy();oldu=u[idx].copy();xn,un,w=step(oldx,oldu,h,idx);cross=outside(xn)
  if cross.any():
   ii=idx[cross];lo=np.zeros(len(ii));hi=h[cross].copy()
   for _ in range(38):
    mid=(lo+hi)/2;xt,_,_=step(oldx[cross],oldu[cross],mid,ii);mask=outside(xt);hi=np.where(mask,mid,hi);lo=np.where(mask,lo,mid)
   h[cross]=hi;xx,uu,ww=step(oldx[cross],oldu[cross],hi,ii);xn[cross]=xx;un[cross]=uu;w[cross]=ww
   labels=np.where(abs(xx[:,0])>=5-1e-12,3,np.where(xx[:,1]<=1e-12,1,2));event[ii]=labels;active[ii]=False
  pos[idx]=xn;u[idx]=un;work[idx]+=w;times[idx]+=h
  kk=kinetic(un);terr[idx]=np.maximum(terr[idx],abs(kk-K0-work[idx])/3);perr[idx]=np.maximum(perr[idx],abs(kk-K0-potential(xn[:,1],idx))/3)
 out=[]
 for i in range(n):out.append(dict(event=['timeout','lower_electrode','upper_electrode','radial_boundary'][event[i]],end_ns=float(times[i]),end_x_mm=float(pos[i,0]),end_z_mm=float(pos[i,1]),exit_angle_deg=float(np.degrees(np.arctan2(abs(u[i,0]),u[i,1]))),end_energy_mev=float(kinetic(u[i:i+1])[0]),axial_work_mev=float(work[i]),work_error=float(terr[i]),potential_error=float(perr[i]),end_u=u[i].tolist()))
 return out

def main():
 start=time.monotonic();rows=json.loads(Path('cold_axial_table.json').read_text());esc=[r for r in rows if r['event']=='radial_boundary' and r['end_energy_mev']>=1 and 60<=r['exit_angle_deg']<=120];selected={r['case_id']:r for r in esc}
 keys=['I_kA','a_um','r_over_a','z0_mm','profile','sigma_um']
 for r in esc:
  mate=next(s for s in rows if s['sign']==-r['sign'] and all(s[k]==r[k] for k in keys));selected[mate['case_id']]=mate
 for r in json.loads(Path('cold_axial_result.json').read_text())['selected']:selected[r['case_id']]=r
 params=list(selected.values());dts=[2e-5,1e-5,5e-6];runs=[]
 for dt in dts:
  runs.append(run(params,dt));Path('axial_boris_progress.json').write_text(json.dumps(dict(completed_dt_ns=dt,cases=len(params),wall_seconds=time.monotonic()-start)))
 out=[]
 for i,p in enumerate(params):
  ref,tr=integrate(p,rtol=5e-14);rr=[r[i] for r in runs];fine=rr[-1];half=rr[-2]
  out.append(dict(case_id=p['case_id'],parameters=p,reference=ref,boris=rr,event_match=all(r['event']==ref['event'] for r in rr),angle_error_deg=abs(fine['exit_angle_deg']-ref['exit_angle_deg']),half_angle_error_deg=abs(fine['exit_angle_deg']-half['exit_angle_deg']),position_error_um=1e3*math.hypot(fine['end_x_mm']-ref['end_x_mm'],fine['end_z_mm']-ref['end_z_mm']),energy_error_mev=abs(fine['end_energy_mev']-ref['end_energy_mev']),momentum_error_u=float(np.linalg.norm(np.array(fine['end_u'])-tr[1][2:4,-1]))))
 # Analytic uniform Ez and zero-B energy-potential control; static uniform 1T cyclotron control.
 p=dict(I_kA=0,a_um=30,r_over_a=0,z0_mm=1.25,sign=1,profile='uniform',sigma_um=0)
 ze=run([p],dts[-1],mode='zero_b')[0];zb=run([p],dts[-1],mode='zero_e')[0];ub=run([p],dts[-1],mode='uniform_b')[0]
 g=1+K0/REST;v=C*math.sqrt(K0/REST*(2+K0/REST))/g*1e-6;omega=Q/(g*M)*1e-9;t=ub['end_ns'];x=v/omega*(math.cos(omega*t)-1);z=1.25+v/omega*math.sin(omega*t)
 result=dict(completed=True,cases=len(params),witnesses=len(esc),dt_ns=dts,event_all_match=all(r['event_match'] for r in out),max_angle_error_deg=max(r['angle_error_deg'] for r in out),max_half_angle_error_deg=max(r['half_angle_error_deg'] for r in out),max_position_error_um=max(r['position_error_um'] for r in out),max_energy_error_mev=max(r['energy_error_mev'] for r in out),max_momentum_error_u=max(r['momentum_error_u'] for r in out),max_fine_work_error=max(r['boris'][-1]['work_error'] for r in out),max_fine_potential_error=max(r['boris'][-1]['potential_error'] for r in out),zero_b_potential_error=ze['potential_error'],zero_e_energy_error=abs(zb['end_energy_mev']-K0)/3,uniform_b_position_error_um=1e3*math.hypot(ub['end_x_mm']-x,ub['end_z_mm']-z),controls=out,analytic_controls=dict(zero_b=ze,zero_e=zb,uniform_b=ub),hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ['axial_boris_control.py','axial_cold_start.py','cold_axial_table.json','cold_axial_result.json']},advice_ref='c018ca8e4cd346238aeb1ca9d6d91548',wall_seconds=time.monotonic()-start,limitations=['Prescribed static fields only; no PIC and no CFL condition.','All 28 sampled witnesses and matched signs checked; no global exclusion.','Endpoint mechanical momentum compared; not a conserved quantity.'])
 Path('axial_boris_result.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in result.items() if k not in ['controls','analytic_controls']}))
if __name__=='__main__':main()
