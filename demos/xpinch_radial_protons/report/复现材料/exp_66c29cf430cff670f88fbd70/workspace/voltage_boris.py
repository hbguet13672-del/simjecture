"""Fixed voltage comparison: adaptation of independent return_controls Boris.
Only changes: per-row voltage (3.0 or 3.3MV) and zero_e retains same nonzero B.
Initial kinetic energy remains 10eV. No initial-state scan.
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
 n=len(params);voltage=np.array([p.get('voltage_mv',3.) for p in params]);a=np.array([p['a_um']*.001 for p in params]);b=np.array([MU*p['I_kA']*1000*p['sign']/(2*math.pi) for p in params]);sig=np.array([max(p['sigma_um']*.001,1e-20) for p in params]);z0=np.array([p['z0_mm'] for p in params]);zc=z0+3*sig;gauss=np.array([p['profile']=='gaussian' for p in params]);norm=ndtr((L-zc)/sig)-ndtr(-zc/sig)
 R=np.array([r['return_radius_mm'] for r in configs]);H=np.array([r['closure_length_mm'] for r in configs]);closed=np.array([r['kind']=='closed' for r in configs]);cone=np.array([r['geometry']=='cone' for r in configs])
 pos=np.column_stack([a*np.array([p['r_over_a'] for p in params]),z0]);u=np.tile([0,math.sqrt(K0/REST*(2+K0/REST))],(n,1));w=np.zeros(n);terr=np.zeros(n);times=np.zeros(n);event=np.zeros(n,dtype=int);active=np.ones(n,dtype=bool)
 def field(x,idx):
  by=b[idx]*x[:,0]*.001/np.maximum((x[:,0]*.001)**2,(a[idx]*.001)**2)
  g=np.maximum(0,1-(x[:,0]/R[idx])**2)**2;v=(x[:,1]-L/2)/H[idx];h=np.where(abs(v)<.5,np.cos(np.pi*v)**2,0)
  by*=np.where(closed[idx],g*h,1)
  ez=voltage[idx]*1e9/L;gg=gauss[idx]
  ez[gg]=voltage[idx[gg]]*1e9*np.exp(-.5*((x[gg,1]-zc[idx[gg]])/sig[idx[gg]])**2)/(sig[idx[gg]]*math.sqrt(2*math.pi)*norm[idx[gg]])
  if mode=='zero_e':ez[:]=0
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
