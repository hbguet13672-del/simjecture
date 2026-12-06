"""Frozen-plan zero-source and charge-reversal checks; no new physical domain."""
import json,hashlib,time
from pathlib import Path
import numpy as np
text=Path('electrode_bem.py').read_text()
ns={};exec(compile(text.split('t0=time.monotonic();mode=')[0],'electrode_bem.py','exec'),ns)
p=ns['panels'](128)
a,b,r,z,s=p
A=ns['matrix'](r,z,p)
# Preserve the same self-panel definition, independently apply RHS changes.
from scipy.integrate import quad
for j in range(len(r)):
 def f(t):
  rp=r[j]+t
  return float(ns['kernel'](r[j],z[j],rp,z[j]+s[j]*t)*rp/((b[j]**2-a[j]**2)/2))
 h=(b[j]-a[j])/2
 A[j,j]=quad(f,-h,0,epsabs=1e-9,limit=100)[0]+quad(f,0,h,epsabs=1e-9,limit=100)[0]
src=1/np.sqrt(r*r+z*z)
qpos=np.linalg.solve(A,-src);qneg=np.linalg.solve(A,src);qzero=np.linalg.solve(A,np.zeros_like(src))
exactcenter=ns['matrix'](np.array([0.]),np.array([0.]),p,64)[0]@qpos
oldcenter=np.sum(qpos/np.sqrt(r*r+z*z))
# The surface mean of harmonic induced potential must equal center value.
x,w=np.polynomial.legendre.leggauss(80);R=.105
surface=ns['matrix'](R*np.sqrt(1-x*x),R*x,p,64)@qpos
mean=w@surface/2
out={'zero_source_charge_max':float(np.max(abs(qzero))),'reverse_charge_relative':float(np.max(abs(qpos+qneg))/np.max(abs(qpos))),'center_quadrature_relative_voltage':float(abs(R*(exactcenter-oldcenter))/(1+R*exactcenter)),'mean_value_relative_voltage':float(abs(R*(mean-exactcenter))/(1+R*exactcenter)),'reference_voltage_ratio_panel_integrated':float(1+R*exactcenter),'source_sha256':hashlib.sha256(text.encode()).hexdigest(),'source_experiments':['exp_f746809d1673b2a05684a66d','exp_01bb0dc382f479be95871b57'],'scope':'Numerical linearity and harmonic averaging controls only; same frozen reference geometry; no plasma or dynamic evidence.'}
Path('electrode_linearity.json').write_text(json.dumps(out,indent=2,allow_nan=False))
print(json.dumps(out))
