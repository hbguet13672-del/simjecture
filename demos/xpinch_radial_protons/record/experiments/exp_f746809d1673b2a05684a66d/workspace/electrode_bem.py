import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.special import ellipk
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss
import json,sys,time
from pathlib import Path
# Lengths in mm; potential in k_e Q / mm. Constant charge density on annular panels.
def panels(n,outer=5.,hole=.5,gap=2.5,cone=True,single=False):
    # Cosine spacing resolves edges. Conductors are explicitly thin annular sheets.
    u=np.linspace(0,np.pi,n+1); edges=hole+(outer-hole)*(1-np.cos(u))/2
    a=edges[:-1];b=edges[1:];r=(a+b)/2
    slope=(1/np.tan(np.pi/6)) if cone else 0.
    if single:return a,b,r,np.zeros(n),np.zeros(n)
    return np.tile(a,2),np.tile(b,2),np.tile(r,2),np.r_[-gap/2-slope*(r-hole),gap/2+slope*(r-hole)],np.r_[np.full(n,-slope),np.full(n,slope)]
def kernel(r,z,rp,zp):
    den=(r+rp)**2+(z-zp)**2
    m=4*r*rp/den
    return 2/np.pi*ellipk(np.minimum(m,1-1e-15))/np.sqrt(den)
def matrix(rt,zt,p,ng=24):
    a,b,r,z,s=p;x,w=leggauss(ng)
    rp=(a[:,None]+b[:,None])/2+(b-a)[:,None]*x/2
    zp=z[:,None]+s[:,None]*(rp-r[:,None])
    weights=w[None,:]*rp/(a+b)[:,None]
    out=np.zeros((len(rt),len(r)))
    for j in range(ng):out+=kernel(rt[:,None],zt[:,None],rp[None,:,j],zp[None,:,j])*weights[None,:,j]
    return out

def solve(p,zsource=0.,R=.105,details=False):
    a,b,r,z,s=p;A=matrix(r,z,p)
    # Integrate self panels with independent adaptive logarithmic quadrature.
    for j in range(len(r)):
        def f(t):
            rp=r[j]+t
            return float(kernel(r[j],z[j],rp,z[j]+s[j]*t)*rp/((b[j]**2-a[j]**2)/2))
        h=(b[j]-a[j])/2
        A[j,j]=quad(f,-h,0,epsabs=1e-9,limit=100)[0]+quad(f,0,h,epsabs=1e-9,limit=100)[0]
    src=1/np.sqrt(r*r+(z-zsource)**2)
    q=np.linalg.solve(A,-src)
    v=float(np.sum(q/np.sqrt(r*r+(z-zsource)**2)))
    ratio=1+R*v
    # Noncollocation residual on both quarter points, relative to source potential there.
    rt=np.r_[a+.25*(b-a),a+.75*(b-a)]
    zt=np.r_[z+s*(rt[:len(r)]-r),z+s*(rt[len(r):]-r)]
    src_test=1/np.sqrt(rt*rt+(zt-zsource)**2)
    residual=(matrix(rt,zt,p,48)@q+src_test)/src_test
    out={'voltage_ratio':ratio,'required_charge_nc':38.55332442126871/ratio,'induced_center_per_mm':v,'boundary_relative_rms':float(np.sqrt(np.mean(residual**2))),'boundary_relative_max':float(np.max(abs(residual))),'linear_residual':float(np.linalg.norm(A@q+src)/np.linalg.norm(src)),'induced_total_charge_per_source':float(q.sum()),'panels':len(r),'energy_isolated_j':.07633558235411204,'induced_energy_j':.5*38.55332442126871e-9*3.3e6*(ratio-1)}
    if details:
        theta=np.linspace(0,np.pi,181);rr=R*np.sin(theta);zz=zsource+R*np.cos(theta)
        vv=1+R*(matrix(rr,zz,p,48)@q)
        out['surface_theta_deg']=np.rad2deg(theta).tolist();out['surface_voltage_ratio']=vv.tolist()
        out['geometry']={'r_mm':r.tolist(),'z_mm':z.tolist(),'charge_per_source':q.tolist()}
    return out

t0=time.monotonic();mode=sys.argv[1]
if mode=='control':
    cases=[]
    # Point source height h above a grounded plane: induced potential at source = -1/(2h).
    h=.105
    for mult in [10,30,100]:
        for n in [64,128,256]:
            r=solve(panels(n,outer=h*mult,hole=0,cone=False,single=True),zsource=h)
            r.update({'radius_over_height':mult,'n':n,'analytic_induced_per_mm':-1/(2*h),'relative_error':abs(r['induced_center_per_mm']+1/(2*h))/(1/(2*h))});cases.append(r)
    final=cases[-1];out={'cases':cases,'control_relative':final['relative_error'],'mesh_relative':abs(cases[-1]['induced_center_per_mm']/cases[-2]['induced_center_per_mm']-1),'elapsed_s':time.monotonic()-t0,'scope':'独立接地平面像电荷控制：有限盘截断与离散误差，非实验机制验证。'}
    Path('electrode_control.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
elif mode=='main':
    cases=[]
    configs=[('reference',2.5,.5,5.,True,.5),('flat_hole',2.5,.5,5.,False,.5),('flat_nohole',2.5,0.,5.,False,.5),('gap21',2.1,.5,5.,True,.5),('gap28',2.8,.5,5.,True,.5),('source_low',2.5,.5,5.,True,.1),('source_high',2.5,.5,5.,True,.9),('outer25',2.5,.5,2.5,True,.5),('outer10',2.5,.5,10.,True,.5)]
    for name,gap,hole,outer,cone,f in configs:
        p=panels(128,outer,hole,gap,cone);r=solve(p,zsource=gap*(f-.5),details=True)
        r.update({'name':name,'gap_mm':gap,'hole_radius_mm':hole,'outer_radius_mm':outer,'cone':cone,'source_fraction':f});cases.append(r)
    sensitive=max(cases,key=lambda c:abs(c['voltage_ratio']-1));checks=[]
    for c in [cases[0],sensitive]:
        for n in [64,256]:
            r=solve(panels(n,c['outer_radius_mm'],c['hole_radius_mm'],c['gap_mm'],c['cone']),zsource=c['gap_mm']*(c['source_fraction']-.5));r.update({'name':c['name'],'n_per_sheet':n});checks.append(r)
    mesh=max(abs(checks[1]['required_charge_nc']/cases[0]['required_charge_nc']-1),abs(checks[3]['required_charge_nc']/sensitive['required_charge_nc']-1))
    out={'reference':cases[0],'cases':cases,'refinement':checks,'max_geometry_shift':max(abs(c['voltage_ratio']-1) for c in cases),'mesh_relative':mesh,'elapsed_s':time.monotonic()-t0,'scope':'条件静电快照；等势薄锥面导体，未含电极背面与驱动电压；无电子中和/电流回路及质子轨迹；不授予动态机制资格。','review_basis':'03e752a12c2440dab83c037521612c98 revise','energy_convention':'指定固定球源：U=3QV0/5 + Q*Vind(center)/2；诱导能包括导体响应，不是动态加速能量账本。'}
    Path('electrode_budget.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
else:raise ValueError(mode)
print(json.dumps({'mode':mode,'elapsed_s':out['elapsed_s'],'metric':out.get('max_geometry_shift',out.get('control_relative'))}))
