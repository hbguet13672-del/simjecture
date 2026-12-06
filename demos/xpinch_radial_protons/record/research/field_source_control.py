"""Independent source-control quadratures; no import of the source calculator."""
import json, math, time
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss
EPS=8.8541878128e-12

def main():
    t=time.monotonic(); d=json.loads(Path('source_data/field_source_bounds.json').read_text()); errs=[]; checks=[]; convergence=[]
    # Independent angular shell Green average for uniform screened sphere.
    for row in d['source_rows']:
        if row['geometry']=='uniform_sphere':
            R=row['radius_um']*1e-6;Q=row['charge_c'];ratio=row['screening_length_over_radius']; V=row['voltage_mv']*1e6
            if ratio is None:
                test=Q/(4*math.pi*EPS*R);u=.6*Q*test
                errs += [abs(test/V-1),abs(u/row['energy_j']-1)]
            else:
                x=1/ratio
                prev=None
                for n in [32,64,128]:
                    z,w=leggauss(n);s=(z+1)/2;w=w/2
                    # angular mean exp(-k distance)/distance at r=R; stable differences.
                    kernel=(np.exp(-x*(1-s))-np.exp(-x*(1+s)))/(2*x*s)
                    factor=float(np.sum(w*3*s*s*kernel))
                    err=abs(factor/row['surface_factor']-1)
                    if n==128:errs.append(err)
                    if prev is not None:convergence.append(abs(factor/prev-1))
                    prev=factor
                # Direct 2D shell energy integration split at r=s to remove derivative kink.
                def shell_potential(r):
                    def kern(s):
                        if r==0:return math.exp(-x*s)/s if s else 0
                        if s==0:return math.exp(-x*r)/r
                        return (math.exp(-x*abs(r-s))-math.exp(-x*(r+s)))/(2*x*r*s)
                    return quad(lambda s:3*s*s*kern(s),0,r,epsabs=2e-12)[0]+quad(lambda s:3*s*s*kern(s),r,1,epsabs=2e-12)[0]
                coeff=1.5*quad(lambda r:r*r*shell_potential(r),0,1,epsabs=2e-10)[0]
                errs.append(abs(coeff/row['energy_coefficient']-1))
        else:
            a=row['radius_um']*1e-6;b=a*row['outer_radius_ratio'];length=row['length_um']*1e-6;Q=row['charge_c'];lam=Q/length
            potential=quad(lambda r:lam/(2*math.pi*EPS*r),a,b,epsabs=1e-6)[0]
            fieldenergy=length*EPS*math.pi*(quad(lambda r:(lam*r/(2*math.pi*EPS*a*a))**2*r,0,a)[0]+quad(lambda r:(lam/(2*math.pi*EPS*r))**2*r,a,b)[0])
            errs.extend([abs(potential/(row['voltage_mv']*1e6)-1),abs(fieldenergy/row['energy_j']-1)])
    R=105e-6;Q=d['reference']['charge_c']
    def pot(q):return q/(4*math.pi*EPS*R)
    def ene(q):return EPS/2*4*math.pi*(quad(lambda r:(q*r/(4*math.pi*EPS*R**3))**2*r*r,0,R)[0]+quad(lambda u:(q/(4*math.pi*EPS))**2,0,1/R)[0])
    # Last integral substitutes u=1/r for exterior energy, avoiding infinite domain.
    checks=[pot(0)==0,ene(0)==0,pot(-Q)==-pot(Q),ene(-Q)==ene(Q),pot(2*Q)==2*pot(Q),ene(2*Q)==4*ene(Q),pot(-Q)<0]
    errs.append(abs(ene(Q)/d['reference']['energy_j']-1))
    out=dict(control_max_relative=max(errs),all_sign_zero_scaling_checks=all(checks),sign_zero_scaling_checks=checks,max_screening_quadrature_change=max(convergence),control_pass=max(errs)<1e-3 and all(checks),independent_source_import=False,wall_seconds=time.monotonic()-t,reference=d['reference'],summary=d['summary'],limitations=d['limitations'])
    Path('field_source_control.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n');print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
