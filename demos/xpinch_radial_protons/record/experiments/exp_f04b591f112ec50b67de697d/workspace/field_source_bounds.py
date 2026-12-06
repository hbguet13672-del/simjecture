"""Conditional source requirements, NOT self-consistent acceleration.
Frozen design: FIELD_SOURCE_PLAN.md, note_9d6b0d98d30c9d0c20de7f94.
Retains revised advice b203969822f74e6bb8aec9460f8261d6.
SI internally; screening is an effective linear model outside its nonlinear validity.
"""
import json, math, time, itertools
from pathlib import Path
import numpy as np
from scipy.integrate import quad
EPS=8.8541878128e-12; E=1.602176634e-19; ME=9.1093837139e-31; MP=1.67262192595e-27; C=299792458.

def sphere(R,V,ratio=None):
    if ratio is None:
        f=1.; coeff=.6
    else:
        x=1/ratio
        f=3*((x-1)+(x+1)*math.exp(-2*x))/(2*x**3)
        def g(s):
            if s==0: h=math.exp(-x)
            else: h=(math.exp(-x*(1-s))-math.exp(-x*(1+s)))/(2*x*s)
            return 3/x**2*(1-(x+1)*h)
        coeff=1.5*quad(lambda s:s*s*g(s),0,1,epsabs=1e-13,epsrel=1e-12)[0]
    Q=4*math.pi*EPS*R*V/f
    U=coeff*Q*Q/(4*math.pi*EPS*R)
    return dict(charge_c=Q,energy_j=U,surface_factor=f,energy_coefficient=coeff)

def sphere_time(R,V):
    # r/R=1+u^2 regularizes rest singularity; exact relativistic electrostatic energy.
    rest=MP*C*C/E
    def integrand(u):
        if u==0:return R*math.sqrt(2*MP/(E*V))
        ke=V*u*u/(1+u*u); gamma=1+ke/rest
        beta=math.sqrt((gamma-1)*(gamma+1))/gamma
        return 2*R*u/(C*beta)
    return quad(integrand,0,1,epsabs=1e-23,epsrel=1e-10)[0]

def main():
    start=time.monotonic(); rows=[]; inventories=[]; overlaps=[]
    for radius_um,vmv,ratio in itertools.product([30,105,150,200],[.5,1,3.3],[None,.01,.1,1.,10.]):
        R=radius_um*1e-6; V=vmv*1e6
        row=dict(geometry='uniform_sphere',radius_um=radius_um,voltage_mv=vmv,screening_length_over_radius=ratio,linear_screening_physically_qualified=False,**sphere(R,V,ratio))
        row['model_label']='vacuum' if ratio is None else 'effective_Yukawa_conditional'
        rows.append(row)
    for a_um,vmv,ba in itertools.product([30,105,150,200],[.5,1,3.3],[2,5,10,30]):
        a=a_um*1e-6; length=270e-6; V=vmv*1e6
        charge=2*math.pi*EPS*length*V/math.log(ba)
        rows.append(dict(geometry='long_coaxial_uniform_column',radius_um=a_um,voltage_mv=vmv,outer_radius_ratio=ba,length_um=270,charge_c=charge,energy_j=charge**2*(math.log(ba)+.25)/(4*math.pi*EPS*length),long_column_approximation_reliable=length/(ba*a)>=10,aspect_length_over_outer_radius=length/(ba*a),screening_length_over_radius=None,model_label='finite_end_effects_omitted'))
    original_mass=7e-7*2.5e-3
    # Electron inventory requirement independent of assumed ambient ne, then a declared grid.
    for idx,r in enumerate(rows):
        R=r['radius_um']*1e-6; volume=4*math.pi*R**3/3 if r['geometry']=='uniform_sphere' else math.pi*R**2*270e-6
        r['minimum_ne_m3']=r['charge_c']/(E*volume)
        for ne,te in itertools.product([10.**i for i in range(20,27)],[10,100,1000]):
            vth=math.sqrt(2*E*te/ME)
            rec=dict(source_row=idx,ne_m3=ne,te_ev=te,deficit_fraction=r['charge_c']/(E*ne*volume),modeled_mass_fraction_of_initial_fiber=(14*MP*ne*volume/8)/original_mass,inverse_omega_pe_ps=math.sqrt(EPS*ME/(ne*E*E))*1e12,thermal_transit_ps=R/vth*1e12,unimpeded_replenishment_ps=r['charge_c']/(E*ne*vth*math.pi*R*R)*1e12)
            rec['inventory_pass']=rec['deficit_fraction']<=1 and rec['modeled_mass_fraction_of_initial_fiber']<=1
            inventories.append(rec)
    # Do not use grid count as a probability; keep full feasible tuples traceable.
    for idx,r in enumerate(rows):
        inv=next((a for a in inventories if a['source_row']==idx and a['inventory_pass']),None)
        for eta,ke_mev,tau_ps in itertools.product([.01,.1,1],[.5,1,3],[1,10,100,1000]):
            ibeam=260e3; tau=tau_ps*1e-12
            charge_ok=eta*ibeam*tau>=r['charge_c']; energy_ok=ibeam*tau*ke_mev*1e6>=r['energy_j']
            if inv is not None and charge_ok and energy_ok:
                overlaps.append(dict(source_row=idx,example_ne_m3=inv['ne_m3'],eta=eta,ke_mev=ke_mev,tau_ps=tau_ps,ibeam_ka=260,delivered_energy_j=ibeam*tau*ke_mev*1e6,positive_wake_charge_capacity_c=eta*ibeam*tau))
    R=105e-6;V=3.3e6; ref=sphere(R,V)
    gamma=1+V*E/(MP*C*C); vp=C*math.sqrt((gamma-1)*(gamma+1))/gamma
    ref.update(radius_um=105,voltage_mv=3.3,charge_nc=ref['charge_c']*1e9,minimum_electron_count=ref['charge_c']/E,initial_fiber_mass_kg=original_mass,minimum_ne_m3=ref['charge_c']/(E*4*math.pi*R**3/3),surface_field_gv_per_m=V/R*1e-9,final_speed_crossing_lower_bound_ps=R/vp*1e12,rest_to_2r_ps=sphere_time(R,V)*1e12,energy_at_2r_mev=1.65,replenishment_at_260ka_ps=ref['charge_c']/260e3*1e12)
    ref['conditional_ne1e24_te100']=next(i for i in inventories if i['source_row']==rows.index(next(r for r in rows if r['geometry']=='uniform_sphere' and r['radius_um']==105 and r['voltage_mv']==3.3 and r['screening_length_over_radius'] is None)) and i['ne_m3']==1e24 and i['te_ev']==100)
    res=dict(reference=ref,source_rows=rows,inventory_rows=inventories,overlap_rows=overlaps,summary=dict(source_count=len(rows),inventory_count=len(inventories),overlap_count=len(overlaps),overlap_source_count=len(set(o['source_row'] for o in overlaps)),bare_negative_beam_outward_work_sign=-1,zero_source_charge_c=sphere(R,0)['charge_c'],zero_source_energy_j=sphere(R,0)['energy_j']),wall_seconds=time.monotonic()-start,advice_ref='b203969822f74e6bb8aec9460f8261d6',limitations=['Necessary source budgets only, no particle work/escape distribution or Maxwell source attribution.','105um and 270um virtual-source scales are conditional charged-body dimensions.','3.3MV is required energy per charge, not observed local voltage.','Yukawa screening is an effective sensitivity, unqualified at ephi >> Te.','All coaxial cases omit ends; geometry is not a strict physical bound.','No measured ne, charge state, beam energy/efficiency, circuit energy or return-path map.','Unimpeded neutralization estimate omits trapping, magnetic insulation and nonlinearity.','Overlap count is a parameter-grid count, not a mechanism probability.'])
    Path('field_source_bounds.json').write_text(json.dumps(res,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(reference=ref,summary=res['summary'],wall_seconds=res['wall_seconds']),ensure_ascii=False))
if __name__=='__main__':main()
