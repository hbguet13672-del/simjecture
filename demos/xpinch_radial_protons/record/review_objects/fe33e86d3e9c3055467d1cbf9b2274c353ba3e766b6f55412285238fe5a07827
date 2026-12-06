"""Frozen 3-D throughput prototype; exploratory, never physical qualification.
Plan note_2b16b9f62835e3e59abbf73c; advice 8b761606496a490f90c11cd559bdbfa0 revised.
"""
import os
# Boundary sensitivity: reviews e8ec38379bcc4373a4429b4ac89670fb and 0bf8df05de1b49d2b86a349c2618165f
os.environ['OMP_NUM_THREADS']='4'
import json, time, math, tarfile, traceback, argparse
p=argparse.ArgumentParser();p.add_argument('--transport',choices=['none','radial','axial'],required=True);p.add_argument("--dt-fs",type=float,required=True);p.add_argument("--steps",type=int,default=2000);p.add_argument('--refine',type=int,default=1);args=p.parse_args()
dt_requested=args.dt_fs*1e-15; nsteps=args.steps
assert nsteps>0
from pathlib import Path
import numpy as np
start=time.monotonic()
r={'checks':{'completed':False,'scientific_evidence_eligible':False},'advice_ref':'e8ec38379bcc4373a4429b4ac89670fb','prior_advice_ref':'0bf8df05de1b49d2b86a349c2618165f','plan_ref':'xpinch_field_ledger'}
try:
 from pywarpx import picmi, callbacks, particle_containers, fields
 c=299792458.; e=1.602176634e-19; me=9.1093837139e-31; eps=8.8541878128e-12; mu=1.25663706212e-6
 ne=1e24; a=0.15e-3; I=260e3; dt=dt_requested; dx=1e-3/(32*args.refine); Te=100.; Ti=10.
 vd=-I/(e*ne*math.pi*a*a)
 # Gaussian jz=en|vd| exp(-r^2/a^2); Btheta=mu I/(2pi r)*(1-exp(-r^2/a^2)).
 grid=picmi.Cartesian3DGrid(number_of_cells=[32*args.refine,32*args.refine,80*args.refine],lower_bound=[-0.5e-3,-0.5e-3,0.],upper_bound=[0.5e-3,0.5e-3,2.5e-3],lower_boundary_conditions=['absorbing_silver_mueller','absorbing_silver_mueller','periodic'],upper_boundary_conditions=['absorbing_silver_mueller','absorbing_silver_mueller','periodic'],lower_boundary_conditions_particles=['absorbing','absorbing','periodic'],upper_boundary_conditions_particles=['absorbing','absorbing','periodic'],warpx_max_grid_size=32)
 solver=picmi.ElectromagneticSolver(grid=grid,method='Yee')
 sim=picmi.Simulation(solver=solver,time_step_size=dt,max_steps=nsteps,particle_shape=1,verbose=0,warpx_evolve_scheme=picmi.ExplicitEvolveScheme(),warpx_random_seed=271828,warpx_used_inputs_file='used_inputs',warpx_serialize_initial_conditions=True)
 species=[]
 for name,charge,mass,frac,drift,temp in [('electrons',-e,me,1.,vd,Te),('hydrogen',e,1.67262192595e-27,0.25,0.,Ti),('carbon',6*e,12*1.66053906892e-27,0.125,0.,Ti)]:
  # CH2: nH=ne/4, nC=ne/8. Drift proper velocity uses gamma*v in m/s.
  uz=drift/math.sqrt(1-(drift/c)**2)
  dist=picmi.AnalyticDistribution(density_expression=f'{ne*frac:.17g}*exp(-(x*x+y*y)/({a*a:.17g}))',directed_velocity=[0.,0.,uz],rms_velocity=[math.sqrt(temp*e/mass)]*3)
  sp=picmi.Species(name=name,charge=charge,mass=mass,initial_distribution=dist)
  sim.add_species(sp,layout=picmi.GriddedLayout(grid=grid,n_macroparticle_per_cell=[1,1,1])); species.append(sp)
 rr='(x*x+y*y+1.e-40)'
 bf=f'{mu*I/(2*math.pi):.17g}*(1-exp(-{rr}/({a*a:.17g})))/{rr}'
 sim.add_applied_field(picmi.AnalyticInitialField(Ex_expression='0.0',Ey_expression='0.0',Ez_expression='0.0',Bx_expression=f'-y*({bf})',By_expression=f'x*({bf})',Bz_expression='0.0',warpx_do_initial_div_cleaning=False))
 sim.add_diagnostic(picmi.FieldDiagnostic(name='fields',grid=grid,period=nsteps,data_list=['E','B','J','rho','divB'],write_dir='raw/fields',warpx_format='openpmd',warpx_openpmd_backend='h5',warpx_openpmd_encoding='f'))
 sim.add_diagnostic(picmi.ParticleDiagnostic(name='particles',period=nsteps,species=species,data_list=['position','momentum','weighting'],write_dir='raw/particles',warpx_format='openpmd',warpx_openpmd_backend='h5',warpx_openpmd_encoding='f'))
 sim.add_diagnostic(picmi.ReducedDiagnostic(name='field_energy',diag_type='FieldEnergy',period=1,path='raw/reduced/'))
 sim.add_diagnostic(picmi.ReducedDiagnostic(name='particle_energy',diag_type='ParticleEnergy',period=1,path='raw/reduced/'))
 sim.add_diagnostic(picmi.ReducedDiagnostic(name='poynting',diag_type='FieldPoyntingFlux',period=1,path='raw/reduced/'))
 sim.add_diagnostic(picmi.ReducedDiagnostic(name='number',diag_type='ParticleNumber',period=1,path='raw/reduced/'))
 sim.write_input_file(file_name='requested_inputs')
 init0=time.monotonic(); sim.initialize_inputs(); sim.initialize_warpx(); init1=time.monotonic()
 exec(Path('transport_source.py').read_text(),globals())
 exec(Path('transport_hooks.py').read_text(),globals())
 sim.step(nsteps); end=time.monotonic()
 finalize_diagnostics()
 # Completion inferred from realized reduced diagnostic rows, not only requested steps.
 fe=np.atleast_2d(np.loadtxt('raw/reduced/field_energy.txt')); pe=np.atleast_2d(np.loadtxt('raw/reduced/particle_energy.txt'))
 steps=int(fe[-1,0]); physical=float(fe[-1,1]); finite=bool(np.isfinite(fe).all() and np.isfinite(pe).all())
 wp=math.sqrt(ne*e*e/(eps*me)); ld=math.sqrt(eps*Te*e/(ne*e*e)); skin=c/wp
 bm=mu*I/(2*math.pi*a)*(1-math.exp(-1)); wce=e*bm/me
 r.update({'backend':{'omp_num_threads':os.environ['OMP_NUM_THREADS'],'geometry':'3D Cartesian','scheme':'explicit Yee'},'initialization_seconds':init1-init0,'stepping_seconds':end-init1,'evolve_seconds':end-init0,'actual_steps':steps,'actual_end_ns':physical*1e9,'realized_dt_s':float(fe[-1,1]-fe[-2,1]),'steps_per_second':steps/(end-init1),'assumptions':{'Te_eV':Te,'Ti_eV':Ti,'ne_m3':ne,'a_m':a,'current_A':I,'drift_m_s':vd,'boundary_model':'axially periodic fields and particles; transverse absorbing fields and particles; closed axial circuit proxy, no experimental electrodes asserted','initial_state':'neutral Gaussian CH2 column, initialized B, E=0; no equilibrium asserted'},'scales':{'dx_m':dx,'cfl':c*dt*math.sqrt(3)/dx,'omega_pe_dt':wp*dt,'debye_m':ld,'debye_over_dx':ld/dx,'skin_m':skin,'skin_over_dx':skin/dx,'B_at_a_T':bm,'omega_ce_dt_at_a':wce*dt,'thermal_electron_gyroradius_at_a_m':math.sqrt(2*Te*e/me)/wce},'raw_files':{str(p):p.stat().st_size for p in Path('raw').rglob('*') if p.is_file()}})
 r.update(diagnostic_summary)
 r['requested_steps']=nsteps
 r['reduced_headers']={p.name:p.read_text().splitlines()[0] for p in Path('raw/reduced').glob('*.txt')}
 r['checks'].update(completed=bool(steps==nsteps and finite),finite_reduced=finite)
 with tarfile.open('pilot_raw.tar.gz','w:gz') as tf: tf.add('raw')
 r['output_archive_bytes']=Path('pilot_raw.tar.gz').stat().st_size
except Exception as exc:
 r['error']=str(exc); r['traceback']=traceback.format_exc(); r['wall_seconds']=time.monotonic()-start
 Path('diagnostic_result.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
 raise
r['wall_seconds']=time.monotonic()-start
Path('diagnostic_result.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
