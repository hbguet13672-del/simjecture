"""Pure Maxwell control for xpinch_field_ledger. No subtraction from loaded residuals.
Linked revised advice f532df143f894dc192bff760cee1b94d,39f6d0f877464fa89615ccac36d28c09.
"""
import os
os.environ['OMP_NUM_THREADS']='4'
import argparse,json,math,time,tarfile
from pathlib import Path
import numpy as np
from pywarpx import picmi,fields,callbacks
p=argparse.ArgumentParser();p.add_argument('--boundary',choices=['open','closed'],required=True);p.add_argument('--steps',type=int,default=2000);p.add_argument('--dt-fs',type=float,default=2.);a0=p.parse_args()
c=299792458.;eps=8.8541878128e-12;mu=1.25663706212e-6
cells=np.array([32,32,80]);lo=np.array([-.5e-3,-.5e-3,0]);hi=np.array([.5e-3,.5e-3,2.5e-3]);spacing=(hi-lo)/cells
pbc=['periodic']*3 if a0.boundary=='closed' else ['absorbing','absorbing','periodic']
bc=['periodic']*3 if a0.boundary=='closed' else ['absorbing_silver_mueller','absorbing_silver_mueller','periodic']
grid=picmi.Cartesian3DGrid(number_of_cells=cells.tolist(),lower_bound=lo.tolist(),upper_bound=hi.tolist(),lower_boundary_conditions=bc,upper_boundary_conditions=bc,lower_boundary_conditions_particles=pbc,upper_boundary_conditions_particles=pbc,warpx_max_grid_size=32)
sim=picmi.Simulation(solver=picmi.ElectromagneticSolver(grid=grid,method='Yee'),time_step_size=a0.dt_fs*1e-15,max_steps=a0.steps,particle_shape=1,verbose=0,warpx_evolve_scheme=picmi.ExplicitEvolveScheme(),warpx_random_seed=271828,warpx_used_inputs_file='used_inputs')
a=.15e-3;I=260e3;rr='(x*x+y*y+1.e-40)';bf=f'{mu*I/(2*math.pi):.17g}*(1-exp(-{rr}/({a*a:.17g})))/{rr}'
sim.add_applied_field(picmi.AnalyticInitialField(Ex_expression='0.0',Ey_expression='0.0',Ez_expression='0.0',Bx_expression=f'-y*({bf})',By_expression=f'x*({bf})',Bz_expression='0.0',warpx_do_initial_div_cleaning=False))
for name,typ in [('field_energy','FieldEnergy'),('poynting','FieldPoyntingFlux')]:sim.add_diagnostic(picmi.ReducedDiagnostic(name=name,diag_type=typ,period=1,path='raw/reduced/'))
sim.add_diagnostic(picmi.FieldDiagnostic(name='fields',grid=grid,period=a0.steps,data_list=['E','B'],write_dir='raw/fields',warpx_format='openpmd',warpx_openpmd_backend='h5',warpx_openpmd_encoding='f'))
sim.write_input_file(file_name='requested_inputs');start=time.monotonic();sim.initialize_inputs();sim.initialize_warpx()
def quadrature():
 out={}
 for component in ['Ex','Ey','Ez','Bx','By','Bz']:
  arr=np.asarray(getattr(fields,component+'Wrapper')()[:,:,:]);w=np.ones(arr.shape)
  for ax in range(3):
   if arr.shape[ax]==cells[ax]+1:
    sl=[slice(None)]*3;sl[ax]=0;w[tuple(sl)]*=.5;sl[ax]=-1;w[tuple(sl)]*=.5
  out[component]=float(np.sum(arr*arr*w)*np.prod(spacing)*(.5*eps if component[0]=='E' else .5/mu))
 return out
initial=quadrature();hist=[];step=0
def sample():
 global step
 step+=1
 if step in [1,2,10,100,a0.steps] or step%250==0:hist.append({'step':step,'components_j':quadrature()})
callbacks.installafterstep(sample);sim.step(a0.steps);elapsed=time.monotonic()-start
final=quadrature();fe=np.atleast_2d(np.loadtxt('raw/reduced/field_energy.txt'));pf=np.atleast_2d(np.loadtxt('raw/reduced/poynting.txt'));flux=float(pf[-1,8:14].sum());ini=sum(initial.values());res=float(fe[-1,2])+flux-ini
result={'boundary':a0.boundary,'relative_residual':res/ini,'residual_j':res,'initial_field_j':ini,'final_native_field_j':float(fe[-1,2]),'final_quadrature_field_j':sum(final.values()),'quadrature_native_final_difference_j':sum(final.values())-float(fe[-1,2]),'initial_components_j':initial,'final_components_j':final,'outward_poynting_j':flux,'outward_poynting_faces_j':pf[-1,8:14].tolist(),'actual_end_ns':float(fe[-1,1])*1e9,'actual_steps':int(fe[-1,0]),'wall_seconds':elapsed,'quadrature_history':hist,'headers':{f.name:f.read_text().splitlines()[0] for f in Path('raw/reduced').glob('*.txt')},'qualification':'误差定位探索；不以纯场残差扣除加载残差；闭合周期代理不代表实验电极。','advice_refs':['f532df143f894dc192bff760cee1b94d','39f6d0f877464fa89615ccac36d28c09'],'checks':{'completed':int(fe[-1,0])==a0.steps,'finite':bool(np.isfinite(fe).all() and np.isfinite(pf).all())}}
Path('field_ledger.json').write_text(json.dumps(result,indent=2,allow_nan=False))
with tarfile.open('field_raw.tar.gz','w:gz') as tf:tf.add('raw')
