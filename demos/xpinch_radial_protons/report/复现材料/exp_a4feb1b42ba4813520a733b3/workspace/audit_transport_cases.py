import json, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--case',default='baseline');ap.add_argument('--experiment',default='exp_3ef75f42c31fe3f4f04eb306');ap.add_argument('--status',default='exploration');args=ap.parse_args()
p=Path('transport_audit_inputs')/args.case
def read(n):return json.loads((p/n).read_text())
r=read('diagnostic_repair_summary.json'); s=read('sample_coverage.json'); rec=read('particle_work.json'); hist=read('transport_history.json'); src=read('transport_source_record.json')
fe=np.loadtxt(p/'reduced/field_energy.txt');pe=np.loadtxt(p/'reduced/particle_energy.txt');pf=np.loadtxt(p/'reduced/poynting.txt')
wt=np.array([x['statistical_weight'] for x in rec]); dk=np.array([x['final_k_j']-x['initial_k_j'] for x in rec]);wc=np.array([[x[k] for k in ['wr_j','wphi_j','wz_j']] for x in rec]);err=wc.sum(1)-dk
absorbed=np.array(r['absorbed_by_species_face_j']);closure=float(fe[-1,2]+pe[-1,2]+absorbed.sum()+pf[-1,8:14].sum()-r['initial_total_j'])
gain=float(pe[-1,4]+absorbed[1].sum()-hist[0]['species']['hydrogen']['domain_kinetic_j'])
z=np.load(p/'final_native_fields.npz');cells=z['cells'];spacing=z['spacing'];native={};field_components={}
for k in ['Ex','Ey','Ez','Bx','By','Bz']:
 a=z[k]; weights=np.ones(a.shape)
 for ax in range(3):
  if a.shape[ax]==cells[ax]+1:
   sl=[slice(None)]*3;sl[ax]=0;weights[tuple(sl)]*=.5;sl[ax]=-1;weights[tuple(sl)]*=.5
 native[k]=float(np.sum(a*a*weights)*np.prod(spacing)*(.5*8.8541878128e-12 if k[0]=='E' else .5/1.25663706212e-6))
 field_components[k]=float(np.sum(a*a)*np.prod(spacing)*(.5*8.8541878128e-12 if k[0]=='E' else .5/1.25663706212e-6))
out={'source_experiment':args.experiment,'stage':args.status,'actual_end_ps':float(fe[-1,1]*1e12),'closure_j':closure,'hydrogen_gain_j':gain,'residual_over_h_gain':abs(closure)/abs(gain),'work_weighted_l1_relative':float(wt@abs(err)/(wt@abs(dk))),'weighted_work_components_j':(wt[:,None]*wc).sum(0).tolist(),'weighted_delta_k_j':float(wt@dk),'weighted_signed_work_error_j':float(wt@err),'initial_total_j':r['initial_total_j'],'final_field_reduced_j':float(fe[-1,2]),'final_particle_j':float(pe[-1,2]),'absorbed_particle_j':float(absorbed.sum()),'outward_poynting_j':float(pf[-1,8:14].sum()),'external_energy_j':src['external_energy_j'],'absorbed_by_species_face_j':absorbed.tolist(),'outward_poynting_faces_j':pf[-1,8:14].tolist(),'final_native_trapezoid_components_j':native,'final_native_rectangular_components_j':field_components,'native_trapezoid_minus_reduced_j':float(sum(native.values())-fe[-1,2]),'native_rectangular_minus_reduced_j':float(sum(field_components.values())-fe[-1,2]),'sample_population_weight_relative_difference':s['estimated_population_weight']/s['population_weight']-1,'sample_radius_relative_difference':s['radius_relative_difference'],'sample_effective_n':s['effective_sample_n'],'sample_n':s['sample_n'],'missing':['No time-resolved component work retained; particle_work.json stores final cumulative values only.','No PIC position trajectories retained; initial/final particle distributions are not trajectories.','No cumulative absorbed-energy time series retained; complete residual shown at final time only.'],'qualification':'Diagnostic audit only. No vacuum subtraction or hydrogen-gain sign change. Nodal quadrature difference is a diagnostic comparison, not missing external supply or a correction of the frozen ledger.','input_sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in p.rglob('*') if f.is_file()}}
Path('transport_'+args.case+'_audit.json').write_text(json.dumps(out,indent=2,allow_nan=False))
fig,ax=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
t=fe[:,1]*1e12
ax[0,0].plot(t,fe[:,2],label='native reduced field');ax[0,0].plot(t,pe[:,2],label='particles');ax[0,0].plot(t,pf[:,8:14].sum(1),label='outward EM flux');ax[0,0].set(xlabel='t (ps)',ylabel='Energy (J)');ax[0,0].legend(fontsize=8)
vals=[r['initial_total_j'],fe[-1,2],pe[-1,2],absorbed.sum(),pf[-1,8:14].sum(),closure]
ax[0,1].bar(['initial','field','particles','absorbed','EM out','residual'],vals);ax[0,1].tick_params(axis='x',rotation=30);ax[0,1].set(ylabel='Energy at 12 ps (J)')
ax[1,0].plot([x['time_s']*1e12 for x in hist],[x['sphere_net_charge_nc'] for x in hist]);ax[1,0].set(xlabel='t (ps)',ylabel='Net charge (nC)',title='Sphere R=105 um, z=1250 um')
ax[1,1].bar(['Wr','Wphi','Wz','delta K','work error'],[*out['weighted_work_components_j'],out['weighted_delta_k_j'],out['weighted_signed_work_error_j']]);ax[1,1].set(ylabel='HT sample estimate (J)',title=f"640 H samples; weighted L1={out['work_weighted_l1_relative']:.3%}")
fig.suptitle(f'{args.status}: {args.experiment} | {args.case}\nComplete residual at endpoint only; no component-work time series')
fig.savefig('transport_'+args.case+'_ledger.png',dpi=140);plt.close(fig)
fig,ax=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
for aa,k in zip(ax,['Ex','Ez','By']):
 a=z[k];off=np.where(np.array(a.shape)==cells+1,0.,.5);zz=np.arange(a.shape[2])*spacing[2]+off[2]*spacing[2];iz=int(np.argmin(abs(zz-.00125)));x=(-.0005+(np.arange(a.shape[0])+off[0])*spacing[0])*1e6;y=(-.0005+(np.arange(a.shape[1])+off[1])*spacing[1])*1e6
 scale=1e9 if k[0]=='E' else 1.;v=a[:,:,iz]/scale;lim=np.max(abs(v));im=aa.pcolormesh(x,y,v.T,cmap='RdBu_r',vmin=-lim,vmax=lim,shading='auto');fig.colorbar(im,ax=aa,label='GV/m' if k[0]=='E' else 'T');aa.set(xlabel='x (um)',ylabel='y (um)',title=f'{k}, z={zz[iz]*1e6:.3f} um');aa.set_aspect('equal')
fig.suptitle(f'Native Yee slices, t={out["actual_end_ps"]:.3f} ps | {args.experiment}\n{args.status}; unresolved electron scales and energy residual')
fig.savefig('transport_'+args.case+'_fields.png',dpi=140);plt.close(fig)
fig,ax=plt.subplots(figsize=(5.5,4.5),constrained_layout=True)
conv=1.602176634e-13;ax.scatter(dk/conv,wc.sum(1)/conv,s=6,alpha=.5);lim=max(max(abs(dk)),max(abs(wc.sum(1))))/conv;ax.plot([-lim,lim],[-lim,lim],'k--',lw=1);ax.set(xlabel='Particle delta K (MeV)',ylabel='Independent integrated electric work (MeV)',title=f'640 tracked H | final cumulative values only\n{args.experiment} | {args.status}')
fig.savefig('transport_'+args.case+'_work_error.png',dpi=140);plt.close(fig)
