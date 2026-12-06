"""Preserved-data audit. Advice 82eabed7b3814db0a8f4fa4643ab9f98 (revise).
No solver advancement or ledger corrections. Units read from openPMD metadata.
"""
from pathlib import Path
import json, h5py, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
C=299792458.
refs={'baseline':'exp_3ef75f42c31fe3f4f04eb306','radial':'exp_3aea2456b564c149df5c7ccb','axial':'exp_089311f8237a6f601f390a9a'}
results={}
for case,exp in refs.items():
 root=Path('transport_audit_inputs')/case
 hist=json.loads((root/'transport_history.json').read_text()); source=json.loads((root/'transport_source_record.json').read_text()); ledger=json.loads((root/'diagnostic_repair_summary.json').read_text()); summary=json.loads((root/'transport_summary.json').read_text())
 species={}
 with h5py.File(root/'initial_particles.h5') as f:
  it=list(f['data'])[0];g=f['data'][it];time=float(g.attrs['time'])*float(g.attrs['timeUnitSI'])
  for name in ['electrons','hydrogen','carbon']:
   sp=g['particles'][name]; mass=float(sp['mass'].attrs['value'])*float(sp['mass'].attrs['unitSI'])
   p=np.stack([sp['momentum'][a][:]*float(sp['momentum'][a].attrs['unitSI']) for a in ['x','y','z']],axis=1)
   w=sp['weighting'][:]*float(sp['weighting'].attrs['unitSI'])
   p2=np.sum((p/(mass*C))**2,axis=1);ke=mass*C*C*p2/(np.sqrt(1+p2)+1)
   total=float(np.sum(w*ke));history=hist[0]['species'][name]['domain_kinetic_j']
   species[name]={'snapshot_kinetic_j':total,'history_initial_j':history,'snapshot_minus_history_j':total-history,'macro_n':len(w),'physical_n':float(w.sum()),'mass_kg':mass}
 pe=np.atleast_2d(np.loadtxt(root/'reduced/particle_energy.txt'))
 header=(root/'reduced/particle_energy.txt').read_text().splitlines()[0]
 total=sum(v['snapshot_kinetic_j'] for v in species.values()); post=ledger['initial_particle_j']
 # Snapshot is written by initialize_warpx before the user-space momentum impulse.
 electron_delta=hist[0]['species']['electrons']['domain_kinetic_j']-species['electrons']['snapshot_kinetic_j']
 results[case]={'source_experiment':exp,'source_stage':'exploration','source_execution':'failed: artifact declaration' if case=='radial' else 'succeeded','snapshot_time_s':time,'actual_covered_ps':summary['actual_end_ps'],'species':species,'snapshot_total_kinetic_j':total,'post_impulse_total_from_history_j':sum(hist[0]['species'][n]['domain_kinetic_j'] for n in species),'recorded_initial_particle_j':post,'external_impulse_j':source['external_energy_j'],'snapshot_plus_impulse_minus_initial_j':total+source['external_energy_j']-post,'electron_delta_minus_impulse_j':electron_delta-source['external_energy_j'],'first_reduced_step':int(pe[0,0]),'first_reduced_time_s':float(pe[0,1]),'second_reduced_step':int(pe[1,0]),'second_reduced_time_s':float(pe[1,1]),'first_reduced_minus_snapshot_j':float(pe[0,2]-total),'first_reduced_total_kinetic_j':float(pe[0,2]),'first_reduced_minus_initial_j':float(pe[0,2]-post),'reduced_header':header,'original_complete_residual_j':ledger['energy_closure_error_j'],'weighted_sample_work_l1_relative':summary['work_weighted_l1_relative'],'initial_fields_j_preserved':ledger['initial_total_j']-post,'final_total_j_preserved':ledger['final_total_j'],'absorbed_energy_j_preserved':ledger['absorbed_energy_j'],'poynting_out_j_preserved':ledger['poynting_out_j']}
maxerr=max(abs(x['snapshot_plus_impulse_minus_initial_j']) for x in results.values())
out={'advice_ref':'82eabed7b3814db0a8f4fa4643ab9f98','plan':'note_79c48af8dd530b00c78a020d','revision_ref':'e05f0aa204444c348eaf4dfc062015fa','cases':results,'max_initial_accounting_difference_j':maxerr,'demonstrated_ledger_correction':False,'field_and_boundary_terms_changed':False,'conclusion':'Initial snapshots precede the electron-only impulse. Adding recorded impulse energy recovers initial particle energy. The first reduced row is explicitly step=0, time=0 and is pre-impulse; the step=1 row is at 2 fs and is not t=0. The user-space initial ledger is post-impulse. These distinct states explain the difference without a ledger correction. No demonstrated correction to the complete residual. Sample work error is separate from system conservation.'}
Path('initial_energy_audit_v2.json').write_text(json.dumps(out,indent=2,allow_nan=False))
fig,ax=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
labels=list(refs)
x=np.arange(3)
ax[0].bar(x-.2,[results[k]['snapshot_total_kinetic_j'] for k in labels],width=.4,label='Stored t=0 before impulse')
ax[0].bar(x+.2,[results[k]['recorded_initial_particle_j'] for k in labels],width=.4,label='Recorded after impulse')
ax[0].set(xticks=x,xticklabels=labels,ylabel='All-species kinetic energy (J)',title='Impulse timing reconciled');ax[0].legend(fontsize=8)
ax[1].bar(x,[abs(results[k]['original_complete_residual_j']) for k in labels]);ax[1].set(xticks=x,xticklabels=labels,title='Complete system residual (unchanged)',ylabel='Absolute residual (J)')
ax[2].bar(x,[100*results[k]['weighted_sample_work_l1_relative'] for k in labels]);ax[2].set(xticks=x,xticklabels=labels,title='Sampled particle work diagnostic',ylabel='Weighted L1 error (%)')
fig.suptitle('12 ps periodic CH2 | exploration | full domain integral\nBaseline exp_3ef75f42; radial exp_3aea2456 (artifact failure); axial exp_089311f8',fontsize=10)
fig.savefig('initial_energy_audit_v2.png',dpi=140)
