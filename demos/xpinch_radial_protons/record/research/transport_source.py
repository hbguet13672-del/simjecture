# Frozen conditional momentum-source intervention; no edit of Maxwell fields.
from hashlib import sha256
pc_source=particle_containers.ParticleContainerWrapper('electrons')
components={k:pc_source.get_particle_real_arrays(k,0) for k in ['x','y','z','ux','uy','uz','w']}
qbefore=0.;kbefore=0.;kafter=0.;selected_weight=0.;selected_n=0; impulse=np.zeros(3);current_before=0.;current_after=0.;id_hash=sha256()
for tile in range(len(components['x'])):
 x0=np.stack([components[k][tile] for k in ['x','y','z']],axis=1)
 u0=np.stack([components[k][tile] for k in ['ux','uy','uz']],axis=1)
 w0=np.asarray(components['w'][tile]);g0=np.sqrt(1+np.sum(u0*u0,axis=1)/c**2)
 mask=np.sum((x0-np.array([0.,0.,1.25e-3]))**2,axis=1)<(105e-6)**2
 id_hash.update(np.ascontiguousarray(x0[mask]).tobytes());id_hash.update(np.ascontiguousarray(w0[mask]).tobytes())
 selected_weight+=float(w0[mask].sum());selected_n+=int(mask.sum());qbefore+=float(-e*w0.sum())
 kbefore+=float(np.sum(w0*me*c*c*(np.sum(u0*u0,axis=1)/c**2)/(g0+1)))
 current_before+=float(np.sum(-e*w0*u0[:,2]/g0)/2.5e-3)
 u1=u0.copy()
 if args.transport!='none':
  g1=g0[mask]+100e3*e/(me*c*c);speed_u=c*np.sqrt(g1*g1-1)
  if args.transport=='radial':
   r0=np.hypot(x0[mask,0],x0[mask,1]);unit=np.zeros((len(r0),3));unit[:,0]=np.divide(x0[mask,0],r0,out=np.ones_like(r0),where=r0>0);unit[:,1]=np.divide(x0[mask,1],r0,out=np.zeros_like(r0),where=r0>0)
  else:
   unit=np.zeros((int(mask.sum()),3));unit[:,2]=-1.
  u1[mask]=speed_u[:,None]*unit
  for j,k in enumerate(['ux','uy','uz']):components[k][tile][:]=u1[:,j]
 gg=np.sqrt(1+np.sum(u1*u1,axis=1)/c**2)
 kafter+=float(np.sum(w0*me*c*c*(np.sum(u1*u1,axis=1)/c**2)/(gg+1)))
 impulse+=np.sum(w0[:,None]*me*(u1-u0),axis=0)
 current_after+=float(np.sum(-e*w0*u1[:,2]/gg)/2.5e-3)
source_record={'mode':args.transport,'source_radius_um':105.,'center_m':[0.,0.,1.25e-3],'selected_macro_n':selected_n,'selected_electron_number':selected_weight,'selected_position_weight_sha256':id_hash.hexdigest(),'pre_electron_charge_c':qbefore,'external_charge_c':0.,'electron_energy_before_j':kbefore,'electron_energy_after_j':kafter,'external_energy_j':kafter-kbefore,'target_energy_j':(0. if args.transport=='none' else selected_weight*100e3*e),'external_momentum_kg_m_s':impulse.tolist(),'domain_axial_current_before_a':current_before,'domain_axial_current_after_a':current_after,'impulse_time_s':0.,'source_current_note':'impulsive externally supplied momentum changes electron current, not position/charge; transport supplies subsequent spatial charge separation','physical_variant':True}
Path('transport_source_record.json').write_text(json.dumps(source_record,indent=2))
assert selected_n>0,'source sphere contains no macroparticles'
assert abs(source_record['external_energy_j']-source_record['target_energy_j'])<max(1e-12,abs(source_record['target_energy_j'])*1e-10)
