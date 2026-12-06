from pathlib import Path
s=Path('xpinch_repaired.py').read_text()
s=s.replace("p=argparse.ArgumentParser();", "p=argparse.ArgumentParser();p.add_argument('--transport',choices=['none','radial','axial'],required=True);")
s=s.replace("exec(Path('repaired_hooks.py').read_text(),globals())", "exec(Path('transport_source.py').read_text(),globals())\n exec(Path('transport_hooks.py').read_text(),globals())")
s=s.replace("with tarfile.open('pilot_raw.tar.gz'", "with tarfile.open('pilot_raw.tar.gz'")
Path('xpinch_transport.py').write_text(s)
h=Path('repaired_hooks.py').read_text()
h=h.replace('# User-space diagnostics only: unmodified registered WarpX solver and initial state.', '# Source intervention variant; same WarpX solver; momentum source recorded separately.')
h+='''
# Source-specific diagnostics; reference sphere is a model volume, not experimental virtual source.
source_history=[]
charges=[-e,e,6*e]
center=np.array([0.,0.,1.25e-3]); ref_radius=105e-6
# Fixed diagnostic points, identical physical coordinates on both meshes.
angles=np.arange(8)*2*np.pi/8
probe_x=np.array([[rr*np.cos(th),rr*np.sin(th),zz] for rr in [52.5e-6,105e-6,157.5e-6] for zz in [1.1975e-3,1.25e-3,1.3025e-3] for th in angles])
probe_r=np.hypot(probe_x[:,0],probe_x[:,1])
last_probe=None
last_probe_time=None
initial_h_j=float(sum(kinetic(read_pc(pcs[1])[2],masses[1])*read_pc(pcs[1])[3]))
def transport_sample(initial=False):
 global last_probe,last_probe_time
 step=0 if initial else boundary_step
 if (not initial) and step%100: return
 row={'step':step,'time_s':step*dt,'species':{}}
 totalq=0.
 for isp,(pc,m,q) in enumerate(zip(pcs,masses,charges)):
  ids,x,u,w=read_pc(pc);v=u/np.sqrt(1+np.sum(u*u,axis=1)[:,None]/c**2)
  sphere=np.sum((x-center)**2,axis=1)<ref_radius**2
  rr=np.hypot(x[:,0],x[:,1]);vr=np.divide(x[:,0]*v[:,0]+x[:,1]*v[:,1],rr,out=np.zeros_like(rr),where=rr>0)
  qs=float(np.sum(q*w[sphere]));totalq+=qs
  row['species'][names[isp]]={'sphere_charge_c':qs,'sphere_number':float(w[sphere].sum()),'domain_charge_c':float(q*w.sum()),'sphere_kinetic_j':float(np.sum(w[sphere]*kinetic(u[sphere],m))), 'sphere_current_z_a':float(np.sum(w[sphere]*q*v[sphere,2])/(2*ref_radius)), 'sphere_current_radial_a':float(np.sum(w[sphere]*q*vr[sphere])/(2*ref_radius)), 'domain_kinetic_j':float(np.sum(w*kinetic(u,m)))}
 row['sphere_net_charge_nc']=totalq*1e9
 efield=electric();ep=gather(efield,probe_x)
 # Cartesian curl-B on each native Yee component; differentiate at its own stagger,
 # then interpolate to fixed probes. This is a diagnostic estimate, not a solver change.
 bs=[np.asarray(getattr(fields,k+'Wrapper')()[:,:,:]).copy() for k in ['Bx','By','Bz']]
 curl=np.stack([gather([np.gradient(bs[2],spacing[1],axis=1)],probe_x)[:,0]-gather([np.gradient(bs[1],spacing[2],axis=2)],probe_x)[:,0],gather([np.gradient(bs[0],spacing[2],axis=2)],probe_x)[:,0]-gather([np.gradient(bs[2],spacing[0],axis=0)],probe_x)[:,0],gather([np.gradient(bs[1],spacing[0],axis=0)],probe_x)[:,0]-gather([np.gradient(bs[0],spacing[1],axis=1)],probe_x)[:,0]],axis=1)
 js=[np.asarray(getattr(fields,k+'Wrapper')()[:,:,:]).copy() for k in ['Jx','Jy','Jz']]
 jp=gather(js,probe_x)
 radial=lambda a:(a[:,0]*probe_x[:,0]+a[:,1]*probe_x[:,1])/probe_r
 er=radial(ep);cb=radial(c*c*curl);jc=radial(-jp/eps)
 row.update(er_probe_v_m=er.tolist(),curl_b_radial_v_m_s=cb.tolist(),minus_j_radial_v_m_s=jc.tolist())
 if last_probe is not None:
  dedt=(er-last_probe)/(step*dt-last_probe_time)
  row['finite_difference_d_er_v_m_s']=dedt.tolist()
  row['maxwell_source_mismatch_rms_v_m_s']=float(np.sqrt(np.mean((dedt-cb-jc)**2)))
  row['maxwell_source_scale_rms_v_m_s']=float(np.sqrt(np.mean(cb**2+jc**2)))
 last_probe=er.copy();last_probe_time=step*dt
 source_history.append(row)
transport_sample(initial=True)
callbacks.installafterstep(transport_sample)
original_finalize=finalize_diagnostics
def finalize_diagnostics():
 original_finalize()
 # Retain final native staggered arrays to permit independent volume quadrature.
 np.savez_compressed('final_native_fields.npz',**{k:np.asarray(getattr(fields,k+'Wrapper')()[:,:,:]).copy() for k in ['Ex','Ey','Ez','Bx','By','Bz']},cells=cells,spacing=spacing)
 Path('transport_history.json').write_text(json.dumps(source_history,indent=2))
 ids,x,u,w=read_pc(pcs[1]);hfinal=float(np.sum(kinetic(u,masses[1])*w))
 gain=hfinal+float(absorbed[1].sum())-initial_h_j
 rec=json.loads(Path('particle_work.json').read_text());weights=np.array([x['statistical_weight'] for x in rec]);dk=np.array([x['final_k_j']-x['initial_k_j'] for x in rec]);we=np.array([x['work_error_j'] for x in rec])
 summary={'transport':args.transport,'refine':args.refine,'actual_end_ps':float(source_history[-1]['time_s']*1e12),'source_energy_j':source_record['external_energy_j'],'final_charge_nc':source_history[-1]['sphere_net_charge_nc'],'hydrogen_gain_j':gain,'closure_j':diagnostic_summary['energy_closure_error_j'],'resolvable':False,'resolvable_scope':'single trajectory cannot establish matched response or refinement','initial_hydrogen_j':initial_h_j,'final_hydrogen_j':hfinal,'absorbed_hydrogen_j':float(absorbed[1].sum()),'work_weighted_l1_relative':float(np.sum(weights*np.abs(we))/max(np.sum(weights*np.abs(dk)),1e-99)),'sample_work_j':{k:float(sum(v['statistical_weight']*v[k] for v in rec)) for k in ['wr_j','wphi_j','wz_j']},'initial_total_including_source_j':initial_energy,'initial_total_before_source_j':initial_energy-source_record['external_energy_j'],'final_native_field_quadrature_note':'native Yee arrays, trapezoid on nodal axes; compare independently with reduced diagnostic','source_record':source_record,'source_history_rows':len(source_history),'limitations':['conditional periodic column, no experimental electrode/return-current mapping','electron Debye/skin scales unresolved','source impulse is an externally supplied physical variant','Maxwell source finite differences and time mismatch separately reported','no experimental MeV qualification']}
 Path('transport_summary.json').write_text(json.dumps(summary,indent=2))
'''
Path('transport_hooks.py').write_text(h)
