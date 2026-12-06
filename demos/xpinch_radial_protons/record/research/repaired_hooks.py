# User-space diagnostics only: unmodified registered WarpX solver and initial state.
from scipy.ndimage import map_coordinates
lo=np.array([-.5e-3,-.5e-3,0.]); hi=np.array([.5e-3,.5e-3,2.5e-3]); cells=np.array([32,32,80])*args.refine; spacing=(hi-lo)/cells
names=['electrons','hydrogen','carbon']; masses=[me,1.67262192595e-27,12*1.66053906892e-27]
pcs=[particle_containers.ParticleContainerWrapper(n) for n in names]
faces=['xlo','ylo','zlo','xhi','yhi','zhi']
absorbed=np.zeros((3,6)); lost_n=np.zeros((3,6),dtype=np.int64)
ledger={}; saved={}; audit_rows=[]; diag_time=0.; initial_energy=0.; initial_particle_energy=0.
# Explicit initial sum: reduced diagnostic starts after step one.
def read_pc(pc):
 arr=[np.concatenate(pc.get_particle_real_arrays(k,0)) for k in ['x','y','z','ux','uy','uz','w']]
 ids=np.concatenate(pc.get_particle_idcpu_arrays(0))
 return ids,np.stack(arr[:3],axis=1),np.stack(arr[3:6],axis=1),arr[6]
def kinetic(u,m):
 u2=np.sum(u*u,axis=1)/c**2
 return m*c*c*u2/(np.sqrt(1+u2)+1.)
def electric():
 return [np.asarray(f()[:,:,:]).copy() for f in [fields.ExWrapper,fields.EyWrapper,fields.EzWrapper]]
def gather(E,x):
 out=[]
 for a0 in E:
  # Yee array size determines which axes are nodal; other axes lie at half-cell centers.
  offset=np.where(np.array(a0.shape)==cells+1,0.,.5)
  coord=((x-lo)/spacing-offset).T
  out.append(map_coordinates(a0,coord,order=1,mode='nearest',prefilter=False))
 return np.stack(out,axis=1)
for pc,m in zip(pcs,masses):
 ids,x,u,w=read_pc(pc);initial_particle_energy+=float(np.sum(kinetic(u,m)*w))
hids,hx,hu,hw=read_pc(pcs[1])
# Fixed spatial strata, deterministic SplitMix64 priorities independent of sorted ID position.
# Simple random sampling without replacement within strata; record HT inclusion weights.
radii=np.hypot(hx[:,0],hx[:,1]); rb=np.digitize(radii,[75e-6,150e-6,225e-6,300e-6]);zb=np.minimum((hx[:,2]/hi[2]*4).astype(int),3);strata=4*rb+zb
priority=hids.astype(np.uint64)^np.uint64(271828)
with np.errstate(over='ignore'):
 priority=(priority+np.uint64(0x9e3779b97f4a7c15));priority=(priority^(priority>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9);priority=(priority^(priority>>np.uint64(27)))*np.uint64(0x94d049bb133111eb);priority^=priority>>np.uint64(31)
selected=[];inclusion={};stratum_rows=[]
for st in np.unique(strata):
 inds=np.where(strata==st)[0];n=len(inds);k=min(32,n);ii=inds[np.argsort(priority[inds])[:k]];selected.extend(ii.tolist())
 for j in ii:inclusion[int(hids[j])]=k/n
 stratum_rows.append({'stratum':int(st),'population_n':n,'sample_n':k,'inclusion_probability':k/n,'population_weight':float(hw[inds].sum()),'estimated_weight':float(np.sum(hw[ii]*n/k))})
selected=np.array(selected,dtype=int);chosen=hids[selected];sw=hw[selected]/np.array([inclusion[int(i)] for i in chosen])
sample_audit={'method':'fixed spatial strata and SplitMix64 priorities; seed 271828; 32 per occupied stratum','population_n':len(hids),'sample_n':len(chosen),'population_weight':float(hw.sum()),'estimated_population_weight':float(sw.sum()),'effective_sample_n':float(sw.sum()**2/np.sum(sw**2)),'population_radius_um':float(np.average(radii,weights=hw)*1e6),'sample_radius_um':float(np.average(radii[selected],weights=sw)*1e6),'population_z_um':float(np.average(hx[:,2],weights=hw)*1e6),'sample_z_um':float(np.average(hx[selected,2],weights=sw)*1e6),'strata':stratum_rows,'advice_refs':['f532df143f894dc192bff760cee1b94d','39f6d0f877464fa89615ccac36d28c09']}
sample_audit['radius_relative_difference']=abs(sample_audit['sample_radius_um']/sample_audit['population_radius_um']-1)
Path('sample_coverage.json').write_text(json.dumps(sample_audit,indent=2))
for ident,x,u,w in zip(hids,hx,hu,hw):
 if ident in chosen:
  ledger[int(ident)]={'initial_k_j':float(kinetic(u[None,:],masses[1])[0]),'w':float(w),'work':np.zeros(3),'last_k_j':0.,'lost':False,'steps':0}
for component in ['Ex','Ey','Ez','Bx','By','Bz']:
 a0=np.asarray(getattr(fields,component+'Wrapper')()[:,:,:])
 # trapezoidal integration of nodal axes, cell integral on cell-centered axes.
 weights=np.ones(a0.shape)
 for axis in range(3):
  if a0.shape[axis]==cells[axis]+1:
   sl=[slice(None)]*3;sl[axis]=0;weights[tuple(sl)]*=.5;sl[axis]=-1;weights[tuple(sl)]*=.5
 initial_energy+=float(np.sum(a0*a0*weights)*np.prod(spacing)*(.5*eps if component[0]=='E' else .5/mu))
initial_energy+=initial_particle_energy

def before():
 global saved,Eold,diag_time
 t0=time.monotonic()
 ids,x,u,w=read_pc(pcs[1]);mask=np.isin(ids,chosen)
 saved={int(i):(xx.copy(),uu.copy()) for i,xx,uu in zip(ids[mask],x[mask],u[mask])}
 Eold=electric();diag_time+=time.monotonic()-t0

def scrape():
 global diag_time
 t0=time.monotonic(); Enew=None
 for isp,(pc,m) in enumerate(zip(pcs,masses)):
  ids,x,u,w=read_pc(pc)
  outside=np.any(((x<lo)|(x>=hi))[:,:2],axis=1)
  if np.any(outside):
   xx=x[outside]; kk=kinetic(u[outside],m)*w[outside]
   # Unique face assignment at corners: first violated dimension, then its side.
   bad=(xx<lo)|(xx>=hi); ax=np.argmax(bad,axis=1);fc=ax+3*(xx[np.arange(len(xx)),ax]>=hi[ax])
   for f in range(6):
    mask=fc==f;absorbed[isp,f]+=np.sum(kk[mask]);lost_n[isp,f]+=int(np.sum(mask))
  if isp!=1: continue
  mask=np.isin(ids,chosen);ids1=ids[mask];x1=x[mask];u1=u[mask];out1=outside[mask]
  if len(ids1)==0:continue
  x0=np.stack([saved[int(i)][0] for i in ids1]);u0=np.stack([saved[int(i)][1] for i in ids1]);x1=x1.copy()
  # Unwrap a possible periodic crossing before midpoint work integration.
  x1[:,2]=x0[:,2]+(x1[:,2]-x0[:,2]+.5*(hi[2]-lo[2]))%(hi[2]-lo[2])-.5*(hi[2]-lo[2])
  xm=.5*(x0+x1);xm[:,2]=lo[2]+(xm[:,2]-lo[2])%(hi[2]-lo[2])
  # Independent field integral. No kinetic increment enters the work estimate.
  Enew=electric();ef=.5*(gather(Eold,xm)+gather(Enew,xm))
  v0=u0/np.sqrt(1+np.sum(u0*u0,axis=1)[:,None]/c**2);v1=u1/np.sqrt(1+np.sum(u1*u1,axis=1)[:,None]/c**2);vm=.5*(v0+v1)
  radius=np.hypot(xm[:,0],xm[:,1]);er=(ef[:,0]*xm[:,0]+ef[:,1]*xm[:,1])/radius;vr=(vm[:,0]*xm[:,0]+vm[:,1]*xm[:,1])/radius
  ep=(-ef[:,0]*xm[:,1]+ef[:,1]*xm[:,0])/radius;vp=(-vm[:,0]*xm[:,1]+vm[:,1]*xm[:,0])/radius
  work=e*dt*np.stack([er*vr,ep*vp,ef[:,2]*vm[:,2]],axis=1)
  kval=kinetic(u1,m)
  for j,i in enumerate(ids1):
   d=ledger[int(i)];d['work']+=work[j];d['last_k_j']=float(kval[j]);d['lost']=bool(out1[j]);d['steps']+=1
 diag_time+=time.monotonic()-t0
callbacks.installbeforestep(before);callbacks.installparticlescraper(scrape)

def finalize_diagnostics():
 global diagnostic_summary
 fe=np.atleast_2d(np.loadtxt('raw/reduced/field_energy.txt'));pe=np.atleast_2d(np.loadtxt('raw/reduced/particle_energy.txt'));pf=np.atleast_2d(np.loadtxt('raw/reduced/poynting.txt'))
 flux=float(np.sum(pf[-1,8:14]))
 total_final=float(fe[-1,2]+pe[-1,2]);res=total_final+float(absorbed.sum())+flux-initial_energy
 records=[]
 for ident,d in ledger.items():
  dk=d['last_k_j']-d['initial_k_j'];work=d['work'];err=float(work.sum()-dk)
  records.append(dict(idcpu=ident,weight=d['w'],inclusion_probability=inclusion[ident],statistical_weight=d['w']/inclusion[ident],initial_k_j=d['initial_k_j'],final_k_j=d['last_k_j'],wr_j=float(work[0]),wphi_j=float(work[1]),wz_j=float(work[2]),work_error_j=err,lost=d['lost'],steps=d['steps']))
 Path('particle_work.json').write_text(json.dumps(records,indent=2))
 diagnostic_summary={'boundary_model':'axially periodic; transversely absorbing','advice_refs':['e8ec38379bcc4373a4429b4ac89670fb','0bf8df05de1b49d2b86a349c2618165f'],'initial_total_j':initial_energy,'initial_particle_j':initial_particle_energy,'final_total_j':total_final,'absorbed_energy_j':float(absorbed.sum()),'absorbed_count':int(lost_n.sum()),'absorbed_by_species_face_j':absorbed.tolist(),'absorbed_counts_by_species_face':lost_n.tolist(),'poynting_out_j':flux,'energy_closure_error_j':res,'energy_relative_residual':res/initial_energy,'tracked_particles':len(records),'work_max_abs_error_mev':max(abs(v['work_error_j']) for v in records)/(e*1e6),'work_relative_l1_error':sum(abs(v['work_error_j']) for v in records)/max(sum(abs(v['final_k_j']-v['initial_k_j']) for v in records),1e-99),'diagnostic_seconds':diag_time,'work_definition':'trilinear Yee fields averaged at pre-step/scraper time; midpoint position and mean relativistic velocity; independently compared to deltaK','poynting_header':Path('raw/reduced/poynting.txt').read_text().splitlines()[0]}
 Path('diagnostic_repair_summary.json').write_text(json.dumps(diagnostic_summary,indent=2))

# All raw fields used below are taken from the self-consistent solver.
history=[]
boundary_step=0
def sample_boundary():
 global boundary_step
 boundary_step+=1
 if boundary_step%100: return
 row={'step':boundary_step}
 for component in ['Ex','Ey','Ez','Bx','By','Bz']:
  arr=np.asarray(getattr(fields,component+'Wrapper')()[:,:,:])
  row[component+'_max_abs']=float(np.max(np.abs(arr)))
 for isp,(pc,m) in enumerate(zip(pcs,masses)):
  ids,x,u,w=read_pc(pc); gamma=np.sqrt(1+np.sum(u*u,axis=1)/c**2)
  charge=[-e,e,6*e][isp]
  row[names[isp]+'_number']=float(w.sum())
  row[names[isp]+'_axial_current_a']=float(np.sum(w*charge*u[:,2]/gamma)/(hi[2]-lo[2]))
  row[names[isp]+'_max_mev']=float(np.max(kinetic(u,m))/(e*1e6)) if len(u) else 0.
 history.append(row)
 Path('boundary_history.json').write_text(json.dumps(history))
callbacks.installafterstep(sample_boundary)
