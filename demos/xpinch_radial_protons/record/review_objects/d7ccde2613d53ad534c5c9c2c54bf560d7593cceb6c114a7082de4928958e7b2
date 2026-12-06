"""Read-only transport synthesis. Traces review bcd90b75197049b4bb929a8520d914a0 (revise).
No trajectories or fields are re-integrated. All figures conditional/exploratory.
"""
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
s=json.loads(Path('return_inputs/return_summary.json').read_text())
c=json.loads(Path('return_inputs/return_controls.json').read_text())
l=json.loads(Path('return_inputs/return_limits.json').read_text())
a=json.loads(Path('timing_inputs/axial_table.json').read_text())
tr=np.load('return_inputs/return_traces.npz')
closed=[r for r in s['rows'] if r['kind']=='closed']
checks=[]
for r in s['rows']:
 p=a[r['case_id']]
 key=f"case{p['case_id']}_{r['kind']}_R{r['return_radius_mm']}_H{r['closure_length_mm']}_{r['geometry']}"
 t=tr[key+'_t'];y=tr[key+'_y']
 assert y.shape==(5,len(t)) and np.isfinite(y).all() and np.all(np.diff(t)>0)
 # Independent stable relativistic kinetic energy, no source-solver imports.
 rest=1.67262192595e-27*299792458.**2/(1.602176634e-19*1e6)
 u2=y[2]**2+y[3]**2;k=rest*u2/(np.sqrt(1+u2)+1)
 angle=np.degrees(np.arctan2(abs(y[2,-1]),y[3,-1]))
 assert abs(k[0]-1e-5)<1e-12
 checks.append(dict(case_id=p['case_id'],kind=r['kind'],geometry=r['geometry'],return_radius_mm=r['return_radius_mm'],closure_length_mm=r['closure_length_mm'],I_ka=p['I_kA'],relative_polarity=p['sign'],voltage_mv=p['voltage_mv'],initial_ev=k[0]*1e6,gap_mm=2.5,trace_points=len(t),end_time_error_ps=abs(t[-1]-r['end_ns'])*1000,end_position_error_um=1000*math.hypot(y[0,-1]-r['end_x_mm'],y[1,-1]-r['end_z_mm']),end_energy_error_mev=abs(k[-1]-r['energy_mev']),end_angle_error_deg=abs(angle-r['angle_deg']),max_work_residual_mev=float(np.max(abs(k-k[0]-y[4])))))
cp=bool(c['controls_pass'] and l['controls_pass'] and c['event_all_match'])
per=[]
for cid in [1,2,9,229]:
 rr=[r for r in closed if r['case_id']==cid]
 per.append(dict(case_id=cid,n=len(rr),survivors=sum(r['survives'] for r in rr),angle_min_deg=min(r['angle_deg'] for r in rr),angle_max_deg=max(r['angle_deg'] for r in rr),energy_min_mev=min(r['energy_mev'] for r in rr),energy_max_mev=max(r['energy_mev'] for r in rr),event_names=sorted(set(r['event'] for r in rr)),end_min_ns=min(r['end_ns'] for r in rr),end_max_ns=max(r['end_ns'] for r in rr)))
raw_survivors=sum(r['survives'] for r in closed)
out=dict(review_ref='bcd90b75197049b4bb929a8520d914a0',plan='note_36fa253d62b596d34c80c634',parent_experiment='exp_f4f5ee67554740b0487d6171',pilot_survivors=1,pilot_cases=2,pilot_interpretation='one closed-field success in the two-configuration feasibility pilot, not a probability',total_representatives=len(checks),closed_representatives=len(closed),uncontrolled_survivors=raw_survivors,survivors=raw_survivors if cp else None,controls_pass=cp,per_case=per,min_angle_margin_deg=min(min(r['angle_deg']-60,120-r['angle_deg']) for r in closed if r['survives']),max_trace_work_residual_mev=max(x['max_work_residual_mev'] for x in checks),max_endpoint_energy_error_mev=max(x['end_energy_error_mev'] for x in checks),checks=checks,limitations=s['limitations'],sources=['exp_0d7dd4c85e4619b568bf00c2','exp_f4f5ee67554740b0487d6171','exp_71179d2d3d826c2ca844fa78','exp_886dbf2538979be18578c752'])
Path('return_findings.json').write_text(json.dumps(out,indent=2,allow_nan=False))
plt.rcParams.update({'font.size':9})
fig,axs=plt.subplots(2,2,figsize=(10.5,8),constrained_layout=True)
colors={'column':'black',2.0:'#d55e00',5.0:'#0072b2',10.0:'#009e73'}
for ax,cid in zip(axs.ravel(),[1,2,9,229]):
 xx=np.linspace(-.3,5,400);ext=np.maximum(abs(xx)-.5,0)/np.tan(np.pi/6)
 ax.plot(xx,-ext,color='.6',lw=1);ax.plot(xx,2.5+ext,color='.6',lw=1)
 ax.plot([-.3,.5],[0,0],':',color='.6');ax.plot([-.3,.5],[2.5,2.5],':',color='.6')
 for r in s['rows']:
  if r['case_id']!=cid or r['geometry']!='cone':continue
  key=f"case{cid}_{r['kind']}_R{r['return_radius_mm']}_H{r['closure_length_mm']}_cone"
  y=tr[key+'_y'];t=tr[key+'_t'];col=colors['column'] if r['kind']=='column' else colors[r['return_radius_mm']]
  label='column' if r['kind']=='column' else f"R={r['return_radius_mm']:g}, H={r['closure_length_mm']:g} mm"
  ax.plot(y[0],y[1],color=col,ls='-' if r['closure_length_mm']==5 else '--',label=label,lw=1)
  ax.scatter(y[0,-1],y[1,-1],s=16,color=col,marker='o' if r['survives'] else 'x')
 ax.set(xlabel='signed x (mm)',ylabel='z (mm)',title=f'case {cid}; first events only',xlim=(-.3,5.2),ylim=(-.5,3.5));ax.grid(alpha=.2)
axs[0,0].legend(fontsize=7,ncol=2)
fig.suptitle('Conditional static-field transport / exploratory\n10 eV, imposed 3 MV; cone half-angle 30 deg, aperture radius 0.5 mm; r=5 mm proxy exit')
fig.text(.01,-.025,'Source: exp_f4f5ee67554740b0487d6171; meridional y=0; times 0 to actual first event (see histories). Grey: loss surfaces.',fontsize=8)
fig.savefig('return_trajectories.png',dpi=150,bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
for cid in [1,2,9,229]:
 key=f'case{cid}_closed_R5.0_H5.0_cone';t=tr[key+'_t']*1000;y=tr[key+'_y'];u2=y[2]**2+y[3]**2;k=rest*u2/(np.sqrt(1+u2)+1)
 axs[0].plot(t,y[4],label=f'case {cid}');axs[0].plot(t,k-1e-5,':',lw=1)
 axs[1].plot(t,np.degrees(np.arctan2(abs(y[2]),y[3])));axs[2].plot(t,(k-1e-5-y[4])*1e6)
axs[0].set(xlabel='actual time (ps)',ylabel='work / gain (MeV)',title='R=H=5 mm; solid Wz, dotted gain; Wr=0');axs[0].legend(fontsize=8)
axs[1].set(xlabel='actual time (ps)',ylabel='angle from +z (deg)',title='Actual velocity-angle histories');axs[1].axhspan(60,120,color='.8',alpha=.3)
axs[2].set(xlabel='actual time (ps)',ylabel='K - K0 - Wz (eV)',title='Work consistency; not truncation bound')
for ax in axs:ax.grid(alpha=.2)
fig.suptitle('Exploratory prescribed-field data; exp_f4f5ee67554740b0487d6171; 0 to first event; no plasma feedback')
fig.savefig('return_work_histories.png',dpi=150);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
for cid in [1,2,9,229]:
 for H,sty in [(2.5,'--'),(5.,'-')]:
  rr=[r for r in closed if r['case_id']==cid and r['closure_length_mm']==H]
  axs[0].plot([r['return_radius_mm'] for r in rr],[r['angle_deg'] for r in rr],sty,marker='o',label=f'{cid}, H={H:g} mm')
axs[0].axhspan(60,120,color='.8',alpha=.3);axs[0].set(xlabel='conditional return R (mm)',ylabel='first-event angle (deg)',title='Sampled configurations only');axs[0].legend(fontsize=6,ncol=2)
for name,key in [('angle','angle_errors_deg'),('position','position_errors_um')]:
 err=[max(r[key][i] for r in c['checks']) for i in range(3)]
 j=1 if name=='angle' else 2
 axs[j].loglog(np.array(c['dt_ns'])*1000,err,'o-');axs[j].invert_xaxis();axs[j].set(xlabel='Boris dt (ps)',ylabel='deg' if j==1 else 'um',title='Max Boris vs DOP853 '+name+' difference')
for ax in axs:ax.grid(alpha=.2)
fig.suptitle('Conditional/exploratory classification and controls; no statistical frequency\nexp_f4f5ee67554740b0487d6171 / exp_71179d2d3d826c2ca844fa78; evaluated at each first event')
fig.savefig('return_classification_controls.png',dpi=150);plt.close(fig)
print(json.dumps({k:v for k,v in out.items() if k not in ['checks','limitations','per_case']}))
