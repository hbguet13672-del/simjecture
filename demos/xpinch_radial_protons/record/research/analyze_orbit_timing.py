"""Frozen trajectory reanalysis, not a new physical repetition.
Provenance: exp_35f0f72c478f6347343b4c04; review e24ba712a73a41bca8ab71950752d8c3 revise.
Units inherited from source: x,z mm; u=p/(mp*c); Wz MeV; t ns.
"""
import json, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
M=1.67262192595e-27; C=299792458.; Q=1.602176634e-19
REST=M*C*C/(1e6*Q)
base=Path('timing_inputs')
table=json.loads((base/'axial_table.json').read_text())
z=np.load(base/'axial_traces.npz')
ids=sorted(int(k.split('_')[1]) for k in z.files if k.endswith('_t_ns'))
selected_all=[r['case_id'] for r in table if r['event']=='radial_boundary' and r['end_energy_mev']>=1 and 60<=r['exit_angle_deg']<=120]
rows=[];curves={}
def bracket(t,v,threshold):
 idx=np.flatnonzero(v>=threshold)
 if not len(idx):return None
 i=int(idx[0]);lo=max(i-1,0)
 return [float(t[lo]),float(t[i])]
for cid in ids:
 t=z[f'case_{cid}_t_ns']*1000; y=z[f'case_{cid}_state'];r=table[cid]
 assert r['case_id']==cid
 u2=y[2]**2+y[3]**2
 k=REST*u2/(np.sqrt(1+u2)+1)
 theta=np.degrees(np.arctan2(np.abs(y[2]),y[3]))
 b90=bracket(t,k,.9*r['end_energy_mev']);b60=bracket(t,theta,60.)
 delay=None if b90 is None or b60 is None else [b60[0]-b90[1],b60[1]-b90[0]]
 widths=[b[1]-b[0] for b in [b90,b60] if b is not None]
 row=dict(case_id=cid,sign=r['sign'],event=r['event'],selected=cid in selected_all,
  time_monotonic=bool(np.all(np.diff(t)>0)),finite=bool(np.all(np.isfinite(y))),
  end_time_ps=float(t[-1]),end_energy_mev=float(k[-1]),end_angle_deg=float(theta[-1]),
  endpoint_error_mev=float(abs(k[-1]-r['end_energy_mev'])),
  work_error_mev=float(np.max(np.abs(k-r['initial_energy_mev']-y[4]))),
  t90_bracket_ps=b90,t60_bracket_ps=b60,delay_bracket_ps=delay,
  delay_midpoint_ps=None if delay is None else sum(delay)/2,
  max_event_bracket_ps=max(widths),
  energy_at_12ps_mev=float(np.interp(12.,t,k)) if t[-1]>=12 else None,
  angle_at_12ps_deg=float(np.interp(12.,t,theta)) if t[-1]>=12 else None,
  t90_z_bracket_mm=None if b90 is None else [float(np.interp(v,t,y[1])) for v in b90])
 rows.append(row);curves[cid]=(t,y,k,theta)
sel=[r for r in rows if r['selected']]
valid=[r for r in sel if r['delay_bracket_ps'] is not None]
result=dict(source_experiment='exp_35f0f72c478f6347343b4c04',review_trace='e24ba712a73a41bca8ab71950752d8c3 revise',
 source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in base.iterdir() if p.is_file()},
 saved_trajectory_count=len(ids),selected_saved_count=len(sel),selected_table_count=len(selected_all),
 missing_selected_ids=sorted(set(selected_all)-set(ids)),
 selected_min_delay_ps=min((r['delay_midpoint_ps'] for r in valid),default=None),
 selected_min_delay_lower_ps=min((r['delay_bracket_ps'][0] for r in valid),default=None),
 max_event_bracket_ps=max(r['max_event_bracket_ps'] for r in sel),
 max_endpoint_error_mev=max(r['endpoint_error_mev'] for r in rows),
 max_work_error_mev=max(r['work_error_mev'] for r in rows),
 time_and_finite_pass=all(r['time_monotonic'] and r['finite'] for r in rows),rows=rows,
 limitations=['Saved trajectories were selected by the original solver, not a representative ensemble.',
 'Threshold brackets measure retained sampling resolution, not integration error or experimental uncertainty.',
 '12 ps values use interpolation of saved data only; no new integration.',
 'Prescribed static 3 MV Ez and Btheta, Er=0, plane absorbing electrodes; experimental accessibility unresolved.',
 'Timing separation is conditional; it neither establishes field origin nor repairs PIC energy/geometry gates.'])
Path('orbit_timing.json').write_text(json.dumps(result,indent=2,allow_nan=False))
fig,ax=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
for cid in ids:
 t,y,k,th=curves[cid];rr=next(r for r in rows if r['case_id']==cid)
 color='C0' if rr['selected'] else '0.65'
 alpha=.8 if cid in [1,5] else .3
 label=f'case {cid}, sign={rr["sign"]}' if cid in [1,5] else None
 ax[0,0].plot(t,k,color=color,alpha=alpha,label=label)
 ax[0,1].plot(t,th,color=color,alpha=alpha)
 ax[1,0].plot(y[1],y[0],color=color,alpha=alpha,label=label)
 if rr['selected'] and rr['t90_bracket_ps'] and rr['t60_bracket_ps']:
  ix=[r['case_id'] for r in sel].index(cid)
  for b,cc in [(rr['t90_bracket_ps'],'C1'),(rr['t60_bracket_ps'],'C2')]:
   ax[1,1].plot(b,[ix,ix],color=cc,lw=4);ax[1,1].plot(sum(b)/2,ix,'o',color=cc,ms=4)
ax[0,0].set(xlabel='Actual time (ps)',ylabel='Kinetic energy (MeV)');ax[0,0].legend(fontsize=8)
ax[0,1].set(xlabel='Actual time (ps)',ylabel='Momentum angle to +z (deg)');ax[0,1].axhline(60,color='C2',ls='--')
for a in ax[0]:a.axvline(12,color='k',ls=':',label='12 ps')
ax[1,0].set(xlabel='z (mm)',ylabel='Signed x (mm)');ax[1,0].axvline(0,color='k',ls=':');ax[1,0].axvline(2.5,color='k',ls=':')
ax[1,1].set(xlabel='Actual time (ps)',ylabel='Saved radial MeV case',yticks=range(len(sel)),yticklabels=[r['case_id'] for r in sel])
ax[1,1].plot([],[],'o',color='C1',label='First 90% final K');ax[1,1].plot([],[],'o',color='C2',label='First 60 deg');ax[1,1].legend(fontsize=8)
for a in ax.flat:a.grid(alpha=.2)
fig.suptitle('Exploratory reanalysis: static prescribed fields, Er=0\nSource exp_35f0f72c478f6347343b4c04; x-z orbit plane; blue=saved radial MeV escape')
fig.savefig('orbit_timing.png',dpi=160);plt.close(fig)
lines=['# 保留轨迹的时序结果（探索性）','',f'源实验 exp_35f0f72c478f6347343b4c04；审查追溯 e24ba712a73a41bca8ab71950752d8c3 revise。保存{len(ids)}条，符合末态选择的保存{len(sel)}条，原表共{len(selected_all)}条；缺轨迹ID见JSON。', '', '|case|t90 (ps)|t60 (ps)|Δt区间 (ps)|末事件 (ps)|12ps K (MeV)|12ps角 (deg)|','|---|---|---|---|---|---|---|']
for r in sel:
 lines.append(f'|{r["case_id"]}|{r["t90_bracket_ps"]}|{r["t60_bracket_ps"]}|{r["delay_bracket_ps"]}|{r["end_time_ps"]:.5f}|{r["energy_at_12ps_mev"]:.6g}|{r["angle_at_12ps_deg"]:.5f}|')
lines+=['','时间区间仅是保存点分辨率；端点误差单列，不充当全系统误差界。给定3MV和反向极性尚无实验可达性支持；没有自洽场反馈。不能由本结果认定实验加速机制，也不能将这些时间直接作为PIC所需最短物理窗。','', '![供能与偏转时序](orbit_timing.png)']
Path('ORBIT_TIMING.md').write_text('\n'.join(lines))
print(json.dumps({k:result[k] for k in ['selected_min_delay_ps','selected_min_delay_lower_ps','max_event_bracket_ps','max_endpoint_error_mev','selected_saved_count','max_work_error_mev']}))
