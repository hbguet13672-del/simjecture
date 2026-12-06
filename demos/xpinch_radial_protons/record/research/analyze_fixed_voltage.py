"""Retained-data diagnostics following revised advice eb6bf13c53294532afd08e532c1480df. No orbit integration."""
import json,math,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from axial_cold_start import energy,fields,C,Q,REST
from finite_return import byfield

pair=json.loads(Path('voltage_inputs/voltage_pair.json').read_text());ctrl=json.loads(Path('voltage_inputs/voltage_controls.json').read_text());tr=np.load('voltage_inputs/voltage_traces.npz')
rows=[];fig,ax=plt.subplots(2,3,figsize=(14,8));colors={1:'tab:blue',5:'tab:orange',229:'tab:green'}
max_err=0.;max_power=0.
for r in pair['rows']:
 k=f"case{r['case_id']}_V{r['voltage_mv']}";t=tr[k+'_t_ns'];y=tr[k+'_state'];x,z,ux,uz,w=y
 u2=ux*ux+uz*uz;gamma=np.sqrt(1+u2);K=energy(ux,uz)
 # Additive relativistic partition convention: K_i=p_i*v_i/(gamma+1).
 kr=REST*ux*ux/(gamma+1);kz=REST*uz*uz/(gamma+1)
 p=r['parameters'];by=np.array([byfield(p,float(xx),float(zz),'closed',5.,5.) for xx,zz in zip(x,z)]);ez=np.array([fields(p,float(xx),float(zz))[1] for xx,zz in zip(x,z)])
 vx=C*ux/gamma;vz=C*uz/gamma
 pr=-Q*vx*vz*by; pz=Q*vz*vx*by
 max_power=max(max_power,float(np.max(abs(pr+pz))));max_err=max(max_err,float(np.max(abs(K-1e-5-w))))
 end=dict(case_id=r['case_id'],voltage_mv=r['voltage_mv'],sign=p['sign'],current_ka=p['I_kA'],event=r['event'],end_ns=r['end_ns'],end_x_mm=float(x[-1]),end_z_mm=float(z[-1]),energy_mev=float(K[-1]),wz_mev=float(w[-1]),wr_mev=0.,angle_deg=r['angle_deg'],kr_mev=float(kr[-1]),kz_mev=float(kz[-1]),ez_v_per_m=float(ez[-1]),by_t=float(by[-1]),btheta_t=float(by[-1]*np.sign(x[-1])),aperture_loss=r['aperture_loss'],conductor_loss=r['conductor_loss'],axis_crossed=r['axis_crossed'],qualifies_315=r['qualifies_315'])
 rows.append(end);color=colors[r['case_id']];ls='-' if r['voltage_mv']==3.3 else '--';label=f"case{r['case_id']} {r['voltage_mv']}MV"
 ax[0,0].plot(x,z,ls,color=color,label=label);ax[0,1].plot(t*1000,kr,ls,color=color);ax[0,2].plot(t*1000,kz,ls,color=color);ax[1,0].plot(t*1000,w,ls,color=color);ax[1,1].plot(t*1000,(K-1e-5-w)*1e6,ls,color=color)
for a,ttl,xl,yl in [(ax[0,0],'Saved meridional paths, y=0','signed x [mm]','z [mm]'),(ax[0,1],'Radial kinetic partition','time [ps]','K_r [MeV]'),(ax[0,2],'Axial kinetic partition','time [ps]','K_z [MeV]'),(ax[1,0],'Independently accumulated axial work','time [ps]','W_z [MeV]'),(ax[1,1],'Work consistency, not plasma closure','time [ps]','K-K0-W_z [eV]')]:a.set(title=ttl,xlabel=xl,ylabel=yl);a.grid(alpha=.2)
xx=np.linspace(-5,5,300);ext=np.maximum(abs(xx)-.5,0)/math.tan(math.pi/6);ax[0,0].plot(xx,-ext,'k:',lw=.7);ax[0,0].plot(xx,2.5+ext,'k:',lw=.7);ax[0,0].set_ylim(-.1,3);ax[0,0].legend(fontsize=7)
dts=ctrl['dt_ns'];
for ch in ctrl['checks']:ax[1,2].loglog(np.array(dts)*1000,np.maximum(ch['angle_errors_deg'],1e-12),'o-',color=colors[ch['case_id']],alpha=.6)
ax[1,2].axhline(.2,color='r',ls=':',label='frozen 0.2 deg');ax[1,2].set(title='Independent Boris vs DOP853',xlabel='Boris dt [ps]',ylabel='angle difference [deg]');ax[1,2].legend(fontsize=8);ax[1,2].grid(alpha=.2)
fig.suptitle('EXPLORATORY prescribed static fields; Er=Etheta=Br=Bz=0; 10 eV start\nexp_cc656b4c0e491fa4ac6f77f9 + exp_66c29cf430cff670f88fbd70; stop at FIRST event',fontsize=10);fig.tight_layout(rect=(0,0,1,.94));fig.savefig('fixed_voltage_diagnostics.png',dpi=150);plt.close(fig)
# Conditional field slice, not a self-generated field or measured data.
p=pair['rows'][1]['parameters'];xx=np.linspace(-5,5,241);zz=np.linspace(0,2.5,161);BB=np.array([[byfield(p,float(x),float(z),'closed',5.,5.) for x in xx] for z in zz]);fig,axs=plt.subplots(1,2,figsize=(10,3.8));m=axs[0].pcolormesh(xx,zz,BB,shading='auto',cmap='RdBu_r');fig.colorbar(m,ax=axs[0],label='By [T]');axs[0].set(title='Prescribed By; case1, 3.3MV, y=0',xlabel='signed x [mm]',ylabel='z [mm]');zp=np.linspace(0,.12,400);ee=np.array([fields(p,0.,float(z))[1] for z in zp]);axs[1].plot(zp*1000,ee/1e9);axs[1].set(title='Prescribed Gaussian Ez; Er=0',xlabel='z [um]',ylabel='Ez [GV/m]');fig.suptitle('EXPLORATORY static conditional fields; no plasma feedback or conducting-potential boundary solution',fontsize=9);fig.tight_layout();fig.savefig('fixed_voltage_fields.png',dpi=150);plt.close(fig)
result=dict(advice_ref='eb6bf13c53294532afd08e532c1480df revise',parent_experiment='exp_cc656b4c0e491fa4ac6f77f9',control_experiment='exp_66c29cf430cff670f88fbd70',rows=rows,qualifying_33=pair['qualifying_33'],controls_pass=ctrl['controls_pass'],max_work_residual_mev=max_err,max_pointwise_magnetic_power_sum_w=max_power,partition_definition='K_i=mc^2*u_i^2/(gamma+1)=p_i*v_i/(gamma+1); additive convention K=Kr+Kz for utheta=0, not separate electric work. Relativistic kinetic energy has no unique coordinate energy split.',field_components='Er=Etheta=Br=Bz=0; Ez(z), Btheta(r,z). By is signed Cartesian y field on y=0; Btheta=sign(x)*By. All static.',boundary='L=2.5mm; hole radius 0.5mm; cone half-angle30deg as loss surface only. R=H=5mm closed B envelope. r=5mm proxy exit; no detector mapping. Ez does not satisfy conducting-cone potentials.',interpretation='Controlled case1 survives the frozen necessary-energy/angular proxy at3.3MV. Prioritize actual local supply and reverse-relative Ez formation; retain axial and radial experimental explanations unresolved. Same-B zero-Ez checks total energy, not physical field generation. No new scans or evolution.',new_input_required=['local vector E/B vs time and current','actual path-integrated supply and return geometry','azimuth-resolved measurements with pose, calibration and uncertainty'],sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['voltage_inputs/voltage_pair.json','voltage_inputs/voltage_controls.json','voltage_inputs/voltage_traces.npz']})
Path('fixed_voltage_findings.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in result.items() if k in ['qualifying_33','controls_pass','max_work_residual_mev','max_pointwise_magnetic_power_sum_w']}))
