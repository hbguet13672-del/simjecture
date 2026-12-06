import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
b=json.loads(Path('electrode_analysis_inputs/electrode_budget.json').read_text());c=json.loads(Path('electrode_analysis_inputs/electrode_control.json').read_text())
r=b['reference'];sens=max(b['cases'],key=lambda x:abs(x['voltage_ratio']-1))
out={k:b[k] for k in ['max_geometry_shift','mesh_relative']}
out.update(reference_voltage_ratio=r['voltage_ratio'],reference_charge_nc=r['required_charge_nc'],sensitive_charge_nc=sens['required_charge_nc'],sensitive_name=sens['name'],control_relative=c['control_relative'],control_mesh_relative=c['mesh_relative'],boundary_rms_max=max(x['boundary_relative_rms'] for x in b['cases']),boundary_max=max(x['boundary_relative_max'] for x in b['cases']),complete_solver_wall_s=b['elapsed_s']+c['elapsed_s'],source_experiments=['exp_f746809d1673b2a05684a66d','exp_01bb0dc382f479be95871b57'],qualification='Exploration; prescribed positive sphere and grounded thin annular cone sheets, no electrode backside, unknown imposed voltages, no plasma screening or field formation. Self-panel adaptive integration warnings retained; analytic and mesh agreement do not qualify experimental mapping.',review_basis='03e752a12c2440dab83c037521612c98 revise',decision='Retain electrode and source-position sensitivity for source requirements; no dynamic mechanism qualification.')
Path('electrode_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
fig,axs=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
ax=axs[0,0]
for sign in [-1,1]:
 g=r['geometry']; ax.plot(np.array(g['r_mm'])[np.array(g['z_mm'])*sign>0],np.array(g['z_mm'])[np.array(g['z_mm'])*sign>0],color='black')
t=np.linspace(0,2*np.pi,200);ax.plot(.105*np.cos(t),.105*np.sin(t),label='R=105 um source');ax.set(xlabel='r (mm)',ylabel='z from gap centre (mm)',title='Grounded thin cone surfaces; gap 2.5 mm',xlim=(-.2,2),ylim=(-4,4));ax.legend(fontsize=7)
ax=axs[0,1];ax.barh([x['name'] for x in b['cases']],[100*(1-x['voltage_ratio']) for x in b['cases']]);ax.axvline(10,color='red',ls='--');ax.set(xlabel='Reduction in mean surface potential (%)',title='Fixed charge; isolated sphere reference')
ax=axs[1,0]
for x in [r,sens]:ax.plot(x['surface_theta_deg'],x['surface_voltage_ratio'],label=x['name'])
ax.set(xlabel='Source polar angle to +z (deg)',ylabel='Potential / isolated sphere potential',title='Sphere surface; static conditional solution');ax.legend()
ax=axs[1,1]
for mult in [10,30,100]:
 cc=[x for x in c['cases'] if x['radius_over_height']==mult];ax.loglog([x['n'] for x in cc],[x['relative_error'] for x in cc],'o-',label=f'disk radius / height = {mult}')
ax.axhline(.01,color='red',ls='--');ax.set(xlabel='Panels per conductor',ylabel='Relative image-potential error',title='Separate receipt: grounded-plane image control');ax.legend(fontsize=7)
fig.suptitle('EXPLORATION | exp_f746809 / exp_01bb0dc\nElectrostatic snapshot, no time evolution; integration warnings retained')
fig.savefig('electrode_comparison.png',dpi=150);plt.close(fig)
print(json.dumps(out,ensure_ascii=False))
