import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('electrode_closeout_inputs')
b=json.loads((p/'electrode_budget.json').read_text());c=json.loads((p/'electrode_control.json').read_text());l=json.loads((p/'electrode_linearity.json').read_text())
# Compact archive of actual computed scalar fields, no solver calls.
def compact(x):
 if isinstance(x,dict):return {k:compact(v) for k,v in x.items() if not isinstance(v,list) or len(v)<30}
 if isinstance(x,list):return [compact(v) for v in x]
 return x
s={'budget':compact(b),'control':compact(c),'linearity':l,'parents':['exp_f746809d1673b2a05684a66d','exp_01bb0dc382f479be95871b57','exp_b19e612157d02d94dbfc2ee8'],'qualification':'探索性静电条件预算；无时间演化或机制归因。'}
Path('electrode_closeout.json').write_text(json.dumps(s,ensure_ascii=False,indent=2,allow_nan=False))
r=b['reference'];fig,ax=plt.subplots(1,2,figsize=(9,3.5))
ax[0].plot(r['surface_theta_deg'],r['surface_voltage_ratio']);ax[0].axhline(r['voltage_ratio'],ls='--',color='black');ax[0].set(xlabel='Source polar angle (degree)',ylabel='V(surface)/V(isolated)',title='R=105 um, centered; static snapshot')
ax[1].bar(['Geometry shift','Mesh Q difference','Image error','Reference boundary max'],[b['max_geometry_shift'],b['mesh_relative'],c['control_relative'],r['boundary_relative_max']]);ax[1].axhline(.1,ls='--',color='red',label='Geometry threshold 10%');ax[1].axhline(.01,ls=':',color='black',label='Mesh/image threshold 1%');ax[1].set_yscale('log');ax[1].set_ylabel('Dimensionless');ax[1].tick_params(axis='x',rotation=25);ax[1].legend(fontsize=7)
fig.suptitle('Exploration: exp_f746809 / exp_01bb0dc; grounded thin conical sheets',fontsize=9);fig.tight_layout();fig.savefig('electrode_closeout.png',dpi=140);plt.close(fig)
print(json.dumps({'keys':list(b),'control_keys':list(c),'max_geometry_shift':b['max_geometry_shift'],'mesh_relative':b['mesh_relative'],'control_relative':c['control_relative']}))
