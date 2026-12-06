import json
from pathlib import Path
import numpy as np
from reduced_energy_budget import energy_budget,read_table
ids=['exp_6bf2b2365bfe84693a621600','exp_a40b97ab6a53c08708096aa8']
r={'runs':{}}
for eid in ids:
 p=Path('dt_inputs')/eid; d=p/'reduced'
 b=energy_budget(d/'field_energy.txt',d/'particle_energy.txt',time_atol=1e-30)
 nl,n=read_table(d/'number.txt');fl,f=read_table(d/'poynting.txt')
 n=np.array(n);f=np.array(f)
 assert fl[8:]==['integrated_energy_loss_'+s+'(J)' for s in ['lo_x','lo_y','lo_z','hi_x','hi_y','hi_z']]
 no_loss=bool(np.all(n[:,2:6]==n[0,2:6]))
 loss=float(np.sum(f[-1,8:]-f[0,8:]))
 r['runs'][eid]={'budget':b,'no_particle_loss':no_loss,'particle_loss_J':0.0 if no_loss else None,'poynting_loss_J':loss,'open_budget_residual':(b['final']['combined_J']-b['initial']['combined_J']+loss)/b['initial']['combined_J'],'initial_step':int(n[0,0]),'initial_time_s':float(n[0,1]),'result':json.loads((p/'pilot_result.json').read_text())}
a,b=[r['runs'][i] for i in ids]
r['energy_pair_difference']=abs(a['budget']['final']['combined_J']-b['budget']['final']['combined_J'])/abs(b['budget']['final']['combined_J'])
r['initial_energy_pair_difference']=abs(a['budget']['initial']['combined_J']-b['budget']['initial']['combined_J'])/abs(b['budget']['initial']['combined_J'])
r['open_budget_closed']=all(v['no_particle_loss'] for v in r['runs'].values())
r['max_open_residual']=max(abs(v['open_budget_residual']) for v in r['runs'].values())
r['interpretation']='所有损失项可核查不等于守恒合格；首行时间、残差与空间误差单独报告。'
Path('dt_comparison.json').write_text(json.dumps(r,indent=2,allow_nan=False))
print(json.dumps({k:v for k,v in r.items() if k!='runs'},indent=2))
