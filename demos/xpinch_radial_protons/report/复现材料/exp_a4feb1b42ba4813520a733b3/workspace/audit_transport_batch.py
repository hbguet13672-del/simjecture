import subprocess,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
cases={'baseline':'exp_3ef75f42c31fe3f4f04eb306','radial':'exp_3aea2456b564c149df5c7ccb','axial':'exp_089311f8237a6f601f390a9a'}
a={}
for c,e in cases.items():
 subprocess.run(['python','audit_transport_cases.py','--case',c,'--experiment',e,'--status','exploration; failed artifact declaration' if c=='radial' else 'exploration'],check=True)
 a[c]=json.loads(Path('transport_'+c+'_audit.json').read_text())
r=a['radial'];z=a['axial'];delta=r['hydrogen_gain_j']-z['hydrogen_gain_j'];res=abs(r['closure_j'])+abs(z['closure_j']);s={c:json.loads((Path('transport_audit_inputs')/c/'transport_source_record.json').read_text()) for c in cases}
source_rel=abs(s['radial']['external_energy_j']-s['axial']['external_energy_j'])/abs(s['radial']['external_energy_j'])
out={'source_experiments':cases,'cases':a,'radial_minus_axial_h_gain_j':delta,'paired_abs_residual_sum_j':res,'paired_residual_over_response':res/abs(delta),'required_max_residual_j':.2*abs(delta),'energy_matching_relative':source_rel,'same_selected_position_weight':s['radial']['selected_position_weight_sha256']==s['axial']['selected_position_weight_sha256'],'same_selected_population':s['radial']['selected_macro_n']==s['axial']['selected_macro_n'],'supplied_per_selected_electron_ev':{c:s[c]['external_energy_j']/s[c]['selected_electron_number']/1.602176634e-19 for c in ['radial','axial']},'source_energy_gate':source_rel<1e-10,'work_l1_gate':max(r['work_weighted_l1_relative'],z['work_weighted_l1_relative'])<.05,'residual_gate':res<.2*abs(delta),'spatial_gate':'not executed; unchanged periodic comparison is unidentified before refinement','original_residuals_preserved':True,'vacuum_subtraction':False,'surface_charge_flux_recoverable':False,'synchronized_Maxwell_source_balance_recoverable':False,'conclusion':'Conditional transport response remains unidentified. Native final quadrature agreement does not repair the complete residual. No experimental mechanism credit.'}
Path('transport_pair_audit.json').write_text(json.dumps(out,indent=2,allow_nan=False))
fig,ax=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
for c,e in cases.items():
 h=json.loads((Path('transport_audit_inputs')/c/'transport_history.json').read_text());ax[0].plot([x['time_s']*1e12 for x in h],[x['sphere_net_charge_nc'] for x in h],label=c)
ax[0].set(xlabel='t (ps)',ylabel='Net sphere charge (nC)',title='R=105 um, center z=1250 um');ax[0].legend()
ax[1].bar(cases.keys(),[a[c]['hydrogen_gain_j'] for c in cases]);ax[1].set(ylabel='Hydrogen gain (J)',title='Total H kinetic increase plus losses')
ax[2].bar(['radial |R|','axial |R|','|H difference|','0.2|difference|'],[abs(r['closure_j']),abs(z['closure_j']),abs(delta),.2*abs(delta)]);ax[2].set(yscale='log',ylabel='Energy (J)',title='Frozen attribution gate fails');ax[2].tick_params(axis='x',rotation=30)
fig.suptitle('12 ps conditional periodic CH2 | exploration\nBaseline exp_3ef75f42; radial exp_3aea2456 (artifact failure); axial exp_089311f8')
fig.savefig('transport_comparison.png',dpi=140)
