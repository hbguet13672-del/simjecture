"""Independent quadrature control of exp_43236f6950de680a79ff200b.
Retained advice 70166141b9f744b0ab97aef3bf7feb51 (revise).
No new orbit integration. z in mm; Ez in V/m; q work in MeV.
"""
import json,math,hashlib
from pathlib import Path
import numpy as np
from scipy.integrate import quad
src=json.loads(Path('energy_necessity.json').read_text())
ps=json.loads(Path('timing_inputs/axial_table.json').read_text())
checks=[]
for row in src['rows']:
 p=ps[row['case_id']];z=row['end_z_mm'];sig=p['sigma_um']*1e-3
 if p['profile']!='gaussian':continue
 zc=p['z0_mm']+3*sig
 norm=.5*(math.erf((2.5-zc)/(math.sqrt(2)*sig))-math.erf(-zc/(math.sqrt(2)*sig)))
 # Numerically integrate normalized Gaussian in dimensionless u, avoiding narrow-peak quadrature misses.
 u=(z-zc)/sig
 integral,err=quad(lambda t:math.exp(-.5*t*t)/math.sqrt(2*math.pi),u,np.inf,epsabs=2e-14,epsrel=2e-13,limit=200)
 v=p.get('voltage_mv',3.)
 tail=v*integral/norm
 # independent erf total work from initial z to +infinity, plus initial 10 eV.
 total=v*.5*math.erfc((p['z0_mm']-zc)/(math.sqrt(2)*sig))/norm
 ledger=row['energy_mev']-1e-5-row['wz_mev']
 checks.append(dict(case_id=p['case_id'],kind=row['kind'],R_mm=row['return_radius_mm'],H_mm=row['closure_length_mm'],event=row['event'],qualifies=row['eligible_first_escape'],closed_qualifies=row['eligible_first_escape'] and row['kind']=='closed',tail_quadrature_mev=tail,tail_quad_error_mev=err*v/norm,tail_difference_mev=tail-row['remaining_original_ez_upper_mev'],ledger_error_mev=ledger,energy_plus_tail_mev=row['energy_mev']+tail,total_potential_upper_mev=1e-5+total,endpoint_vs_total_error_mev=row['energy_mev']+tail-1e-5-total))
closed=[r for r in checks if r['closed_qualifies']]
result=dict(advice_ref='70166141b9f744b0ab97aef3bf7feb51',parent_experiment='exp_43236f6950de680a79ff200b',threshold_reference='3.15 MeV incident/pre-stack requirement inferred from passage through 10um Al and 109um HD-V2; no repeated subtraction of these layers.',method='Independent adaptive Gaussian quadrature after u=(z-zc)/sigma substitution; normalization and total potential via erf/erfc; no fields/gained import.',all_qualifying_rows=sum(r['qualifies'] for r in checks),closed_qualifying_rows=len(closed),max_tail_difference_mev=max(abs(r['tail_difference_mev']) for r in checks),max_ledger_error_mev=max(abs(r['ledger_error_mev']) for r in checks),max_endpoint_vs_total_error_mev=max(abs(r['endpoint_vs_total_error_mev']) for r in checks),max_closed_extended_energy_mev=max(r['energy_plus_tail_mev'] for r in closed),min_closed_deficit_mev=3.15-max(r['energy_plus_tail_mev'] for r in closed),checks=checks,sources={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in ['energy_necessity.json','timing_inputs/axial_table.json','klir2026.txt']},limitations=['Quadrature error estimate and ledger residual are not certified orbit truncation or experimental uncertainty.','24 qualifying rows include six column references and 18 closed-return configurations; counts are configurations, not probabilities.','Static Gaussian continued to z infinity provides only a conditional upper bound; no external field availability inferred.'])
Path('energy_tail_control.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
print(json.dumps({k:v for k,v in result.items() if k not in ['checks','sources','limitations']}))
