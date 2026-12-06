import json,time,hashlib
from pathlib import Path
s=time.monotonic()
a=json.loads(Path('source_data/field_source_bounds.json').read_text());b=json.loads(Path('source_data/field_source_control.json').read_text())
r={'reference':a['reference'],'summary':a['summary'],'control_max_relative':b['control_max_relative'],'control_pass':b['control_pass'],'limitations':b['limitations'],'inputs':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['source_data/field_source_bounds.json','source_data/field_source_control.json']},'interpretation':'2864 conditional-grid overlaps preserve positive electron-loss and positive beam-wake sources; bare negative beam electrostatics has inward force on outward protons. Necessary budgets do not identify experimental mechanisms.','next_intervention':'matched neutral initial particle loading; equal-energy localized electron radial versus axial directed momentum interventions and unperturbed baseline; allow charge separation and Maxwell feedback; record input energy/current and full ledger.','wall_seconds':time.monotonic()-s}
Path('field_source_summary.json').write_text(json.dumps(r,indent=2))
