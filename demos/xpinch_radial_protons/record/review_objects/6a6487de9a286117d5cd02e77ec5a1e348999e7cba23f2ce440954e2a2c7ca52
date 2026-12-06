"""Frozen recovered-source audit; no plasma evolution or new orbit integration.
Plan note_7d3c4c12fbc7254dd2cacced; revised advice b44fcac307a6432888b44d6370d0ae8a.
XLSX read directly from OOXML so formulas and cached values remain distinct.
"""
import json,hashlib,csv,zipfile,xml.etree.ElementTree as ET,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
start=time.monotonic();root=Path('figshare_30860120');manifest=json.loads((root/'DOWNLOAD_MANIFEST_FULL.json').read_text());byid={x['id']:x for x in manifest['files']}
def file(i):return root/byid[i]['local_path']
def native(x):
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,Path):return str(x)
 raise TypeError(str(type(x)))
source=[];failures=[]
for f in manifest['files']:
 p=root/f['local_path'];h=hashlib.sha256();m=hashlib.md5();sz=0
 with p.open('rb') as stream:
  for block in iter(lambda:stream.read(1048576),b''):h.update(block);m.update(block);sz+=len(block)
 good=sz==f['expected_bytes'] and m.hexdigest()==f['expected_md5'] and h.hexdigest()==f['sha256']
 source.append({'id':f['id'],'name':f['name'],'path':str(p),'bytes':sz,'sha256':h.hexdigest(),'md5':m.hexdigest(),'verified':good})
 if not good:failures.append(f['id'])
ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
books={}
for fid in [60402968,60402971,60403490]:
 with zipfile.ZipFile(file(fid)) as z:
  strings=[''.join(t.itertext()) for t in ET.fromstring(z.read('xl/sharedStrings.xml'))] if 'xl/sharedStrings.xml' in z.namelist() else []
  sheets={}
  for n in z.namelist():
   if n.startswith('xl/worksheets/sheet') and n.endswith('.xml'):
    cells={}
    for c in ET.fromstring(z.read(n)).findall('.//s:c',ns):
     v=c.find('s:v',ns);inline=c.find('s:is',ns);formula=c.find('s:f',ns)
     val=v.text if v is not None else ''.join(inline.itertext()) if inline is not None else None
     if c.get('t')=='s' and val is not None:val=strings[int(val)]
     elif val is not None and c.get('t') not in ['str','inlineStr','e']:
      try:val=float(val)
      except ValueError:pass
     if val is not None or formula is not None:cells[c.get('r')]={'cached_value':val,'type':c.get('t'),'formula':formula.text if formula is not None else None,'formula_attributes':formula.attrib if formula is not None else {}}
    sheets[n]=cells
  books[str(fid)]={'name':byid[fid]['name'],'sheets':sheets,'evaluation':'No formulas recalculated. Shared formula followers preserve reference/si and cached values.'}
Path('recovered_xlsx_cells.json').write_text(json.dumps(books,ensure_ascii=False,indent=2))
# Independent readers check every numeric row, not just extrema.
arrays={};checks=[]
for fid in [60402974,60403220,60403007,60403247,60403145,60403475,60403523,60403505,60403499]:
 p=file(fid);delimiter=';' if fid==60403145 else ',' if fid in [60402974,60403220,60403007,60403247] else None
 a=np.loadtxt(p,delimiter=delimiter,encoding='utf-8-sig')
 text=p.read_text(encoding='utf-8-sig').splitlines();b=np.array([[float(v) for v in row.split(delimiter)] if delimiter else [float(v) for v in row.split()] for row in text if row.strip()]);assert a.shape==b.shape
 arrays[fid]=a
 checks.append({'id':fid,'shape':list(a.shape),'reader_max_abs_difference':float(np.max(np.abs(a-b))),'time_min_file_unit':float(a[0,0]),'time_max_file_unit':float(a[-1,0]),'median_dt_file_unit':float(np.median(np.diff(a[:,0]))),'monotonic_time':bool(np.all(np.diff(a[:,0])>0)),'amplitude_min_file_unit':float(a[:,1].min()),'amplitude_max_file_unit':float(a[:,1].max()),'amplitude_unit':'unknown unless explicitly labeled; no A/kA or local-field inference'})
transforms=[]
for shot,rawid,outid in [('3369',60403007,60402974),('3366',60403247,60403220)]:
 a=arrays[rawid];b=arrays[outid];scale=float(a[:,1].max());offset=a[:,0]*1e9-b[:,0];err=b[:,1]-a[:,1]/scale
 transforms.append({'shot':shot,'raw_id':rawid,'export_id':outid,'rows':len(a),'raw_seconds_to_export_ns_shift':float(np.median(offset)),'max_time_transform_residual_ns':float(np.max(np.abs(offset-np.median(offset)))),'raw_signal_peak':scale,'max_normalization_residual':float(np.max(np.abs(err))),'identity_status':'numerical transform correspondence, not calibration or trigger validation'})
# Remote probe acquisition metadata, no local E inversion.
p=file(60403070)
with p.open() as st:rows=list(csv.reader(st))
probe=np.array([[float(row[3]),float(row[4])] for row in rows]);probe_headers=[row[:3] for row in rows[:6]]
images=[]
for fid in [60403619,60403766,60403607,60403613,60403430]:
 with Image.open(file(fid)) as im:
  images.append({'id':fid,'name':byid[fid]['name'],'width_px':im.width,'height_px':im.height,'mode':im.mode,'dpi':[float(x) for x in im.info.get('dpi',[])],'resolution_unit_tag':im.tag_v2.get(296),'interpretation':'scanner metadata only; no independent object-to-pixel calibration inferred'})
# Explicit measurement versus inversion table.
mapping=[
 {'shot':'3366','source_ids':'60402968;60403619;60403766','paper':'Fig.4','quantity':'gap and detector geometry','value':'E4 cached 2.7032786885 mm, formula 4.85/18.3*10.2; detector 95 mm; 10 um Al; grid A-4; 20 mm cylinder','kind':'recorded setup; cached gap derived from image ratio','time_basis':'time-integrated films','allowed':'conditional geometry/diagnostic construction','missing':'full detector pose and calibrated grid registration'},
 {'shot':'3369?','source_ids':'60402968;60402974;60403007','paper':'Fig.2/3','quantity':'identity and derivative waveform','value':'row B5 literally 3069; filename 3366and3369; normalized output dIdt','kind':'unresolved row identity; raw/export numerical correspondence','time_basis':'raw s; export presumed ns, measured transform reported','allowed':'export transformation and sampling audit','missing':'authoritative row identity, normalization and synchronization recipe'},
 {'shot':'3366','source_ids':'60403247;60403220','paper':'Fig.4','quantity':'raw/export derivative','value':'raw amplitude unknown; output peak 1','kind':'recorded derivative channel and normalized processing','time_basis':'raw s; shifted export presumed ns','allowed':'sampling/transform audit','missing':'coil sensitivity, integration baseline, signed I calibration'},
 {'shot':'3366/3369 conditional','source_ids':'60402971','paper':'Fig.3/4 timing','quantity':'cable delay and channel distance','value':'I4 87.8 ns; I8 89.35 ns; I12 90.85 ns; nTOF 0.65/1.3 m','kind':'setup/calibration worksheet; formulas and cached values retained','time_basis':'scope-relative ns; applicability not automatically assigned','allowed':'identify needed corrections','missing':'uncertainties and complete per-shot trigger chain'},
 {'shot':'unknown for standalone 3526.csv','source_ids':'60403070','paper':'unassigned','quantity':'remote B-dot','value':'16 ps nominal sample; label B dot probe; 3526.csv filename conflicts with unqualified 3369 association','kind':'raw remote derivative acquisition','time_basis':'scope s','allowed':'acquisition metadata','missing':'identity, local-field transfer, amplitude/sign and impulse response'},
 {'shot':'9591','source_ids':'60403490;60403505;60403499;60403502','paper':'XP supplementary/other campaign; not Fig.4 same-shot','quantity':'current channels and geometry','value':'2.5 mm; 455 kA peak; 65 ns; E-91 at 90-91 mm','kind':'other-shot records','time_basis':'separate scopes; not a MAIZE field measurement','allowed':'separate experimental constraints','missing':'same-shot linkage to MAIZE witnesses'},
 {'shot':'3366','source_ids':'klir2026.txt','paper':'Fig.4','quantity':'current at emission and duration','value':'Rogowski 260+-10 kA; shadow inversion 240+-30 kA; <1 ns from penumbra and current variation','kind':'reported measurement; magnetic inversion; conditional duration inference respectively','time_basis':'HXR-correlated inferred proton episode','allowed':'necessary-condition comparison with stated uncertainty','missing':'local Ez sign, integral, history; direct proton chronometry'}]
with Path('shot_source_units.csv').open('w',newline='') as out:
 w=csv.DictWriter(out,fieldnames=list(mapping[0]));w.writeheader();w.writerows(mapping)
fig,ax=plt.subplots(2,2,figsize=(10,6.5))
for shot,rawid,outid in [('3369',60403007,60402974),('3366',60403247,60403220)]:
 a=arrays[rawid];b=arrays[outid];ax[0,0].plot(b[:,0],b[:,1],label=shot,lw=.7);ax[0,1].plot(b[:,0],b[:,1]-a[:,1]/a[:,1].max(),label=shot,lw=.7)
ax[0,0].set(xlim=(-30,160),xlabel='Export time (presumed ns; zero not revalidated)',ylabel='dI/dt export (normalized, a.u.)',title='IDs 60402974 / 60403220');ax[0,0].legend()
ax[0,1].set(xlabel='Export time (presumed ns)',ylabel='Export - raw/raw peak (a.u.)',title='Rowwise transformation control')
a=arrays[60403505];ax[1,0].plot(a[:,0]*1e9,a[:,1],lw=.7);ax[1,0].set(xlabel='9591 scope time (ns; independent zero)',ylabel='ISC file amplitude (unit unverified)',title='ID 60403505: separate XP shot')
ax[1,1].axis('off');ax[1,1].text(0,1,'Complete v1 source coverage: 211 / 211\nSHA256 + public MD5 + bytes checked\n\nXLSX B5 = 3069 (preserve identity doubt)\nNormalized dI/dt is not calibrated I(t)\nRemote B-dot is not local Ez\nFilm geometry exists; full pose still needed\n\nEarlier 134-file receipt remains historical',va='top',fontsize=10)
fig.suptitle('Figshare 30860120.v1 recovered-source audit — exploration; no field-source attribution',fontsize=11);fig.tight_layout();fig.savefig('recovered_data_audit.png',dpi=145);plt.close(fig)
r={'plan':'note_7d3c4c12fbc7254dd2cacced','advice_ref':'b44fcac307a6432888b44d6370d0ae8a','doi':'10.6084/m9.figshare.30860120.v1','inventory_count':len(source),'verified_bytes':sum(x['bytes'] for x in source),'hash_failures':len(failures),'hash_failure_ids':failures,'sources':source,'books_output':'recovered_xlsx_cells.json','numeric_reader_checks':checks,'raw_export_transforms':transforms,'standalone_probe_headers':probe_headers,'probe_dt_ps':float(np.median(np.diff(probe[:,0]))*1e12),'images':images,'shot_mapping':mapping,'discriminating_constraint':True,'constraint_scope':'Original acquisition intervals and raw/export transforms constrain whether current timing can resolve retained threshold gaps; not a local Ez measurement. Actual detector geometry permits a future calibrated mapping but present external-field/pose inputs are incomplete.','local_ez_measurement_found':False,'local_ez_absence_scope':'No identified local Ez measurement among inspected tables, waveforms, acquisition metadata, and detector records; full byte inventory verified but not every image interpreted. No universal absence claim.','timing_route':{'complete_cycle_estimate_s':650,'decision_change':'determine if existing current acquisition can test 15-17 ps retained threshold gaps; classify direct versus model-dependent timing use','inputs_available':'raw 0.2 ns Rogowski grid and published <1 ns inferred emission; three retained trajectory histories','missing':'local Ez/B synchronization, signed local-field transfer and response uncertainty'},'acceptance_route':{'complete_cycle_estimate_s':1100,'decision_change':'conditional detector-compatible subset only if pose and exterior transport specified','inputs_available':'95 mm source-detector distance; grid magnification 26:69 in paper; raw scanner images and setup table','missing':'full detector pose/registration, exterior field map and accepted physical source; no reliable same-ray map from 5 mm proxy exit','launch':False},'next_test':'timing resolving-power comparison using existing histories, acquisition grids and stated signal definitions; do not infer field duration from total current','elapsed_s':time.monotonic()-start}
Path('data_audit.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,default=native));print(json.dumps({k:r[k] for k in ['inventory_count','verified_bytes','hash_failures','discriminating_constraint','elapsed_s']}))
