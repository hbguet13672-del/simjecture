"""Control of recovered-source interpretation. No orbit/plasma execution.
Parent exp_14db772b885bb52da18d2316; revised advice b44fcac307a6432888b44d6370d0ae8a.
Preserves prior exploratory assertion and tests its physical mapping, not file hashes again.
"""
import json, csv, hashlib, re, time
from pathlib import Path
import numpy as np
import openpyxl, xlrd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
start=time.monotonic()
root=Path('figshare_30860120')
m=json.loads((root/'DOWNLOAD_MANIFEST_FULL.json').read_text());byid={x['id']:x for x in m['files']}
def path(i):return root/byid[i]['local_path']
prior=json.loads(Path('data_audit.json').read_text());xml=json.loads(Path('recovered_xlsx_cells.json').read_text())
source_ids=[60402968,60402971,60402980,60403034,60403298,60403058,60403325,60403046,60403307,60403073,60403295,60403070,60402974,60403007,60403220,60403247,60403529]
selected_sources=[{'id':i,'name':byid[i]['name'],'sha256':hashlib.sha256(path(i).read_bytes()).hexdigest(),'matches_full_manifest':hashlib.sha256(path(i).read_bytes()).hexdigest()==byid[i]['sha256']} for i in source_ids]
books={};cells=[];mismatches=[]
selections={60402968:['B4','E3','E4','F4','G4','J3','J4','K3','K4','M3','M4','S4','T4','AG4','AJ4','B5','E5','T5'],60402971:['E3','F3','I3','D4','F4','I4','D8','I8','D12','I12','D9','E9','H9','I9','D10','E10','H10','I10','D16','I16']}
for fid,coords in selections.items():
 wf=openpyxl.load_workbook(path(fid),data_only=False);wv=openpyxl.load_workbook(path(fid),data_only=True)
 sheet=wf.sheetnames[0];f=wf[sheet];v=wv[sheet];old=next(iter(xml[str(fid)]['sheets'].values()))
 for c in coords:
  form=f[c].value if f[c].data_type=='f' else None;cache=v[c].value
  prev=old.get(c,{})
  def equal(a,b):return abs(a-b)<1e-12 if isinstance(a,(int,float)) and isinstance(b,(int,float)) else a==b
  ok=equal(cache,prev.get('cached_value')) and (form.lstrip('=') if form else None)==prev.get('formula')
  if not ok:mismatches.append([fid,c])
  cells.append({'file_id':fid,'sheet':sheet,'cell':c,'formula':form,'cached_value':cache,'literal_value':f[c].value if form is None else None,'agrees_with_preserved_ooxml':ok,'uncertainty':'not supplied in inspected cell; cache precision is not experimental accuracy'})
 books[fid]=(wf,wv)
# Independently evaluate only the two explicitly simple image-ratio formulas.
s=books[60402968][1].active
ratios=[{'shot_label':s['B'+str(r)].value,'cell':'E'+str(r),'formula':books[60402968][0].active['E'+str(r)].value,'recomputed_mm':4.85/18.3*x,'cached_mm':s['E'+str(r)].value,'cache_difference_mm':abs(4.85/18.3*x-s['E'+str(r)].value),'kind':'image-ratio derived setup; pixel/length uncertainty not supplied'} for r,x in [(4,10.2),(5,10.4)]]
xls=xlrd.open_workbook(path(60402980));sh=xls.sheet_by_index(0);shotcells=[]
for shot in [3362,3366,3369]:
 c=next(c for c in range(sh.ncols) if sh.cell_value(1,c)==shot)
 for r in [1,4,5,7,8,12,15,16,18,19,23,27]:
  col=openpyxl.utils.get_column_letter(c+1)
  shotcells.append({'file_id':60402980,'sheet':sh.name,'shot':shot,'cell':col+str(r+1),'row_label':sh.cell_value(r,1),'value':sh.cell_value(r,c),'uncertainty':'not supplied; binary XLS read as stored values, formulas not extracted'})
# Named metadata lines only. No inference of physical instrument response from a model name.
scopes={str(i):path(i).read_text() for i in [60403034,60403298]}
lines={i:[line for line in text.splitlines() if any(x in line for x in ['Anode_Rog_1:', 'NTOFA:', 'NTOFB1:', 'pcd_C:'])] for i,text in scopes.items()}
rawchecks=[]
for shot,rawid,outid in [('3369',60403007,60402974),('3366',60403247,60403220)]:
 raw=np.array([[float(x) for x in row] for row in csv.reader(path(rawid).open()) if row]);out=np.array([[float(x) for x in row] for row in csv.reader(path(outid).open()) if row]);offset=raw[:,0]*1e9-out[:,0]
 rawchecks.append({'shot_by_filename':shot,'raw_id':rawid,'export_id':outid,'rows':len(raw),'offset_ns':float(np.median(offset)),'offset_residual_ns':float(np.ptp(offset)),'normalization_residual':float(np.max(abs(out[:,1]-raw[:,1]/raw[:,1].max()))),'physical_zero':'not recovered from numerical offset alone','signed_current_or_local_ez_calibration':False})
# Explicit mapping gates are interpretation, not discoveries of universal absence.
routes=[{'route':'same_shot_timing','status':'blocked','available':[{'source':'60402968 List1 B4/M3/M4','value':'3366 / ns / 80; HXR entry','uncertainty':'not supplied in cell'},{'source':'60402971 sheet 3362 F4/I4','value':'87.8 ns delay cache and formula','uncertainty':'not supplied; applicability to 3366/3369 unresolved'},{'source':'60402980 W2/W8; Z2/Z8','value':'shot3366/3369 NTOF-A PMT delay 21.5 ns','uncertainty':'not supplied; distinct from H9=22.5 ns in sheet3362'},{'source':'60403298 Anode_Rog_1','value':'86 ns cable delay; attenuation31.6','uncertainty':'not supplied; distinct metadata conventions need reconciliation'}],'needed':['Verified per-shot common emission/field time origin and delay uncertainty/impulse response','Measurement-to-local-Ez relation giving relative polarity, path integral and duration','Relationship between HXR episode / remote dI/dt and the actual accelerating local field'],'decision_if_present':'Exclude a witness only if its necessary field-duration/path-work condition fails beyond propagated uncertainty in the same geometry. Otherwise retain as conditionally admissible.','current_decision':'No necessary local-field condition can be tested. Do not compare 0.2ns/16ps sampling to 15-17ps trajectory gaps as a physical exclusion.','complete_cycle_seconds_if_inputs_available':2400,'cost_basis':'planning upper bound including preparation300/execution300/control500/interpretation600/review500/reserve200; not measured physical-test cost'}, {'route':'detector_acceptance','status':'blocked','available':[{'source':'60402968 List1 B4/T4','value':'3366, E2-66+RCF,95mm,10umAl,gridA-4,20mm cylinder','uncertainty':'not supplied'},{'source':'klir2026.txt Fig1/Fig4','value':'source-grid26mm/grid-detector69mm, bar0.4mm; 10umAl+109umHD-V2 penetration >=3.15MeV','uncertainty':'no full response/registration covariance'},{'source':'60403619 / 60403766 (prior metadata audit)','value':'original CR39/RCF images available; scanner metadata alone not object-to-model registration','uncertainty':'no inferred calibration'}],'needed':['Detector pose, active mask and grid/image registration relative to the orbit coordinates with uncertainty','Exterior field/return-current transport from r=5mm to the actual detector and its uncertainty','Energy-loss/response and calibrated alignment for the selected film/proton diagnostic; particle weights for any yield inference'],'decision_if_present':'Reject a witness for this diagnostic only when supported transport/response maps it outside the observed acceptance beyond uncertainty; compatible trajectories remain conditional on field generation.','current_decision':'No uniquely supported map from proxy first-exit energy/angle to observed film; no acceptance fractions or yields computed.','complete_cycle_seconds_if_inputs_available':2400,'cost_basis':'planning upper bound including preparation400/execution300/control500/interpretation500/review500/reserve200; not measured physical-test cost'}]
# The earlier True is retained for provenance and explicitly superseded in interpretation.
result={'parent_experiment':'exp_14db772b885bb52da18d2316','plan':'note_94c6ae5edd9adb2e5096f384','advice_ref':'b44fcac307a6432888b44d6370d0ae8a','stage':'exploration','source_inventory':{'observed_version':'30860120.v1','files':prior['inventory_count'],'verified_bytes_prior_receipt':prior['verified_bytes'],'byte_integrity_scope':'all211 in parent; no rehash of unselected large files here','parsed_scope':'3 XLSX books and9 numeric tables in parent; selected cells of2 XLSX, one XLS sheet,2 scope text files,4 raw/export files,probe header and label records in this control; other images/binaries not fully interpreted'},'selected_sources':selected_sources,'cell_checks':cells,'cell_mismatches':len(mismatches),'mismatch_locations':mismatches,'image_ratio_checks':ratios,'xls_shot_cells':shotcells,'scope_metadata_lines':lines,'raw_export_checks':rawchecks,'identity_conflicts':[{'source':'60402968 List1 B5','literal':3069,'filename_context':'3366and3369; row detector names end69','decision':'do not silently change3069 to3369'},{'source':'60402971','sheet_name':'3362','decision':'do not transfer delays to3366/3369 without confirmation'},{'source':'60403070','filename':'3526.csv','decision':'standalone probe shot not reassigned'}],'prior_discriminating_constraint':prior['discriminating_constraint'],'discriminating_constraint':False,'supersession_reason':'The prior True has no explicit calibrated measurement-to-local-field or detector mapping. Sampling/normalization and setup availability do not satisfy the frozen discriminatory-constraint definition. Parent receipt remains unchanged.','routes':routes,'downstream_physical_comparison_launched':False,'planning_exit':'blocked','mechanism_verdict':'unresolved; source reading neither falsifies axial work nor establishes radial field formation','elapsed_s':time.monotonic()-start}
Path('constraint_control.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
with Path('constraint_cells.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(cells[0]));w.writeheader();w.writerows(cells)
fig,ax=plt.subplots(1,3,figsize=(11.2,3.9),gridspec_kw={'width_ratios':[1,1.1,1.3]})
ax[0].bar(['Proxy reference','3366 E4 cache'],[2.5,s['E4'].value],color=['gray','steelblue']);ax[0].set(ylabel='A-K gap (mm)',ylim=(0,3.3),title='Setup is shot-specific');ax[0].tick_params(axis='x',rotation=15);ax[0].text(.02,.94,'ID60402968 List1\nImage-ratio derived E4\nUncertainty not supplied',transform=ax[0].transAxes,va='top',fontsize=8)
ax[1].axis('off');ax[1].text(0,1,'Timing route: BLOCKED\n\nScope metadata: 86 ns cable delay\nDelay book sheet3362:87.8 ns\nNTOF book:21.5 ns PMT delay\nDelay book:H9=22.5 ns\n\nDifferent conventions/shot labels\nNo common local-field clock\nNo local Ez transfer relation\nNo forced alignment',va='top',fontsize=9)
ax[2].axis('off');ax[2].text(0,1,'Detector route: BLOCKED\n\n3366 E2-66: distance95 mm\nPaper grid:26+69 mm\n10 um Al +109 um HD-V2\n\nNo supported r=5mm-to-film map\nPose/registration and exterior field\nremain unspecified in inspected inputs\nNo yield from representative counts',va='top',fontsize=9)
fig.suptitle('Recovered constraint control — exploration; no mechanism discrimination',fontsize=11)
fig.text(.02,.02,'Sources:60402968/60402971/60402980/60403298 + Klir2026 Fig1/4; static setup, ns scope/delay bases distinct; no plasma rerun.',fontsize=8)
fig.tight_layout(rect=(0,.07,1,.94));fig.savefig('constraint_routes.png',dpi=155);plt.close(fig)
print(json.dumps({k:result[k] for k in ['cell_mismatches','discriminating_constraint','planning_exit','elapsed_s']}))
