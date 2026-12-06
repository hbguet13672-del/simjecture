"""已执行来源控制的紧凑图件与出口；不积分轨迹、不演化场。
追溯 advice b00c59217270491d8053e23876aa9967 (revise),
exp_14db772b885bb52da18d2316 / exp_d7c71b5f41d373c7d6c308eb /
exp_990cdf121174b3599543b59e；沿用原 recovered_data_audit 累计额度。
"""
import json, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9})
def read(p): return json.loads(Path(p).read_text())
a=read('data_audit.json'); c=read('constraint_control.json'); f=read('shared_formula_control.json')
m=read('figshare_30860120/DOWNLOAD_MANIFEST_FULL.json')
entries={x['id']:x for x in m['files']}
def path(i): return Path('figshare_30860120')/entries[i]['local_path']
fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained')
rows=[]
for ax,item in zip(axs[0],c['raw_export_checks']):
 raw=np.loadtxt(path(item['raw_id'])); out=np.loadtxt(path(item['export_id']),delimiter=',')
 t=raw[:,0]*1e9; normalized=raw[:,1]/np.max(raw[:,1]); mapped=out[:,0]+item['offset_ns']
 ax.plot(t,normalized,lw=1,label='Raw / own positive maximum')
 ax.plot(mapped,out[:,1],lw=.7,ls='--',label='Export + recorded numerical offset')
 ax.set(xlabel='Raw acquisition coordinate (ns); physical emission zero unknown',ylabel='Normalized channel amplitude (dimensionless)',title=f"Filename shot {item['shot_by_filename']}: IDs {item['raw_id']} / {item['export_id']}")
 ax.grid(alpha=.25);ax.legend(fontsize=7)
 rows.append({'shot_by_filename':item['shot_by_filename'],'raw_id':item['raw_id'],'export_id':item['export_id'],'numerical_time_offset_ns':item['offset_ns'],'normalization_residual':float(np.max(abs(normalized-out[:,1]))),'time_mapping_residual_ns':float(np.max(abs(t-mapped)))})
ax=axs[1,0]
x=np.arange(len(f['checks'])); vals=[r['xml_cache_ns'] for r in f['checks']]
ax.bar(x,vals,color=['#3479a4','#69a095'])
ax.scatter(x,[r['independent_sum_ns'] for r in f['checks']],marker='x',c='black',s=60,label='Independent F:H sum')
ax.set(xticks=x,xticklabels=['3362!I12','3362!I16'],ylabel='Stored worksheet delay (ns)',title='ID 60402971: expanded shared formulas agree')
ax.legend(fontsize=8);ax.grid(axis='y',alpha=.25)
for i,v in enumerate(vals):ax.text(i,v+1,f'{v:.8g} ns',ha='center')
ax.text(.02,.07,'Cache agreement is not timing uncertainty.\nSheet 3362 is not reassigned to shots 3366 / 3369.',transform=ax.transAxes,fontsize=8)
ax=axs[1,1];ax.axis('off')
ax.text(0,1,'Two downstream routes: BLOCKED',va='top',fontsize=12,weight='bold')
text=('Same-shot necessary timing condition\nAvailable: waveform correspondence; cable / PMT entries.\nMissing: common physical zero, impulse response and uncertainty;\nmeasurement-to-local-Ez polarity / path-work / duration mapping.\n\nDetector acceptance\nAvailable: shot 3366 nominal 95 mm film geometry, filters / grid.\nMissing: pose + image registration, exterior field transport,\ncalibrated energy response; weights needed for yield.\n\nNo acceptance fraction, yield or mechanism exclusion computed.\nSource identity: 3069 literal retained; 3362 / 3526 not reassigned.')
ax.text(0,.88,text,va='top',fontsize=9,linespacing=1.35)
fig.suptitle('Recovered-source audit — EXPLORATION / diagnostic only\nFigshare 30860120 v1; 211 files verified, selected content interpreted; no field or orbit rerun',fontsize=12)
fig.savefig('constraint_audit_closeout.png',dpi=150)
plt.close(fig)
sources=[]
for p in ['data_audit.json','constraint_control.json','shared_formula_control.json','figshare_30860120/DOWNLOAD_MANIFEST_FULL.json']:
 sources.append({'path':p,'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()})
r={'advice_ref':'b00c59217270491d8053e23876aa9967','advice_decision':'revise','parent_experiment':'exp_990cdf121174b3599543b59e','plan':'note_7d3c4c12fbc7254dd2cacced','direction':'recovered_data_audit','stage':'exploration','source_experiments':['exp_14db772b885bb52da18d2316','exp_d7c71b5f41d373c7d6c308eb','exp_990cdf121174b3599543b59e'],'inventory_count':a['inventory_count'],'verified_bytes':a['verified_bytes'],'hash_failures':a['hash_failures'],'formula_mismatches':f['expanded_formula_mismatches'],'max_cache_difference_ns':f['max_cache_difference_ns'],'raw_export_rechecks':rows,'routes':f['routes'],'discriminating_constraint':False,'planning_exit':'blocked','downstream_physical_comparison_launched':False,'source_files':sources,'limitations':['完整性校验覆盖211文件；物理内容仅选择性解释，不能称所有内容都已解析。','波形数值坐标变换不是发射时间零点或局域Ez标定。','共享公式展开一致不提供延迟测量误差。','缺测不构成任何竞争机制的物理证伪。'],'next_control_if_reopened':'相同有限几何下零轴向电压配对；需与自生成场、外供能/回流及探测质子独立分量功诊断一起验证，不能据静态无电场控制决定实验机制。'}
Path('constraint_audit_closeout.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
