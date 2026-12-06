import json, tarfile, io
import numpy as np
from pathlib import Path
ids=['exp_f402cacde1e9e0b97439e4c2','exp_3dbd0cf66e1151152a43014c']
rows=[]
for ident in ids:
 p=Path('boundary_inputs')/ident
 r=json.loads((p/'diagnostic_result.json').read_text());w=json.loads((p/'particle_work.json').read_text())
 with tarfile.open(p/'pilot_raw.tar.gz') as tf:
  pf=np.loadtxt(io.BytesIO(tf.extractfile('raw/reduced/poynting.txt').read()))
  pe=np.loadtxt(io.BytesIO(tf.extractfile('raw/reduced/particle_energy.txt').read()))
  nn=np.loadtxt(io.BytesIO(tf.extractfile('raw/reduced/number.txt').read()))
 rows.append((r,{v['idcpu']:v for v in w},pf,pe,nn))
a,b=rows;common=sorted(set(a[1])&set(b[1]));out={'source_experiments':ids,'common_ids':len(common),'cases':{},'work_comparison':{}}
for ident,(r,w,pf,pe,nn) in zip(ids,rows):
 out['cases'][ident]={'initial_total_j':r['initial_total_j'],'actual_end_ns':r['actual_end_ns'],'final_total_j':r['final_total_j'],'absorbed_energy_j':r['absorbed_energy_j'],'poynting_out_j':r['poynting_out_j'],'energy_residual_j':r['energy_closure_error_j'],'energy_relative_residual':r['energy_relative_residual'],'work_relative_l1_error':r['work_relative_l1_error'],'poynting_by_face_j':pf[-1,8:14].tolist(),'final_species_kinetic_j':pe[-1,3:6].tolist(),'initial_reduced_species_number':nn[0,7:10].tolist(),'final_species_number':nn[-1,7:10].tolist(),'absorbed_by_species_face_j':r['absorbed_by_species_face_j'],'tracked_abs_work_j':{k:sum(abs(w[i][k])*w[i]['weight'] for i in common) for k in ['wr_j','wphi_j','wz_j']}}
for k in ['wr_j','wphi_j','wz_j','final_k_j']:
 den=sum(abs(a[1][i][k])*a[1][i]['weight'] for i in common);num=sum(abs(a[1][i][k]-b[1][i][k])*a[1][i]['weight'] for i in common)
 out['work_comparison'][k]={'weighted_l1_difference_j':num,'relative_l1_difference':num/den if den else None}
keys=['wr_j','wphi_j','wz_j'];dom=[max(keys,key=lambda k:out['cases'][ident]['tracked_abs_work_j'][k]) for ident in ids]
out['dominant_abs_work_components']=dom
out['boundary_sensitive']=any(out['work_comparison'][k]['relative_l1_difference']>0.1 for k in keys) or dom[0]!=dom[1]
out['axial_periodic_net_poynting_j']=float(b[2][-1,10]+b[2][-1,13])
out['initial_total_relative_difference']=abs(a[0]['initial_total_j']-b[0]['initial_total_j'])/a[0]['initial_total_j']
out['limitations']=['周期回路是端面耗尽敏感性代理，不是实验电极或有补充的实验电路。','同身份跟踪样本并非完整逃逸谱；绝对电功L1主分量不代表净因果供能。','电子空间尺度欠解析；能量账本误差和初始化映射均未解决。']
Path('boundary_comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps({'boundary_sensitive':out['boundary_sensitive'],'work_comparison':out['work_comparison'],'dominant':dom}))
