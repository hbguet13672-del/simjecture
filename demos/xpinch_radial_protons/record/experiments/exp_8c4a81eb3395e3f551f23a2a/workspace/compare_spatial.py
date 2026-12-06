"""Postprocess frozen coarse/fine runs; no cross-grid particle-ID pairing.
Decision provenance: revised advice 39f6d0f877464fa89615ccac36d28c09.
Usage: compare_spatial.py COARSE_DIR FINE_DIR
"""
import sys,json,tarfile,io
from pathlib import Path
import numpy as np

ADVICE='39f6d0f877464fa89615ccac36d28c09'
def quantiles(x,w):
    i=np.argsort(x); x=x[i]; w=w[i]
    return np.interp([.1,.5,.9,.99],(np.cumsum(w)-.5*w)/w.sum(),x).tolist()
def load(folder):
    p=Path(folder)
    r=json.loads((p/'diagnostic_result.json').read_text())
    assert r['checks']['completed'], 'Only complete runs may be compared'
    records=json.loads((p/'particle_work.json').read_text())
    with tarfile.open(p/'pilot_raw.tar.gz') as t:
        def table(n):return np.atleast_2d(np.loadtxt(io.BytesIO(t.extractfile('raw/reduced/'+n+'.txt').read())))
        pe=table('particle_energy');pf=table('poynting')
    weight=np.array([v['weight'] for v in records]);total=weight.sum()
    stats={}
    for key in ['wr_j','wphi_j','wz_j','final_k_j']:
        x=np.array([v[key] for v in records])
        stats[key]={'weighted_mean_j':float(np.dot(x,weight)/total),'weighted_mean_absolute_j':float(np.dot(abs(x),weight)/total),'weighted_quantiles_j':quantiles(x,weight)}
    # Initial species energy is measured in the INITIAL particle checkpoint, not
    # the first reduced row (which is after step one). Keep that distinction.
    initial_h=None
    with tarfile.open(p/'pilot_raw.tar.gz') as t:
        import h5py
        names=[n for n in t.getnames() if n.endswith('openpmd_000000.h5') and '/particles/' in n]
        if len(names)==1:
            with h5py.File(io.BytesIO(t.extractfile(names[0]).read()),'r') as f:
                iteration=next(iter(f['data'].values()))
                h=iteration['particles/hydrogen'];u=[]
                for axis in ['x','y','z']:
                    a=h['momentum/'+axis];u.append(np.array(a)*a.attrs.get('unitSI',1.))
                a=h['weighting'];w=np.array(a)*a.attrs.get('unitSI',1.)
                m=1.67262192595e-27;c=299792458.
                p2=np.sum(np.array(u)**2,axis=0);q=p2/(m*m*c*c)
                initial_h=float(np.sum(w*m*c*c*q/(np.sqrt(1+q)+1.)))
    final_h=float(pe[-1,4]);lost_h=float(np.sum(r['absorbed_by_species_face_j'][1]))
    gain=None if initial_h is None else final_h+lost_h-initial_h
    residual=r['energy_closure_error_j']
    return {'actual_end_ns':r['actual_end_ns'],'wall_seconds':r['wall_seconds'],'initial_total_j':r['initial_total_j'],'energy_closure_error_j':residual,'energy_relative_residual':r['energy_relative_residual'],'poynting_by_face_j':pf[-1,8:14].tolist(),'axial_net_poynting_j':float(pf[-1,10]+pf[-1,13]),'absorbed_by_species_face_j':r['absorbed_by_species_face_j'],'initial_hydrogen_kinetic_j':initial_h,'final_hydrogen_kinetic_j':final_h,'hydrogen_gain_including_absorbed_j':gain,'residual_over_final_hydrogen_energy':abs(residual)/final_h if final_h>0 else None,'residual_over_hydrogen_gain':abs(residual)/abs(gain) if gain else None,'work_integration_relative_l1_error':r['work_relative_l1_error'],'work_sample_count':len(records),'work_sample_weight':float(total),'work_sample_statistics':stats,'spatial_scales':r['scales']}
a,b=map(load,sys.argv[1:3]);assert abs(a['actual_end_ns']-b['actual_end_ns'])<1e-9
out={'review_ref':ADVICE,'coarse':a,'fine':b,'comparison':{},'limitations':['空间与采样同时细化，不能独立归因空间误差。','不同网格不按粒子身份配对；跟踪样本加权统计不等于全粒子或完整逃逸分布。','周期面净零不证明实验边界成立；大残差阻断供能机制归因。','初态密度、电子尺度与真实电极映射限制保持。']}
for key in ['wr_j','wphi_j','wz_j','final_k_j']:
    u=a['work_sample_statistics'][key];v=b['work_sample_statistics'][key]
    den=max(u['weighted_mean_absolute_j'],v['weighted_mean_absolute_j'])
    out['comparison'][key]={'mean_difference_j':v['weighted_mean_j']-u['weighted_mean_j'],'mean_difference_over_abs_scale':abs(v['weighted_mean_j']-u['weighted_mean_j'])/den if den else None}
out['energy_residual_difference_j']=b['energy_closure_error_j']-a['energy_closure_error_j']
Path('spatial_comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
print(json.dumps({'review_ref':ADVICE,'energy_residual_difference_j':out['energy_residual_difference_j']}))
