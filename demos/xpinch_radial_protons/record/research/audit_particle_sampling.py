"""Audit stored population and work samples without advancing PIC.
Provenance: revised advice 39f6d0f877464fa89615ccac36d28c09;
next-test note_466bc66551087e44cc7ca388. All energies use openPMD SI.
"""
import json,sys,io,tarfile
from pathlib import Path
import numpy as np
import h5py
C=299792458.; QE=1.602176634e-19

def stats(x,w):
    i=np.argsort(x);xx=x[i];ww=w[i]
    return {'mean':float(np.dot(x,w)/w.sum()),'quantiles_10_50_90_99':np.interp([.1,.5,.9,.99],(np.cumsum(ww)-.5*ww)/ww.sum(),xx).tolist()}
def load(p):
    records=json.loads((p/'particle_work.json').read_text())
    ids=np.array([r['idcpu'] for r in records],dtype=np.uint64)
    out={'tracked_count':len(records),'checkpoints':{}}
    with tarfile.open(p/'pilot_raw.tar.gz') as t:
        for step in [0,2000]:
            name=next(n for n in t.getnames() if n.endswith('particles/openpmd_%06d.h5'%step))
            with h5py.File(io.BytesIO(t.extractfile(name).read()),'r') as f:
                g=next(iter(f['data'].values()))['particles/hydrogen']
                def data(n):
                    a=g[n]; return a[:]*a.attrs.get('unitSI',1.)
                ident=g['id'][:]; w=data('weighting'); m=float(g['mass'].attrs['value'])*float(g['mass'].attrs.get('unitSI',1.))
                mom=np.array([data('momentum/'+a) for a in 'xyz']);q=np.sum(mom*mom,axis=0)/(m*C)**2
                k=m*C*C*q/(np.sqrt(1+q)+1);rad=np.hypot(data('position/x'),data('position/y'))
                mask=np.isin(ident,ids); assert mask.sum()==len(ids), 'All tracked H must be present in these runs'
                d={'population_count':len(w),'population_weight':float(w.sum()),'tracked_weight':float(w[mask].sum()),'tracked_weight_fraction':float(w[mask].sum()/w.sum()),'population_energy_j':float(np.dot(k,w)), 'population_energy_mev':stats(k/(QE*1e6),w),'tracked_energy_mev':stats(k[mask]/(QE*1e6),w[mask]), 'population_radius_um':stats(rad*1e6,w),'tracked_radius_um':stats(rad[mask]*1e6,w[mask]),'tracked_weight_effective_count':float(w[mask].sum()**2/np.dot(w[mask],w[mask]))}
                # Test a prospective replacement sampler offline, no work reconstruction.
                rng=np.random.default_rng(20261205)
                # Equal-weight PPS draws estimate population expectations by an unweighted mean.
                estimates=[];radii=[]
                for j in range(128):
                    ix=rng.choice(len(w),size=256,replace=True,p=w/w.sum())
                    estimates.append(float(k[ix].mean()/(QE*1e6)));radii.append(float(rad[ix].mean()*1e6))
                d['pps_256_energy_mean_interval_mev']=np.quantile(estimates,[.025,.5,.975]).tolist()
                d['pps_256_radius_mean_interval_um']=np.quantile(radii,[.025,.5,.975]).tolist()
                d['tracked_mean_energy_over_population']=d['tracked_energy_mev']['mean']/d['population_energy_mev']['mean']
                out['checkpoints'][str(step)]=d
    return out
out={'advice_ref':'39f6d0f877464fa89615ccac36d28c09','plan_ref':'note_466bc66551087e44cc7ca388','coarse':load(Path(sys.argv[1])),'fine':load(Path(sys.argv[2])), 'limitations':['全粒子终态能谱不恢复沿程电功；PPS为离线采样敏感性，不是新的物理实现。','保存检查点只覆盖4ps；不能以此排除更长时间的MeV发射。','空间/采样联合细化和未解析电子尺度的限制保留。']}
out['sample_radius_shift_um']=out['fine']['checkpoints']['0']['tracked_radius_um']['mean']-out['coarse']['checkpoints']['0']['tracked_radius_um']['mean']
out['population_final_mean_energy_relative_difference']=abs(out['fine']['checkpoints']['2000']['population_energy_mev']['mean']/out['coarse']['checkpoints']['2000']['population_energy_mev']['mean']-1)
Path('sampling_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
