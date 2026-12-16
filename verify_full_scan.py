"""CPU-only. Recompute the 16 SVC and SCVC comparisons from archived poses and compare them with the reported ones. Writes nothing.
Indoor labels come from the stored poses and reference poses. KITTI reference poses are not archived, so KITTI uses the stored pass flags."""
from pathlib import Path
import json
import numpy as np
E=Path(__file__).resolve().parent/'experiments'
X=E/'full_scan_baselines/results'
L=E/'registration_evaluation/results/final'
STORE={'v4':E/'scenefun3d/results/pairs','lo_geotr':E/'geotransformer/results/locked_geotr',**{f'lo_{k}':L/f'locked_{k}' for k in ('fpfh','fcgf','predator')}}
first,raw=(json.loads((X/f).read_text(encoding='utf-8')) for f in ('result.json','result_raw.json'))
REPORT={'A':raw['main']['A'],'B':raw['main']['B'],'C':first['main']['C']}
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def correct(T,G):
    T=np.asarray(T,float).reshape(-1,4,4);G=np.asarray(G,float)
    c=((T[:,:3,:3]*G[:3,:3]).sum((1,2))-1)/2
    return np.isfinite(T).all((1,2))&(c>=np.cos(np.pi/12))&(np.linalg.norm(T[:,:3,3]-G[:3,3],axis=1)<=.30)
def rows(name):
    """Per pair: E06, A, (B raw, B refined), (C raw, C refined) as successes."""
    for p in sorted((X/'svc'/name).glob('*.npz')):
        s,f,c=load(p),load(X/'refined'/name/p.name),X/'scvc'/name/p.name
        c=load(c) if c.exists() else None
        if name=='kitti':
            r,q=load(X/'svc_raw/kitti'/p.name),load(X/'svc_raw/refined'/p.name)
            yield r['e06'],r['a_ok'],(r['b_ok'],q['b_ok']),(c['ok'][0],f['s_ok'][0])
            continue
        z=load(STORE[name]/p.name);G=z['truth'];ok=lambda T:bool(correct(T,G)[0])
        yield ok(z['pose']),ok(z['T1'][int(s['a_win'])]),(ok(s['b_pose']),ok(f['b_pose'])),(ok(c['pose'][0]),ok(f['s_pose'][0])) if c else None
if __name__=='__main__':
    bad=0
    for name in ('v4','lo_fpfh','lo_fcgf','lo_predator','lo_geotr','kitti'):
        R=list(rows(name));e=np.array([r[0] for r in R],float)
        for q,i in (('A',1),('B',2),('C',3)):
            if name not in REPORT[q]:continue
            V=np.array([r[i] for r in R],float).reshape(len(R),-1);v=V[:,V.mean(0).argmax()]
            want=REPORT[q][name];d=100*(e-v)
            same=len(R)==want['n'] and abs(d.mean()-want['delta'])<.0051 and (d>0).sum()==want['rescued'] and (d<0).sum()==want['lost']
            bad+=not same
            print(f"{q} {name:12s} n={len(R):4d}  E06 {100*e.mean():5.2f}  other {100*v.mean():5.2f}  difference {d.mean():+6.2f}  {'agrees' if same else 'DIFFERS'}")
    assert not bad,f'{bad} comparisons differ'
    print('all 16 comparisons agree')
