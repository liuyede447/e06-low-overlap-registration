"""Read-only access to every stored pool with evidence. load(name) -> list of dicts: id, scene, group, b, o (n,2), f (n,2), ok (n,), best, k (or -1), ov, extra."""
import json,re
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[2]   # experiments/
F,RA,V4,GT=E/'candidate_selection/results',E/'registration_evaluation/results',E/'scenefun3d/results',E/'geotransformer/results'
W=json.loads((F/'freeze.json').read_text(encoding='utf-8'))['config']['weights']
w=np.array([W['lbij'],W['lov10'],-W['free']])          # weights of z3=(log max(b,.3), log(o1+.02)+log(o2+.02), -(f1+f2))
LIM={'lc1':1.2,'lc2':1.8}
def z3(b,o,f):return np.stack([np.log(np.maximum(b,.3)),np.log(o+.02).sum(1),-f.sum(1)],1)
def z5(b,o,f):return np.concatenate([b[:,None],o,-f],1)
def rd(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
SETS={}
def add(n,root,pre='',low=True,ds=None,**k):SETS[n]=dict(root=root,pre=pre,low=low,ds=ds,**k)
for n,r,d in (('dev',F/'development/pairs','dev_lo'),('v1',F/'v1/pairs','dev_lo')):
    add(n,r,'main_',ds=d)
add('v2',RA/'v2/pairs',ds='lo');add('v4',V4/'pairs',ds='lo')
for k in ('fpfh','fcgf','predator'):add('lock_'+k,RA/f'final/locked_{k}',ds='3DLoMatch')
add('lock_geotr',GT/'locked_geotr',ds='3DLoMatch')
for k in ('fpfh','fcgf','predator'):add('used_'+k,RA/f'final/used_{k}',ds='3DLoMatch')
add('used_geotr',GT/'used_geotr',ds='3DLoMatch')
add('kitti',RA/'kitti/check')
for s in ('dev','v1'):
    for g in ('sc2','ransac'):add(f'{s}_{g}',F/f'transfer/{s}',g+'_',ds='dev_lo')
    add(f'{s}_reseed',RA/f'reseed/{s}',ds='dev_lo',reseed=True)
EXPECT=dict(dev=653,v1=653,v2=640,v4=721,kitti=1968,dev_sc2=653,dev_ransac=653,v1_sc2=653,v1_ransac=653,dev_reseed=653,v1_reseed=653,**{f'lock_{k}':905 for k in('fpfh','fcgf','predator','geotr')},**{f'used_{k}':876 for k in('fpfh','fcgf','predator','geotr')})
def good(T,G):
    T=T.astype(float);G=G.astype(float);c=((T[:,:3,:3]*G[:3,:3]).sum((1,2))-1)/2
    return (c>=np.cos(np.pi/12))&(np.linalg.norm(T[:,:3,3]-G[:3,3],axis=1)<=.3)
def load(name,raw=False):
    q=SETS[name];p=q['pre'];out=[]
    for f in sorted(q['root'].glob('*.npz')):
        z=rd(f)
        if name=='kitti':
            s=str(z['sub'])
            if s not in LIM:continue
            ok=(z['err1'][:,0]<=5)&(6*z['err1'][:,1]<=LIM[s]);scene,group=s,str(z['group'])
        else:
            d=str(z['dataset'])
            if not (d==q['ds'] or (d in('lo','dev_lo','3DLoMatch'))):continue
            scene=str(z['scene']);group=scene+(f"/{int(z['pair'][0])}" if 'pair' in z else '')
            ok=good(z['T1'],z['truth']) if q.get('reseed') else z[p+'ok1'].astype(bool)
        e=z[p+'e'].astype(float);b=z[p+'bij'].astype(float)
        out.append(dict(id=f.stem,scene=scene,group=group,b=b,o=e[:,[1,6]],f=e[:,[2,7]],e=e,ok=ok,best=int(z[p+'best']) if p+'best' in z else -1,sok=bool(z['ok']) if 'ok' in z else None,**({'z':z} if raw else {})))
    if name=='dev':   # main_best was stored before the weights were frozen (support only); use the frozen score
        for r in out:r['best']=int((z3(r['b'],r['o'],r['f'])@w).argmax())
        assert sum(r['ok'][r['best']] for r in out)==508
    return out

# The 200 SC2-PCR hypotheses of the SVC pipeline. No step of E06's candidate pipeline touched them: support at the raw pose, evidence and label after the same five-step refinement.
X=Path(__file__).resolve().parents[1]/'results/sc2_pool'
SVC=dict(svc_v4=('v4','v4'),svc_lock_fpfh=('lo_fpfh','lock_fpfh'),svc_lock_fcgf=('lo_fcgf','lock_fcgf'),svc_lock_predator=('lo_predator','lock_predator'),svc_lock_geotr=('lo_geotr','lock_geotr'),svc_kitti=('kitti','kitti'))
_load=load
def load(name,raw=False):
    if name not in SVC:return _load(name,raw)
    g,m=SVC[name];M=_load(m);out=[]
    for r in M:
        z=rd(X/g/f"{r['id']}.npz")
        if 's_b0' not in z:z|=dict(s_b0=np.full(1,.0),s_e1=np.zeros((1,10)),s_ok1=np.zeros(1,bool),s_ok0=np.zeros(1,bool),s_b1=np.zeros(1),s_e0=np.zeros((1,10)))
        e,b,ok=z['s_e1'].astype(float),z['s_b0'].astype(float),z['s_ok1'].astype(bool);o,f=e[:,[1,6]],e[:,[2,7]]
        out.append(dict(id=r['id'],scene=r['scene'],group=r['group'],b=b,o=o,f=f,e=e,ok=ok,best=int((z3(b,o,f)@w).argmax()),sok=None,ok0=z['s_ok0'].astype(bool),e06=bool(r['ok'][r['best']]),e06_pool=bool(r['ok'].any()),**({'z':z} if raw else {})))
    return out
EXPECT|={k:EXPECT[v[1]] for k,v in SVC.items()}
