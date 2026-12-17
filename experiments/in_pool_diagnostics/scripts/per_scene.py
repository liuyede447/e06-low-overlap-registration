"""Per-scene recall of E06 and support-only selection on the locked 3DLoMatch pairs, counted pair by pair from the stored pools. Writes per_scene.csv."""
import csv,json,sys,re
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[2];H=E/'in_pool_diagnostics/results';sys.stdout.reconfigure(encoding='utf-8')
FIN=E/'registration_evaluation/results/final';M=[('FPFH',FIN/'locked_fpfh'),('FCGF',FIN/'locked_fcgf'),('Predator',FIN/'locked_predator'),('GeoTransformer',E/'geotransformer/results/locked_geotr')]
PAPER={'FPFH':(58.34,18.23),'FCGF':(74.48,13.59),'Predator':(79.34,7.18),'GeoTransformer':(80.88,5.97)}
def good(T,G):
    T=T.astype(float);G=G.astype(float);c=((T[:,:3,:3]*G[:3,:3]).sum((1,2))-1)/2
    return (c>=np.cos(np.pi/12))&(np.linalg.norm(T[:,:3,3]-G[:3,3],axis=1)<=.3)
rows=[];pairs=[]
for m,d in M:
    S={}
    for p in sorted(d.glob('*.npz')):
        with np.load(p) as z:
            if str(z['dataset']) not in ('3DLoMatch','lo'):continue
            ok=good(z['T1'],z['truth']);b=z['bij'];j=int(z['best'])
            if 'ok1' in z.files:assert (ok==z['ok1'].astype(bool)).all(),p
            assert 'ok' not in z.files or bool(z['ok'])==ok[j],p
            s=int(b.argmax());u=bool(ok[s]);tied=(b==b.max()).sum()
            assert tied==1 or len(set(ok[b==b.max()]))==1,('support tie changes the label',p)
            S.setdefault(str(z['scene']),[]).append((bool(ok[j]),u));pairs.append(dict(matcher=m,id=p.stem,scene=str(z['scene']),e06=int(ok[j]),support=int(u)))
    A=[]
    for s in sorted(S):
        x=np.array(S[s]);A.append(x);n=len(x);e,u=x.sum(0);won=int((x[:,0]&~x[:,1]).sum());lost=int((~x[:,0]&x[:,1]).sum());assert e-u==won-lost
        rows.append(dict(matcher=m,scene=s,pairs=n,e06_correct=int(e),support_correct=int(u),e06=f'{100*e/n:.2f}',support=f'{100*u/n:.2f}',diff=f'{100*(e-u)/n:.2f}',won=won,lost=lost));print(rows[-1])
    x=np.concatenate(A);n=len(x);e,u=x.sum(0);r=(round(100*e/n,2),round(100*(e-u)/n,2));print(m,'pooled',n,e,u,r,'won:lost',int((x[:,0]&~x[:,1]).sum()),int((~x[:,0]&x[:,1]).sum()));assert n==905 and r==PAPER[m],(r,PAPER[m])
for f,R in(('per_scene.csv',rows),('per_scene_pairs.csv',pairs)):
    with open(H/f,'w',newline='',encoding='utf-8') as h:c=csv.DictWriter(h,R[0]);c.writeheader();c.writerows(R)
