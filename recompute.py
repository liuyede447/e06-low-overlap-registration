"""CPU-only check of selected manuscript tables. Read-only, no datasets required."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
E=Path(__file__).resolve().parent/'06_experiments'
F=E/'2026-12-10_candidate-funnel/results'
A=E/'2026-12-11_registration-accept/results'
V=E/'2026-12-12_scenefun3d-validation/results'
w=json.loads((F/'freeze.json').read_bytes())['config']['weights']
def correct(t,g):
    t,g=t.astype(float),g.astype(float)
    return bool(np.trace(t[:3,:3].T@g[:3,:3])>=1+2*np.cos(np.pi/12) and np.linalg.norm(t[:3,3]-g[:3,3])<=.30)
def check(name,folder):
    n=Counter()
    for path in sorted(folder.glob('*.npz')):
        with np.load(path,allow_pickle=False) as z:
            if name=='KITTI':
                band=str(z['sub'])
                if band=='lc0':continue
                ang,dist=z['err1'][int(z['best'])]
                hit=ang<=5 and 6*dist<={'lc1':1.2,'lc2':1.8}[band]
            else:
                if str(z['dataset']) not in ('lo','dev_lo'):continue
                if name in ('development','V1'):
                    b,e=z['main_bij'],z['main_e']
                    score=w['lbij']*np.log(b.clip(.3))+w['lov10']*np.log(e[:,[1,6]]+.02).sum(1)+w['free']*e[:,[2,7]].sum(1)
                    hit=z['main_ok1'][score.argmax()]
                else:
                    hit=correct(z['pose'],z['truth'])
                    assert hit==bool(z['ok']),path.name
            n['total']+=1
            n['success']+=int(hit)
    if not n['total']:raise RuntimeError(f"Missing results for {name}")
    print(f"{name:20s} {n['success']:5d} / {n['total']:5d}   {100*n['success']/n['total']:.2f}%")
if __name__=='__main__':
    for tag,p in [('development',F/'round2b/pairs'),('V1',F/'v1/pairs'),('V2',A/'v2/pairs'),('V4',V/'pairs'),('KITTI',A/'kitti/check')]:
        check(tag,p)
    for features in ('fpfh','fcgf','predator'):
        check('held-out '+features,A/('final/locked_'+features))
