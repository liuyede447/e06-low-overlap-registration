"""Strict independent rotation check, limited to the held-out 3DLoMatch subset."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parent/'06_experiments/2026-12-11_registration-accept/results/final'
def label(P,G):
    P=np.asarray(P,float).reshape(-1,4,4)
    a=np.degrees((Rotation.from_matrix(P[:,:3,:3]).inv()*Rotation.from_matrix(G[:3,:3].astype(float))).magnitude())
    return (a<=15)&(np.linalg.norm(P[:,:3,3]-G[:3,3],axis=1)<=.30)
for method in ('fpfh','fcgf','predator'):
    n=ok=0
    for p in sorted((root/('locked_'+method)).glob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            if str(z['dataset'])!='lo':continue
            g=z['truth'];n+=1
            success=bool(label(z['pose'],g)[0])
            assert success==bool(z['ok']),p.name
            ok+=success
            for key,flag in [('native_pose','native_raw'),('native_refined_pose','native_refined')]:
                assert np.array_equal(label(z[key],g)&z['native_found'],z[flag]),(p.name,flag)
    assert n==905
    print(method,ok,n,'all low-overlap baseline labels agree')
