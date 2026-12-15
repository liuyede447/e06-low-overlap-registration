"""CPU-only. Refit the V4 acceptance rules from archived signals and compare with the frozen V4 parameters. Writes nothing."""
from pathlib import Path
import json,sys
import numpy as np
sys.dont_write_bytecode=True
E=Path(__file__).resolve().parent/'06_experiments'
sys.path.insert(0,str(E/'2026-12-11_sun3d-new/scripts'))
from v3 import rules
from trust_model import used_pairs
D=used_pairs()
print(len(D['ok']),'calibration pairs from',len(np.unique(D['space'])),'spaces')
new=rules()
old=json.loads((E/'2026-12-12_scenefun3d-validation/results/freeze.json').read_bytes())['rules']
def leaves(a,b,at=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),at
        return [g for k in a for g in leaves(a[k],b[k],at+'/'+k)]
    if isinstance(a,list):
        assert len(a)==len(b),at
        return [g for i,(x,y) in enumerate(zip(a,b)) for g in leaves(x,y,f'{at}/{i}')]
    if isinstance(a,str):
        assert a==b,at
        return []
    return [(0. if a==b else abs(a-b)/max(1.,abs(b)),at)]
gap=max(leaves({k:new[k] for k in old},old))
print('rules compared:',', '.join(old),'| largest relative difference %.2g'%gap[0])
assert gap[0]<1e-6,gap
