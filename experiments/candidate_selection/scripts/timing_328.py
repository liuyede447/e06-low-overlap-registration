"""Time of the frozen method with 72 and with 328 dense candidates against TurboReg on 240 development pairs. Usage (WSL): python scripts/timing_328.py"""
import sys,time; sys.dont_write_bytecode=True; sys.path.insert(0, sys.path[0])
from collect import *
w={"lbij":3.16,"lov10":1.19,"free":-78.9}; C=Controls(); M={"turbo":None,"72":Config(weights=w),"328":Config(weights=w,n_distinct=768,n_dense=328)}; t={k:[] for k in M}
for i,q in enumerate(iter_dev_fpfh("all",5000,260)):
    with np.load(DATA/f"processed/dev_fpfh/{q['pair_id'].split('/')[1]}.npz") as z: X,Y=(torch.tensor(load_pth(DATA/"external/predator/data/indoor"/str(z[n])),device=DEV) for n in("src","tgt"))
    s,d=(torch.tensor(q[k],device=DEV) for k in("kpts_src","kpts_dst")); ks=list(M)
    for k in ks[i%3:]+ks[:i%3]:
        torch.cuda.synchronize(); b=time.perf_counter(); C.turbo(s,d) if k=="turbo" else register(s,d,X,Y,M[k],seed=i).cpu(); torch.cuda.synchronize()
        if i>=20: t[k].append(1e3*(time.perf_counter()-b))
m={k:np.mean(v) for k,v in t.items()}; print({k:round(v,1) for k,v in m.items()},"72/turbo %.3f 328/turbo %.3f"%(m["72"]/m["turbo"],m["328"]/m["turbo"]))
import json
from pathlib import Path
(Path(__file__).resolve().parents[1] / "results/timing_328/result.json").write_text(json.dumps({"pairs": len(t["72"]), "mean_ms": {k: round(float(v), 2) for k, v in m.items()}, "ratio_72": round(float(m["72"] / m["turbo"]), 3), "ratio_328": round(float(m["328"] / m["turbo"]), 3)}, indent=1))
