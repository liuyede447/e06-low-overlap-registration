import sys,time,numpy as np,torch
sys.dont_write_bytecode=True; E="./research/06_experiments/"; N=E+"2026-12-10_fofs-reg-fast"; sys.path[:0]=[N,N+"/scripts",E+"2026-12-10_candidate-funnel/src"]
from compare_svc import inverse,iter_dev_fpfh
from compare_svc_cloud import DATA,load_pth,svc_pass
from svc_fast import View,both_ways
import importlib.util
sp=importlib.util.spec_from_file_location("funnel",E+"2026-12-10_candidate-funnel/scripts/funnel.py"); fu=importlib.util.module_from_spec(sp); sp.loader.exec_module(fu)
tot=diff=0; t0=t1=0; npass=0
for k,q in enumerate(iter_dev_fpfh("lo",5000)):
    if k%13: continue
    with np.load(DATA/f"processed/dev_fpfh/{q['pair_id'].split('/')[1]}.npz") as z: X,Y=(torch.tensor(load_pth(DATA/"external/predator/data/indoor"/str(z[n])),device="cuda") for n in("src","tgt"))
    g=torch.tensor(q["trans_gt"],dtype=torch.float32,device="cuda"); T=[g]
    for s in range(12):  # small to large perturbations of the truth
        w=torch.randn(3,dtype=torch.float64); R=fu.axis_angle(w[None],torch.tensor([.01*2**(s*.6)],dtype=torch.float64))[0].float().cuda(); M=g.clone(); M[:3,:3]=R@g[:3,:3]; M[:3,3]=g[:3,3]+torch.randn(3,device="cuda")*.02*1.5**(s*.7); T.append(M)
    T+=list(fu.decoys(q["trans_gt"],X,Y,k).float()[::4])
    torch.cuda.synchronize(); a=time.perf_counter(); VX,VY=View(X),View(Y)
    f=both_ways(X,Y,VX,VY,torch.stack(T)).tolist(); b=time.perf_counter()
    o=[svc_pass(X,Y,t) and svc_pass(Y,X,inverse(t)) for t in T]; c=time.perf_counter()
    t0+=b-a; t1+=c-b; tot+=len(T); diff+=sum(x!=y for x,y in zip(f,o)); npass+=sum(o)
print("双向判断数",tot,"通过",npass,"不一致",diff,"每次 新 %.2f ms 旧 %.2f ms"%(1e3*t0/tot,1e3*t1/tot),"点数",len(X),len(Y))
