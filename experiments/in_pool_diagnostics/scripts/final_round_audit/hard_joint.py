import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Both rules tuned after the fact on the same set: hard limit and support/overlap ratio against soft weights of the grid. Then both tuned on the other scenes (leave one scene out). Exploratory."""
import sys,csv;sys.stdout.reconfigure(encoding='utf-8')
from multiprocessing import Pool
from pools import *
O=Path(__file__).resolve().parents[1]
LIM_=np.array([.002,.005,.0075,.01,.0125,.015,.0175,.02,.025,.03,.035,.04,.05,.06,.07,.08,.1,.12,.16,.2,.3,9.]);A=np.r_[0,np.round(10**np.linspace(-2,2,81),4),np.inf]   # overlap weight relative to the frozen one
V=np.stack([np.where(np.isinf(A),0,1),np.where(np.isinf(A),1,A)],1)
rng=np.random.default_rng(20261216)
def ci(d,c):
    u,i=np.unique(c,return_inverse=True);a=np.bincount(i,d);m=np.bincount(i);j=rng.integers(0,len(u),(10000,len(u)));return [round(float(x),2) for x in np.percentile(a[j].sum(1)/m[j].sum(1)*100,[2.5,97.5])]
def one(r):
    Z=z3(r['b'],r['o'],r['f'])[:,:2]*w[:2]@V.T;f=r['f'].sum(1);ok=r['ok'];out=np.zeros((len(LIM_),len(V)),bool)
    for a,t in enumerate(LIM_):
        m=f<=t;m=m if m.any() else np.ones(len(f),bool)
        g=ok&m;h=~ok&m
        if g.any():out[a]=Z[g].max(0)>(Z[h].max(0) if h.any() else -np.inf)
    return out.ravel()
if __name__=='__main__':
    rows=[]
    with Pool(8) as pool:
        for n in SETS:
            if 'reseed' in n:continue
            P=load(n);H=np.array(pool.map(one,P,chunksize=16));z=np.load(O/f'03_pairwise_diagnostics/grid/{n}.npz');S=np.unpackbits(z['win'],axis=1)[:,:int(z['n_w'])].astype(bool)
            g=np.array([r['group'] for r in P]);sc=g if n=='kitti' else np.array([r['scene'] for r in P]);fr=np.array([r['ok'][r['best']] for r in P]);N=len(P)
            h=int(H.sum(0).argmax());s=int(S.sum(0).argmax());lh=np.zeros(N,bool);ls=np.zeros(N,bool)
            for c in np.unique(sc):
                t=sc==c;lh[t]=H[t,int(H[~t].sum(0).argmax())];ls[t]=S[t,int(S[~t].sum(0).argmax())]
            d=lambda a,b:(round(100*float((a.astype(float)-b).mean()),2),ci(a.astype(float)-b,g))
            q=dict(set=n,n=N,frozen_soft=int(fr.sum()),hard_best=int(H[:,h].sum()),hard_limit=float(LIM_[h//len(V)]),hard_overlap_factor=float(A[h%len(V)]),soft_best=int(S[:,s].sum()),hard_loso=int(lh.sum()),soft_loso=int(ls.sum()))
            for k,(a,b) in dict(frozen_minus_hard_best=(fr,H[:,h]),soft_best_minus_hard_best=(S[:,s],H[:,h]),soft_loso_minus_hard_loso=(ls,lh)).items():x,y=d(a,b);q|={k:x,k+'_lo':y[0],k+'_hi':y[1]}
            rows.append(q);print(q,flush=True)
    with open(O/'06_hard_joint.csv','w',newline='',encoding='utf-8') as h:c=csv.DictWriter(h,rows[0]);c.writeheader();c.writerows(rows)
