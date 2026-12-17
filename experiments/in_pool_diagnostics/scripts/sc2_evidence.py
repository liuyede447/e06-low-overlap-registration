"""Evidence that was never stored, on the surfaces and seeds of the stored runs. Frozen method code, nothing tuned.
 sc2: the 200 SC2-PCR hypotheses of the SVC pipeline (written by full_scan_baselines/scripts/sc2_200.py, not archived), before and after the five-step refinement
 truth: the reference pose, before and after refinement; true matches and geometry of the pair
 check: largest difference between recomputed and stored evidence of the E06 pool
Needs the datasets and a GPU. Usage: python sc2_evidence.py <group> [--every N]"""
import sys,time
from pathlib import Path
import numpy as np,torch
BASE=Path(__file__).resolve().parents[2]/'full_scan_baselines';sys.path.insert(0,str(BASE/'scripts'))
import inputs
inputs.SIZE|=dict(used_predator=876,used_geotr=876)
from inputs import Group,good,read,save,OUT as OLD,GT
from dense import Surface,evidence,inverse,refine
from method import normals,Residuals,support
from signals import C,DEV
OUT=Path(__file__).resolve().parents[1]/'results/sc2_pool'
name=sys.argv[1];step=int(sys.argv[sys.argv.index('--every')+1]) if '--every' in sys.argv else 1
if name in('used_predator','used_geotr'):
    def _lo_used(self,f=Group._lo):
        f(self)
        if self.kind=='geotr':self.items={s:(i,k,GT/'results/used_geotr'/(s+'.npz')) for s,(i,k,p) in self.items.items()}
    Group._lo=_lo_used
    if name=='used_geotr':
        def _get(self,k):
            i,key,p=self.items[k];z=read(p);X,Y=(self.half.cloud(key[1],v).cpu().numpy().astype(np.float32) for v in key[2:])
            q=read(GT/f'results/geotr_used/{key[0]}_{key[1]}_{key[2]}_{key[3]}.npz');assert int(q['index'])==i
            s,d,_=inputs.cap(q['s'].astype(np.float32),q['d'].astype(np.float32),i);return z,X,Y,s,d,i,f'{key[1]}/{key[2]}',None
        Group._get_lo=_get
g,t0,worst=Group(name),time.time(),[]
def ev(T,A,B):
    return torch.cat([torch.cat([evidence(t,A.S[:C.n_eval],A.N[:C.n_eval],B),evidence(inverse(t),B.S[:C.n_eval],B.N[:C.n_eval],A)],1) for t in T.split(100)])
with torch.no_grad():
    for i,k in enumerate(g.ids()[::step]):
        p=OUT/f'{name}/{k}.npz'
        if p.exists():worst.append(float(read(p)['check']));continue
        v=g.get(k);z=v['z'];X,Y,s,d=(torch.tensor(v[q],device=DEV) for q in('X','Y','s','d'))
        q=torch.Generator().manual_seed(v['seed']);A,B=(Surface(x,normals,n_max=C.n_surface,gen=q) for x in(X,Y))
        _,inv=torch.unique(d,dim=0,return_inverse=True);m=int(inv.max())+1;res=Residuals(s,d);sup=lambda T:support(res(T),C.tau,inv,m)
        f=lambda T:torch.tensor(np.asarray(T),dtype=torch.float32,device=DEV).reshape(-1,4,4);r={}
        r['check']=float(np.abs(ev(f(z['T1']),A,B).cpu().numpy()-z['e']).max());worst.append(r['check'])
        G=f(v['G']);R=refine(G,A.S[:C.n_probe],A.N[:C.n_probe],B,steps=C.dense_steps)
        r|=dict(g_b0=sup(G),g_b1=sup(R),g_e0=ev(G,A,B),g_e1=ev(R,A,B),g_ok1=good(R.cpu().numpy(),v['G'],v['sub']))
        a=(s@G[0,:3,:3].T+G[0,:3,3]-d).norm(dim=1)<C.tau;S=s[a]
        r|=dict(n=len(s),k=int(a.sum()),k_unique=len(torch.unique(d[a],dim=0)),spread=torch.linalg.svdvals((S-S.mean(0)).double()).cpu().numpy()/max(len(S),1)**.5 if len(S)>2 else np.zeros(3))
        r|=dict(points=np.array([len(X),len(Y)]),depth=np.array([float(x.norm(dim=1).median()) for x in(X,Y)]),baseline=float(G[0,:3,3].norm()),angle=float(np.degrees(np.arccos(np.clip((np.trace(v['G'][:3,:3])-1)/2,-1,1)))),cells=np.array([int(x.seen.sum()) for x in(A,B)]))
        h=OLD/f'sc2_200/{name}/{k}.npz'
        if h.exists():
            T=read(h)['T'];T=T[np.isfinite(T).all((1,2))];r['s_n']=len(T)
            if len(T):
                T=f(T);U=refine(T,A.S[:C.n_probe],A.N[:C.n_probe],B,steps=C.dense_steps)
                r|=dict(s_b0=sup(T),s_b1=sup(U),s_e0=ev(T,A,B),s_e1=ev(U,A,B),s_ok0=good(T.cpu().numpy(),v['G'],v['sub']),s_ok1=good(U.cpu().numpy(),v['G'],v['sub']))
        save(p,**{a:(b.cpu().numpy() if torch.is_tensor(b) else b) for a,b in r.items()},scene=str(z.get('scene',v['cluster'])),cluster=v['cluster'])
        if i%200==0:print(name,i,round(time.time()-t0),'check',r['check'],flush=True)
w=np.array(worst);print('DONE',name,len(w),round(time.time()-t0),'stored pool evidence: median diff',np.median(w),'largest',w.max(),'above 1e-3:',int((w>1e-3).sum()),flush=True)
