import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""All pair-level diagnoses. Writes 03_pairwise_diagnostics/<set>.csv and grid/<set>.npz (strict wins for every weight of the grid). Usage: run_diag.py [set ...]"""
import sys,csv;sys.stdout.reconfigure(encoding='utf-8')
from multiprocessing import Pool
from pools import *;from diag import *
OUT=Path(__file__).resolve().parents[1]/'03_pairwise_diagnostics'
# weights as log ratios to the frozen ones: p = (1, 10^u, 10^v) in units of the frozen terms; (0,0) is the frozen rule
U=np.round(np.arange(-3,3.0001,.05),2);UV=np.stack(np.meshgrid(U,U,indexing='ij'),-1).reshape(-1,2)
P=np.c_[np.ones(len(UV)),10**UV];P=np.r_[P,[[1,0,0],[0,1,0],[0,0,1]],np.c_[np.ones(len(U)),np.zeros(len(U)),10**U],np.c_[np.ones(len(U)),10**U,np.zeros(len(U))],np.c_[np.zeros(len(U)),np.ones(len(U)),10**U]];P/=P.sum(1,keepdims=True)
D_B,D_S=.01,1/4096
def forms(b,o,f):
    """z5, single aggregations of z5, and z3."""
    lb,so,sf=np.log(np.maximum(b,.3))[:,None],np.log(o+.02).sum(1)[:,None],-f.sum(1)[:,None]
    return dict(z5=np.c_[b,o,-f],floor=np.c_[lb,o,-f],overlap=np.c_[b,so,-f],conflict=np.c_[b,o,sf],z3=np.c_[lb,so,sf])
def one(a):
    r,seed=a;b,o,f,ok,j=r['b'],r['o'],r['f'],r['ok'],r['best'];F=forms(b,o,f);T=F['z3']*w;s=T.sum(1);n=len(b)
    q=dict(id=r['id'],scene=r['scene'],group=r['group'],pool=n,n_ok=int(ok.sum()),frozen=int(ok[j]),pool_ok=int(ok.any()))
    for k,z in F.items():q['o_'+k]=int(mono(z,ok))
    C=F['z5'][ok];R=F['z5'][~ok];c3=F['z3'][ok];r3=F['z3'][~ok]
    q['twin5']=int(len(C)>0 and twin(C,R).all());q['twin3']=int(len(C)>0 and twin(c3,r3).all())
    # tolerance: a wrong pose needs to beat the correct one by / may trail it by one or four sampling units in each raw term
    for t,u in (('loose1',1),('loose4',4),('tight1',-1),('tight4',-4)):
        g=np.array([D_B*u,D_S*u,D_S*u,D_S*u,D_S*u]);q['o5_'+t]=int(mono(F['z5'],ok,g))
        h=np.array([.01*u,.01*u,2*D_S*u]);q['o3_'+t]=int(mono(F['z3'],ok,h))
    m,p,bad=linear(T,ok);q['lin']=m;q['lp_fail']=bad;q['p']=' '.join(f'{x:.4f}' for x in p) if p is not None else ''
    Z=np.c_[w[0]*np.log(np.maximum(b,.3)),w[1]*np.log(o+.02),-w[2]*f];m5,_,bad=linear(Z,ok);q['lin5']=m5;q['lp_fail']+=bad
    q['gap']=s[ok].max()-s[~ok].max() if ok.any() and not ok.all() else (np.inf if ok.any() else -np.inf)
    q['rank']=int(1+(s>s[ok].max()).sum()) if ok.any() else 0
    q['ntop']=int((s>=s.max()-1e-6).sum())
    # winner against the best correct pose
    if ok.any() and not ok[j]:
        c=np.flatnonzero(ok)[s[ok].argmax()];d=T[j]-T[c];q|=dict(lead_b=d[0],lead_o=d[1],lead_f=d[2])
    # placebo: as many random wrong poses play the correct ones
    g=np.random.default_rng(seed);W0=np.flatnonzero(~ok);k=int(ok.sum()) or 1;h=np.zeros(4);N=5
    if len(W0)>k:
        for _ in range(N):
            y=np.zeros(n,bool);y[g.choice(W0,k,replace=False)]=True;u=~ok
            y2=y[u];h+=[mono(F['z5'][u],y2),mono(F['z3'][u],y2),linear(T[u],y2)[0]>1e-6,first(s[u],y2)]
        q|=dict(pl_5=h[0]/N,pl_3=h[1]/N,pl_lin=h[2]/N,pl_frozen=h[3]/N)
    if 'reg' in r:q['reg']=int(ok[r['reg'].argmax()])
    G=T@P.T.astype(np.float64);win=(G[ok].max(0)>G[~ok].max(0)) if ok.any() and not ok.all() else np.full(len(P),bool(ok.any()))
    return q,win
if __name__=='__main__':
    (OUT/'grid').mkdir(exist_ok=True)
    with Pool(8) as pool:
        for n in sys.argv[1:] or SETS:
            A=load(n,raw=True)
            for r in A:
                z=r.pop('z')
                if 'reg' in z:r['reg']=z['reg']
            X=pool.map(one,[(r,i) for i,r in enumerate(A)],chunksize=8);Q=[x[0] for x in X];K=sorted({k for q in Q for k in q},key=lambda k:list(Q[0]).index(k) if k in Q[0] else 99)
            for q in Q:assert q['pool_ok']>=q['o_z5']>=q['o_z3']>=(q['lin']>1e-6)>=0 and (not q['frozen'] or q['lin']>0 or q['gap']<=1e-6),q
            assert all(q['o_z5']>=q['o_'+k]>=q['o_z3'] for q in Q for k in('floor','overlap','conflict')) and all((q['lin5']>1e-6)>=(q['lin']>1e-6) for q in Q)
            with open(OUT/f'{n}.csv','w',newline='',encoding='utf-8') as h:c=csv.DictWriter(h,K);c.writeheader();c.writerows(Q)
            G=np.array([x[1] for x in X]);np.savez_compressed(OUT/f'grid/{n}.npz',win=np.packbits(G,axis=1),n_w=len(P),P=P,ids=[q['id'] for q in Q],scene=[q['scene'] for q in Q],group=[q['group'] for q in Q])
            S=lambda k:sum(int(q[k]) for q in Q);L=lambda k:sum(q[k]>1e-6 for q in Q)
            print(f"{n:14s} n={len(Q)} pool {S('pool_ok')} | z5 {S('o_z5')} floor {S('o_floor')} overlap {S('o_overlap')} conflict {S('o_conflict')} z3 {S('o_z3')} | lin5 {L('lin5')} lin3 {L('lin')} | shared best {G.sum(0).max()} | frozen {S('frozen')} | lp fail {S('lp_fail')}",flush=True)
