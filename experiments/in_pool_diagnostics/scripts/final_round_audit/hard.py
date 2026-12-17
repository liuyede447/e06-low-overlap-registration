import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Hard conflict limit against the soft penalty on the same pools. f is E06's own conflict (1 deg map, 3x3 pooling), not the SVC test. Post hoc.
If no candidate passes the limit, all candidates stay (rule of supplement.py)."""
import sys,csv,json;sys.stdout.reconfigure(encoding='utf-8')
from pools import *
O=Path(__file__).resolve().parents[1];TH=np.array([.002,.005,.01,.015,.02,.03,.04,.05,.065,.08,.1,.12,.16,.2,.3,np.inf])
R0=json.loads((F/'supplement/result.json').read_text(encoding='utf-8')) if (F/'supplement/result.json').exists() else {}
HW=np.array([float(x) for x in sys.argv[1:3]]) if len(sys.argv)>2 else w[:2]
rows=[];flat=[]
def win(Z,f,ok,v,t):
    m=f<=t;m=m if m.any() else np.ones(len(f),bool);i=np.flatnonzero(m);return bool(ok[i[(Z[i,:2]@v).argmax()]])
rng=np.random.default_rng(20261216)
def ci(d,c):
    u,i=np.unique(c,return_inverse=True);a=np.bincount(i,d);m=np.bincount(i);j=rng.integers(0,len(u),(10000,len(u)));return np.round(np.percentile(a[j].sum(1)/m[j].sum(1)*100,[2.5,97.5]),2).tolist()
for n in SETS:
    if 'reseed' in n:continue
    P=load(n);Z=[z3(r['b'],r['o'],r['f']) for r in P];f=[r['f'].sum(1) for r in P];ok=[r['ok'] for r in P];N=len(P);g=[r['group'] for r in P]
    soft=np.array([o[r['best']] for o,r in zip(ok,P)],float)
    A=np.array([[win(z,x,o,w[:2],t) for t in TH] for z,x,o in zip(Z,f,ok)],float);B=np.array([[win(z,x,o,HW,t) for t in TH] for z,x,o in zip(Z,f,ok)],float)
    c=np.concatenate([x[o] for x,o in zip(f,ok)]);e=np.concatenate([x[~o] for x,o in zip(f,ok)]);i=int(np.flatnonzero(TH==.02)[0]);b=int(A.sum(0).argmax());b2=int(B.sum(0).argmax())
    allrej=np.mean([bool(o.any() and (x[o]>.02).all()) for x,o in zip(f,ok)])
    q=dict(set=n,n=N,soft=int(soft.sum()),hard02_same_weights=int(A[:,i].sum()),hard02_refit=int(B[:,i].sum()),best_limit_same=float(TH[b]),best_same=int(A[:,b].sum()),best_limit_refit=float(TH[b2]),best_refit=int(B[:,b2].sum()),
      diff02_same=round(100*(soft-A[:,i]).mean(),2),ci02_same=ci(soft-A[:,i],g),diff02_refit=round(100*(soft-B[:,i]).mean(),2),ci02_refit=ci(soft-B[:,i],g),diff_best=round(100*(soft-A[:,b]).mean(),2),ci_best=ci(soft-A[:,b],g),
      correct_rejected02=round(100*(c>.02).mean(),2),wrong_passed02=round(100*(e<=.02).mean(),2),pairs_all_correct_rejected02=round(100*allrej,2),support_overlap_only=int(A[:,-1].sum()))
    rows.append(q);print(q,flush=True)
    flat+=[dict(set=n,limit=float(t),n=N,hard_same=int(A[:,k].sum()),hard_refit=int(B[:,k].sum()),correct_rejected=round(100*(c>t).mean(),2),wrong_passed=round(100*(e<=t).mean(),2)) for k,t in enumerate(TH)]
for p,r in(('06_hard_threshold.csv',rows),('06_hard_threshold_curve.csv',flat)):
    with open(O/p,'w',newline='',encoding='utf-8') as h:c=csv.DictWriter(h,r[0]);c.writeheader();c.writerows(r)
