"""Linear feasibility of in-pool mis-selections, exactly as defined in Supplementary Section S11. Every correct candidate is solved (no Pareto pre-filter).
Reads stored pair caches only. Writes feasibility_pairs.csv and feasibility_counts.json."""
import sys,csv,json,collections
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np,scipy
from scipy.optimize import linprog
H=Path(__file__).resolve().parents[1]/'results';sys.path.insert(0,str(Path(__file__).resolve().parent));sys.stdout.reconfigure(encoding='utf-8')
from pools import load,z3,w
EPS=1e-6;LOG=[]
def lp(c,W):
    """max t s.t. v>=0, sum v=1, v.(c-w_j)>=t. Returns t*, v*."""
    d=c[None]-W;n=d.shape[1]
    for m in('highs','highs-ds','highs-ipm'):
        r=linprog(np.r_[np.zeros(n),-1],A_ub=np.c_[-d,np.ones(len(d))],b_ub=np.zeros(len(d)),A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,None)]*n+[(None,None)],method=m)
        if r.status==0:return float(r.x[-1]),r.x[:-1]
        LOG.append((m,int(r.status),r.message))
    raise RuntimeError('no solver returned an optimum')
def solve(Z,ok):
    R=[lp(c,Z[~ok]) for c in Z[ok]];i=int(np.argmax([r[0] for r in R]));return R[i]
def status(t):return 'feasible' if t>EPS else 'tie' if t>=-EPS else 'infeasible'
def exact(Z,ok):
    """Sign of t* in rational arithmetic on the stored doubles, by clipping the weight triangle (no solver, no tolerance)."""
    F=[[Fr(float(x)) for x in r] for r in Z];W=[F[j] for j in np.flatnonzero(~ok)];touch=False
    for i in np.flatnonzero(ok):
        poly=[(Fr(1),Fr(0),Fr(0)),(Fr(0),Fr(1),Fr(0)),(Fr(0),Fr(0),Fr(1))];D=[[a-b for a,b in zip(F[i],q)] for q in W]
        for d in D:
            g=[sum(a*b for a,b in zip(d,v)) for v in poly];new=[]
            for k in range(len(poly)):
                u,v,gu,gv=poly[k-1],poly[k],g[k-1],g[k]
                if gu*gv<0:
                    s=gu/(gu-gv);new.append(tuple(a+(b-a)*s for a,b in zip(u,v)))
                if gv>=0:new.append(v)
            poly=new
            if not poly:break
        if not poly:continue
        touch=True;m=tuple(sum(v[k] for v in poly)/len(poly) for k in range(3))   # centroid of the closed feasible set
        if all(sum(a*b for a,b in zip(d,m))>0 for d in D):return 'feasible'
    return 'tie' if touch else 'infeasible'
if __name__=='__main__':
    SRC=[('dev','frozen','dev'),('V1','frozen','v1'),('V2','frozen','v2'),('dev','archived','dev_reseed'),('V1','archived','v1_reseed')]
    rows=[];CNT={}
    for split,run,name in SRC:
        P=load(name);wrong=[r for r in P if r['ok'].any() and not r['ok'][r['best']]]
        for r in wrong:
            Z=z3(r['b'],r['o'],r['f']);ok=r['ok'];t,v=solve(Z,ok);t2,_=solve(Z*w,ok);e=exact(Z,ok);assert status(t)==status(t2)==e,(name,r['id'],t,t2,e)
            lead=[j for j in np.flatnonzero(~ok) if any(abs(v@(Z[c]-Z[j]))<1e-9 for c in np.flatnonzero(ok))] if status(t)=='tie' else []
            rows.append(dict(split=split,run=run,id=r['id'],scene=r['scene'],n_correct=int(ok.sum()),n_wrong=int((~ok).sum()),t_star=repr(t),t_star_frozen_units=repr(t2),w_support=round(v[0],6),w_overlap=round(v[1],6),w_conflict=round(v[2],6),status=status(t),exact=e))
        c=collections.Counter(x['status'] for x in rows if x['split']==split and x['run']==run);CNT[f'{split}_{run}']=dict(pairs=len(P),correct=sum(bool(r['ok'][r['best']]) for r in P),missselected=len(wrong),**{k:c[k] for k in('feasible','tie','infeasible')});print(split,run,CNT[f'{split}_{run}'],flush=True)
    def tot(ks):return {k:sum(CNT[x][k] for x in ks) for k in('missselected','feasible','tie','infeasible')}
    out=dict(eps=EPS,scipy=scipy.__version__,solver_failures=len(LOG),log=LOG,counts=CNT,frozen=tot(['dev_frozen','V1_frozen','V2_frozen']),old_mixture=tot(['dev_archived','V1_archived','V2_frozen']),smallest_abs_nonzero_t=min(abs(float(x['t_star'])) for x in rows if x['status']!='tie'),largest_abs_tie_t=max([abs(float(x['t_star'])) for x in rows if x['status']=='tie'] or [0]))
    for e in(1e-9,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3):out[f'frozen_at_{e:g}']=dict(collections.Counter('feasible' if float(x['t_star'])>e else 'tie' if float(x['t_star'])>=-e else 'infeasible' for x in rows if x['run']=='frozen'))
    with open(H/'feasibility_pairs.csv','w',newline='',encoding='utf-8') as h:c=csv.DictWriter(h,rows[0]);c.writeheader();c.writerows(rows)
    (H/'feasibility_counts.json').write_text(json.dumps(out,indent=1),encoding='utf-8');print(json.dumps({k:v for k,v in out.items() if k!='counts'},indent=1))
    for x in rows:
        if x['status']!='feasible':print(x['split'],x['run'],x['id'],x['status'],x['t_star'],x['w_support'],x['w_overlap'],x['w_conflict'])
