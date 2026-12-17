"""Pair-level diagnosis. Definitions: 01_mathematical_spec.md. Larger is better in every column. A draw with a wrong pose counts as a loss."""
import numpy as np
from scipy.optimize import linprog
def beaten(c,w,slack=0.):
    """c (n,d), w (m,d): True where some row of w is >= c-slack in every column (strict Pareto dominance or an identical row)."""
    if not len(w):return np.zeros(len(c),bool)
    return (w[None]>=c[:,None]-slack).all(2).any(1)
def twin(c,w):
    return (w[None]==c[:,None]).all(2).any(1) if len(w) else np.zeros(len(c),bool)
def mono(z,ok,slack=0.):
    """Some weakly increasing scorer ranks a correct pose strictly first."""
    return bool(ok.any() and (~beaten(z[ok],z[~ok],slack)).any())
def margin(c,w):
    """max_p min_j p.(c-w_j) over the simplex. Returns value, p, status."""
    d=c[None]-w;n=d.shape[1]
    if (d.min(1)>0).all():  # better everywhere: feasible, still solved for the margin
        pass
    r=linprog(np.r_[np.zeros(n),-1],A_ub=np.c_[-d,np.ones(len(d))],b_ub=np.zeros(len(d)),A_eq=[[1]*n+[0]],b_eq=[1],bounds=[(0,None)]*n+[(None,None)],method='highs')
    return (float(r.x[-1]),r.x[:-1],0) if r.status==0 else (np.nan,None,int(r.status))
def linear(z,ok):
    """Best margin over the correct poses, its weights and the number of failed solves. inf if no wrong pose exists, -inf if no correct one."""
    if not ok.any():return -np.inf,None,0
    if ok.all():return np.inf,np.full(z.shape[1],1/z.shape[1]),0
    C,Wr=z[ok],z[~ok];keep=~beaten(C,Wr);best,arg,bad=-np.inf,None,0
    for c in (C[keep] if keep.any() else C):
        m,p,s=margin(c,Wr);bad+=s!=0
        if s==0 and m>best:best,arg=m,p
    return best,arg,bad
def first(s,ok):
    """Does the score s put a correct pose strictly above every wrong one?"""
    return bool(ok.any() and (ok.all() or s[ok].max()>s[~ok].max()))
CLASSES=('success','no_correct_pose','dominated_5d','dominated_3d_only','not_linear','shared_weights','frozen_weights','draw')
def classify(ok,frozen,o5,o3,lin,shared,tol=1e-6,gap=None):
    """Exactly one label, first match wins. lin = best linear margin, gap = frozen score of the best correct minus the best wrong pose."""
    if not ok.any():return 'no_correct_pose'
    if gap is not None and np.isfinite(gap) and abs(gap)<=tol:return 'draw'
    if frozen:return 'success'
    if not o5:return 'dominated_5d'
    if not o3:return 'dominated_3d_only'
    if not lin>tol:return 'not_linear'
    return 'frozen_weights' if shared else 'shared_weights'
