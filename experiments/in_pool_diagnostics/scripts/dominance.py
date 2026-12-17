"""Weak dominance (at least as large in every coordinate, equality allowed) among in-pool mis-selections. Reads stored caches only. Writes dominance_pairs.csv and dominance_counts.csv."""
import sys,csv,collections
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parents[1]/'results';sys.path.insert(0,str(Path(__file__).resolve().parent));sys.stdout.reconfigure(encoding='utf-8')
from pools import load,z3,w,EXPECT
def lost(Z,ok):
    """Every correct row is matched or exceeded in all columns by some wrong row."""
    return all(any((Z[j]>=c).all() for j in np.flatnonzero(~ok)) for c in Z[ok])
def same(Z,ok):
    """Every correct row has a wrong row with identical values."""
    return all(any((Z[j]==c).all() for j in np.flatnonzero(~ok)) for c in Z[ok])
SETS=['v4','kitti','lock_fpfh','lock_fcgf','lock_predator','lock_geotr','svc_v4','svc_kitti','svc_lock_fpfh','svc_lock_fcgf','svc_lock_predator','svc_lock_geotr','dev','v1','v2','dev_reseed','v1_reseed']
rows=[];out=[]
for n in SETS:
    P=load(n);assert len(P)==EXPECT[n];c=collections.Counter()
    for r in P:
        b,o,f,ok=r['b'],r['o'],r['f'],r['ok'];Z=z3(b,o,f);j=int((Z@w).argmax());win=bool(ok[j])
        if win:c['correct']+=1;continue
        if not ok.any():c['none']+=1;continue
        lb,so,sf=Z.T;F=dict(z5=np.c_[b,o,-f],floor=np.c_[lb,o,-f],overlap=np.c_[b,so,-f],conflict=np.c_[b,o,sf],nofloor=np.c_[b,so,sf],z3=Z);L={k:lost(v,ok) for k,v in F.items()}
        assert not L['z5'] or L['z3']
        only3=L['z3'] and not L['z5'];src=''
        if only3:
            s=[k for k in('overlap','conflict','floor') if L[k]];src='+'.join(s) if s else ('overlap&conflict jointly' if L['nofloor'] else 'needs floor')
        q=dict(set=n,id=r['id'],scene=r['scene'],n_correct=int(ok.sum()),dom5=int(L['z5']),dom3_only=int(only3),source=src,floor_needed=int(L['z3'] and not L['nofloor']),floor_tie=int(same(Z,ok) and not same(F['nofloor'],ok)),identical3=int(same(Z,ok)),any_equal=int(any((Z[j]==c).all() for c in Z[ok] for j in np.flatnonzero(~ok))),correct_below_floor=int((b[ok]<.3).any()),all_correct_below_floor=int((b[ok]<.3).all()));rows.append(q)
        c['mis']+=1;c['dom5']+=L['z5'];c['dom3']+=only3;c['src:'+src]+=only3
        for k in('floor_needed','floor_tie','identical3','any_equal','correct_below_floor','all_correct_below_floor'):c[k]+=q[k]
    N=len(P);fail=c['none']+c['mis'];assert N==c['correct']+fail
    e=dict(set=n,pairs=N,correct=c['correct'],failures=fail,no_correct=c['none'],misselected=c['mis'],dom5=c['dom5'],dom3_only=c['dom3'],src_overlap=c['src:overlap'],src_conflict=c['src:conflict'],src_other=c['dom3']-c['src:overlap']-c['src:conflict'],floor_needed=c['floor_needed'],floor_tie=c['floor_tie'],identical3=c['identical3'],any_equal=c['any_equal'],correct_below_floor=c['correct_below_floor'],all_correct_below_floor=c['all_correct_below_floor'])
    for k in('no_correct','dom5','dom3_only','floor_needed'):e[k+'_pct_all']=f"{100*e[k]/N:.2f}";e[k+'_pct_fail']=f"{100*e[k]/fail:.2f}"
    out.append(e);print({k:v for k,v in e.items() if 'pct' not in k},{k:v for k,v in c.items() if k.startswith('src:') and v},flush=True)
for p,R in((H/'dominance_pairs.csv',rows),(H/'dominance_counts.csv',out)):
    with open(p,'w',newline='',encoding='utf-8') as h:c=csv.DictWriter(h,R[0]);c.writeheader();c.writerows(R)
