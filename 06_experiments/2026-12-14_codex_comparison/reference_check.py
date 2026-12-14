from common import *
from analyze_turn import one
def check(p):
 z=read(p);r=one(p)
 X,Y,*_=data(V/p.name);X=X.astype(float);Y=Y.astype(float)
 vx,vy=view(X),view(Y)
 def measure(t):
  t=t.astype(float)
  return blocked(X,t,vy)/len(Y),blocked(Y,inverse(t),vx)/len(X)
 a,b=measure(z['truth'])
 c,d=measure(z['T'][int(z['original'])])
 r.update(gt_fwd=a,gt_rev=b,gt_reject=int(max(a,b)>=.02),recheck_fwd=c,recheck_rev=d,recheck_disagree=int((max(c,d)<.02)!=bool(z['mask'][int(z['original'])])))
 if r['closest']!=None:
  e,f=measure(z['T'][r['closest']]);r['recheck_correct_reject']=int(max(e,f)>=.02)
 else:r['recheck_correct_reject']=None
 return r
if __name__=='__main__':
 out=Path('V2_reference.csv');done=set(r['id'] for r in csv.DictReader(out.open())) if out.exists() else set()
 with out.open('a',newline='') as f:
  for p in sorted(Path('halfturn_V2').glob('*.npz')):
   if p.stem not in done:guard();write(f,check(p))
 a=list(csv.DictReader(out.open()))
 print('rechecked',len(a),'disagree',sum(int(r['recheck_disagree']) for r in a))
 for g in ['flip','other_lost','control']:
  for stage in ['empty','rejected','rank','support','pass']:
   q=[r for r in a if r['group']==g and r['stage']==stage]
   if q:print(g,stage,len(q),sum(int(r['gt_reject']) for r in q),sum(int(r['recheck_correct_reject'] or 0) for r in q),round(np.median([max(float(r['gt_fwd']),float(r['gt_rev'])) for r in q]),4))
