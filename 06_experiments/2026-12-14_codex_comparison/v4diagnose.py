from v4inputs import *
from analyze_turn import one
def check(p):
 z=read(p);r=one(p)
 t0,inp=get(p.name)
 X,Y=[q.astype(float) for q in inp[:2]]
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
 for k,t in [('winner',z['T'][int(r['base'])]),('reference',z['truth']),('offpose',z['T'][int(r['no_gate'])])]:
  t=t.astype(float)
  r[k+'_contact']=.5*(np.isfinite(vy[0].query(move(X,t),distance_upper_bound=.1)[0]).mean()+np.isfinite(vx[0].query(move(Y,inverse(t)),distance_upper_bound=.1)[0]).mean())
 return r
fn=Path('V4_turn_contact.csv')
done=set(r['id'] for r in csv.DictReader(fn.open())) if fn.exists() else set()
with fn.open('a',newline='') as f:
 for _ in range(300):
  for p in sorted(Path('halfturn_V4').glob('*.npz')):
   if p.stem in done or time.time()-p.stat().st_mtime<1:continue
   guard();write(f,check(p));done.add(p.stem)
  if len(done)==348:break
  time.sleep(2)
print(len(done))
