from common import *
from stats import read_csv
def frac(x,y,t):
 return np.isfinite(y.query(move(x,t),distance_upper_bound=.1)[0]).mean()
with open('V2_turn_contact.csv','w',newline='') as f:
 for r in read_csv('V2_reference'):
  guard();p=r['id']+'.npz';z=read(Path('halfturn_V2')/p);X,Y,*_=data(V/p);X=X.astype(float);Y=Y.astype(float)
  vx,vy=cKDTree(X),cKDTree(Y)
  T=z['T'].astype(float)
  for k,t in [('winner',T[int(r['base'])]),('reference',z['truth'].astype(float)),('offpose',T[int(r['no_gate'])])]:
   r[k+'_contact']=(frac(X,vy,t)+frac(Y,vx,inverse(t)))*.5
  write(f,r)
a=read_csv('V2_turn_contact')
for g,s in [('flip','rejected'),('flip','empty'),('control','pass'),('other_lost','rejected')]:
 q=[r for r in a if r['group']==g and r['stage']==s]
 zero=[r for r in q if max(float(r['base_fwd']),float(r['base_rev']))==0]
 for t in [q,zero]:
  print(g,s,len(t),np.round([np.median([float(r[k+'_contact']) for r in t]) for k in ['winner','reference','offpose']],4),sum(float(r['winner_contact'])<.01 for r in t))
for r in a:
 if r['id'] in ['07219','10807']:print(r['id'],r['winner_contact'],r['reference_contact'],r['offpose_contact'])
