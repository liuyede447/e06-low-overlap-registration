from common import *
out=Path('rank200.csv')
done=set(r['id'] for r in csv.DictReader(out.open())) if out.exists() else set()
with out.open('a',newline='') as file:
 for p in paths():
  if p.stem in done:continue
  guard()
  q=Path('sc2_200')/p.name
  if not q.exists():break
  T=read(q)['T'].astype(float);z=read(p)
  X,Y,s,d=[v.astype(float) for v in data(p)]
  ic=np.array([(np.linalg.norm(move(s,t)-d,axis=1)<.1).sum() for t in T])
  a=ic.argmax();j,k=select(X,Y,view(X),view(Y),T,ic)
  gt=z['truth'].astype(float)
  y=(((T[:,:3,:3]*gt[:3,:3]).sum((1,2))-1)*.5>=np.cos(np.deg2rad(15)))&(np.linalg.norm(T[:,:3,3]-gt[:3,3],axis=1)<=.3)
  write(file,dict(id=p.stem,space=space(str(z['scene'])),e06=int(z['ok']),ic=int(y[a]),svc=int(y[j]),rank=k,first=a,winner=j,ties=int((ic==ic[a]).sum()),pool=int(y.any()),native=int(z['native_raw'][3]),ic_diff=int(a!=read(q)['ic'].argmax())))
