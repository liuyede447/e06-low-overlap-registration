from stats import *
old={r['id']:r for r in read_csv('svc')}
out=Path('cross.csv')
done=set(r['id'] for r in read_csv('cross')) if out.exists() else set()
with out.open('a',newline='') as f:
 for p in paths():
  if p.stem in done:continue
  guard()
  u=old[p.stem];z=read(p);e=z['e'];b=z['bij'];T=z['T1'].astype(float);y=z['ok1']
  r=dict(id=p.stem,space=u['space'],e06=int(z['ok']),svc=int(u['svc']))
  X,Y,s,d=[v.astype(float) for v in data(p)]
  ic=np.array([(np.linalg.norm(move(s,t)-d,axis=1)<.1).sum() for t in T])
  order=np.argsort(-ic,kind='stable');k=int(u['rank'])
  if k==0:cache={i:False for i in order}
  else:
   assert order[k-1]==int(u['winner'])
   cache={i:False for i in order[:k-1]};cache[order[k-1]]=True
  vx,vy=view(X),view(Y)
  no=W['lbij']*np.log(b.clip(.3))+W['lov10']*np.log(e[:,[1,6]]+.02).sum(1)
  for label,vec in [('bij',b),('ovbij',no),('reverseIC',ic)]:
   ids=np.argsort(-vec,kind='stable') if label!='reverseIC' else len(ic)-1-np.argsort(-ic[::-1],kind='stable')
   r[label]=int(y[ids[0]])
   j=ids[0]
   for a in ids:
    if a not in cache:cache[a]=test(X,Y,vx,vy,T[a])
    if cache[a]:j=a;break
   r[label+'_gate']=int(y[j])
  write(f,r)
