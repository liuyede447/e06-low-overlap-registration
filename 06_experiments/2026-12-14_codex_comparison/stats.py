from common import *
def read_csv(n,m=None):
 q=list(csv.DictReader(open(n+'.csv')))
 if m is not None:q=[r for r in q if int(r['low'])==m]
 assert len(set(r['id'] for r in q))==len(q)
 return q
def versus(q,one,two):
 x,y=[np.array([int(r[k]) for r in q]) for k in [one,two]]
 s,g=np.unique([r['space'] for r in q],return_inverse=True)
 g=g.ravel();d=x-y;count=np.bincount(g);a=np.bincount(g,weights=d)
 draws=np.random.default_rng(2026).integers(0,len(s),(10000,len(s)))
 ci=np.quantile(100*a[draws].sum(1)/count[draws].sum(1),[.025,.975])
 return dict(n=len(q),spaces=len(s),A=one,B=two,a_ok=x.sum(),b_ok=y.sum(),wins=(d==1).sum(),losses=(d==-1).sum(),delta=round(100*d.mean(),3),lo=round(ci[0],3),hi=round(ci[1],3),min_loo=int(d.sum()-a.max()),max_loo=int(d.sum()-a.min()))
def main():
 rows=[]
 def add(n,q,k,l):
  v=versus(q,k,l);rows.append(dict(run=n,**v))
  print(n,k,l,v['a_ok'],v['b_ok'],v['wins'],v['losses'],v['delta'],v['lo'],v['hi'])
 for n in ['dev','v1','v2','v4']:
  q=read_csv('base_'+n) if n!='v4' else read_csv('V4_labels',1)
  assert len(q)==dict(dev=653,v1=653,v2=640,v4=721)[n]
  for k in ['mean10','log10','mean5','log5','support']:add(n,q,'e06',k)
  if n in ['dev','v1']:
   for stage in '01':add(n,q,'line_fine'+stage,'svc_fine'+stage)
 for n in ['svc','rank200','sensitivity','contact','line_replay']:
  if not Path(n+'.csv').exists():continue
  q=read_csv(n)
  if len(q)!=640:continue
  if n in ['svc','rank200']:
   add(n,q,'svc','ic');add(n,q,'e06','svc')
   print('fallback',sum(int(r['rank'])==0 for r in q),'ties',sum(int(r['ties'])>1 for r in q))
  elif n=='line_replay':
   for k,l in [('gate','bij'),('replay','gate'),('replay','orig')]:add(n,q,k,l)
  else:
   for k in q[0]:
    if 'switch_'+k in q[0]:add(n,q,k,'default' if k!='default' else 'e06')
   print('max error',max(float(r['maxdiff']) for r in q))
 with open('comparisons.csv','w',newline='') as f:
  for r in rows:write(f,r)
if __name__=='__main__':main()
