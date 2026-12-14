from common import *
import torch
torch.set_num_threads(1)
sys.path.insert(0,str(F/'src'))
from dense import Surface,move as push,inverse as inv
from method import normals
def change(t,a,b):
 x=push(t,a.S);j,d=b.nearest(x)
 dot=(a.N@t[:,:3,:3].transpose(1,2)*b.N[j]).sum(2)
 return {k:((d<tau)&(dot>cos)).float().mean(1).cpu().numpy() for k,tau,cos in [('default',.1,.8),('d05',.05,.8),('d075',.075,.8),('d125',.125,.8),('cos07',.1,.7),('cos09',.1,.9)]}
def run(p):
 z=read(p);X,Y,*_=data(p);t=torch.from_numpy(z['T1']).cuda()
 gen=torch.Generator().manual_seed(int(p.stem))
 A,B=[Surface(torch.from_numpy(q).cuda(),normals,n_max=4096,gen=gen) for q in (X,Y)]
 a=change(t,A,B);b=change(inv(t),B,A);e=z['e'];y=z['ok1']
 r=dict(id=p.stem,space=space(str(z['scene'])),e06=int(z['ok']),maxdiff=max(np.abs(a['default']-e[:,1]).max(),np.abs(b['default']-e[:,6]).max()))
 for k in a:
  v=e.copy();v[:,1]=a[k];v[:,6]=b[k];j=score(v,z['bij']).argmax()
  r[k]=int(y[j]);r['switch_'+k]=int(j!=z['best'])
 return r
fn=Path('contact.csv');done=set(r['id'] for r in csv.DictReader(fn.open())) if fn.exists() else set()
with torch.no_grad(),fn.open('a',newline='') as out:
 for i,p in enumerate(paths()):
  if p.stem in done:continue
  guard()
  r=run(p);write(out,r)
  if i%100==0:print(i,r['maxdiff'],torch.cuda.max_memory_reserved()/2**20,flush=True)
