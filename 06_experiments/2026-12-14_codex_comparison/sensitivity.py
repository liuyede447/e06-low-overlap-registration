from common import *
import torch,math
torch.set_num_threads(1)
from torch.nn.functional import max_pool2d
sys.path.insert(0,str(F/'src'))
from dense import Surface,move as push,inverse as inv
def samples(p):
 X,Y,*_=data(p)
 gen=torch.Generator().manual_seed(int(p.stem))
 X,Y=[torch.from_numpy(q).cuda() for q in (X,Y)]
 A,B=[q[torch.randperm(len(q),generator=gen)[:4096].cuda()] for q in (X,Y)]
 return X,Y,A,B
def one(t,p,q):
 xx=push(t,p)
 rates={}
 for deg in (1.,.5,2.):
  s=object.__new__(Surface);s.cell=math.radians(deg);s.W,s.H=int(360/deg),int(180/deg)
  key,r=s._ray(q);idx,rad=s._ray(xx)
  near=q.new_full((s.W*s.H,),math.inf).scatter_reduce_(0,key,r,'amin')
  seen=near[idx].isfinite()
  for n in ([3,1,5] if deg==1 else [3]):
   d=-max_pool2d(-near.view(1,1,s.H,s.W),n,1,n//2).flatten()[idx]
   for tol in ([.10,.05,.15] if (deg,n)==(1,3) else [.10]):
    name='default' if (deg,n,tol)==(1,3,.1) else 'deg'+str(deg) if deg!=1 else 'pool'+str(n) if n!=3 else 'tol'+str(tol)
    rates[name]=(seen & (rad<d-tol)).float().mean(1).cpu().numpy()
 return rates
fn=Path('sensitivity.csv');done=set(r['id'] for r in csv.DictReader(fn.open())) if fn.exists() else set()
with fn.open('a',newline='') as f:
 for i,p in enumerate(paths()):
  if p.stem in done:continue
  buf=(ctypes.c_ulonglong*8)();buf[0]=64
  ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf))
  if buf[2]<860*1024**2:
   print("trimming own process",ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1)),flush=True)
   time.sleep(1)
   ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf))
   if buf[2]<820*1024**2:raise SystemExit('memory pause')
 
  if torch.cuda.mem_get_info()[0]<700*1024**2:raise SystemExit('VRAM')
  z=read(p);t=torch.from_numpy(z['T1']).cuda();X,Y,A,B=samples(p)
  a=one(t,A,Y);b=one(inv(t),B,X);e=z['e'];y=z['ok1']
  r=dict(id=p.stem,space=space(str(z['scene'])),e06=int(z['ok']),maxdiff=max(np.abs(a['default']-e[:,2]).max(),np.abs(b['default']-e[:,7]).max()))
  for k in a:
   v=e.copy();v[:,2]=a[k];v[:,7]=b[k];j=score(v,z['bij']).argmax()
   r[k]=int(y[j]);r['switch_'+k]=int(j!=z['best'])
  write(f,r)
  if i%100==0:print(i,r['maxdiff'],torch.cuda.max_memory_reserved()/2**20,flush=True)
  if i==4 and r['maxdiff']>.01:break

