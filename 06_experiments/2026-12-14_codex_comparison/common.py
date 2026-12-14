import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import csv,json,sys,re,ctypes,time,pickle,_codecs
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
F=Path('../2026-12-10_candidate-funnel')
V=Path('../2026-12-11_registration-accept/results/v2/pairs')
D=Path('../../04_data')
W=json.loads((F/'results/freeze.json').read_bytes())['config']['weights']
exec('def space(scene):'+(F/'scripts/make_split.py').read_text('utf-8-sig').split('def space(scene):')[1].split('def main')[0])
def guard():
 b=(ctypes.c_ulonglong*8)();b[0]=64
 while ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(b)) and b[2]<900*1024**2:time.sleep(3)
class Reader(pickle.Unpickler):
 def find_class(self,m,k):
  return {('numpy.core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,('_codecs','encode'):_codecs.encode}[m,k]
def cloud(p,dev=False):
 root=D/'external'/('predator/data/indoor' if dev else 'predator_holdout')
 with open(root/str(p),'rb') as f:
  for _ in range(4):a=Reader(f).load()
 return np.asarray(a,dtype='f')
def paths():
 for p in sorted(V.glob('*.npz')):
  with np.load(p) as z:
   if str(z['dataset'])=='lo':yield p
def write(f,r):
 w=csv.DictWriter(f,fieldnames=r)
 if not f.tell():w.writeheader()
 w.writerow(r);f.flush()
def read(p):
 with np.load(p) as z:return dict(z)
def data(p):
 q=read(D/'processed/holdout_v2'/p.name)
 X,Y=[cloud(q[k]) for k in ('src','tgt')]
 s,d=[q[k].astype('f') for k in ['kpts_src','kpts_dst']]
 if len(s)>5000:
  idx=np.sort(np.random.default_rng(1000+int(p.stem)).choice(len(s),5000,replace=False))
  s,d=s[idx],d[idx]
 return X,Y,s,d
def score(e,b):
 return W['lbij']*np.log(b.clip(.3))+W['lov10']*np.log(e[:,[1,6]]+.02).sum(1)+W['free']*(e[:,2]+e[:,7])
def move(X,T):return X@T[:3,:3].T+T[:3,3]
def inverse(t):
 r=t[:3,:3].T
 return np.column_stack((r,-r@t[:3,3]))
def view(x):
 r=np.linalg.norm(x,axis=1)
 return cKDTree(x),r,x/r[:,None].clip(1e-9)
def blocked(x,t,v):
 tree,r,u=v;p=move(x,t);p=p[~np.isfinite(tree.query(p,distance_upper_bound=.1)[0])]
 if len(p)==0:return 0
 l=np.linalg.norm(p,axis=1);n=p/l[:,None].clip(1e-9)
 a,j=cKDTree(n).query(u,distance_upper_bound=np.sqrt(.00006));m=j<len(n)
 return int(np.sum(r[m]-l[j[m]]>.1))
def test(X,Y,vx,vy,t):
 return blocked(X,t,vy)<.02*len(Y) and blocked(Y,inverse(t),vx)<.02*len(X)
def select(X,Y,vx,vy,T,ic):
 order=np.argsort(-ic,kind='stable')
 for k,j in enumerate(order):
  if test(X,Y,vx,vy,T[j]):return j,k+1
 return order[0],0
def svc(p):
 z=read(p);X,Y,s,d=data(p);assert len(s)==z['n']
 T=z['T1'].astype(float);ok=z['ok1'];X=X.astype(float);Y=Y.astype(float)
 vx,vy=view(X),view(Y)
 ic=np.array([(np.linalg.norm(move(s,t)-d,axis=1)<.1).sum() for t in T])
 a=ic.argmax();j,k=select(X,Y,vx,vy,T,ic)
 L=z['native_pose'][-1].astype(float)
 return dict(id=p.stem,space=space(str(z['scene'])),e06=int(z['ok']),ic=int(ok[a]),svc=int(ok[j]),rank=k,first=a,winner=j,ties=int((ic==ic[a]).sum()),linepass=int(test(X,Y,vx,vy,L)),line=int(z['native_raw'][-1]),ref=int(z['native_refined'][-1]),found=int(z['native_found'][-1]))
if __name__=='__main__':
 fn=Path('svc.csv');done=set(r['id'] for r in csv.DictReader(fn.open())) if fn.exists() else set()
 with fn.open('a',newline='') as f:
  for p in paths():
   if p.stem not in done:guard();write(f,svc(p))
