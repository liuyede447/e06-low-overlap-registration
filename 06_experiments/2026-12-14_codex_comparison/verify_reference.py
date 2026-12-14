from common import *
from v4inputs import get
import torch
torch.set_num_threads(1)
sys.path.insert(0,str(F/'src'))
from dense import Surface,refine
from method import normals
from svc_fast import View,both_ways
from stats import read_csv
with torch.no_grad(),open('gt_check.csv','w',newline='') as out:
 for run in ['V4','V2']:
  for r in read_csv(run+'_turn_contact'):
   guard()
   fn=r['id']+'.npz'
   if run=='V4':a,inputs=get(fn)
   else:a,inputs=read(V/fn),data(V/fn)
   x,y=[torch.from_numpy(v).cuda() for v in inputs[:2]]
   t=torch.tensor(np.stack([a['truth'],a['native_pose'][5]]),device='cuda',dtype=torch.float32)
   q=both_ways(x,y,View(x),View(y),t).cpu().numpy()
   write(out,dict(run=run,id=r['id'],gt_gpu_reject=int(not q[0]),gt_cpu_reject=int(r['gt_reject']),winner_gpu_reject=int(not q[1]),winner_cpu_reject=int(max(float(r['recheck_fwd']),float(r['recheck_rev']))>=.02)))
   if run=='V4' and r['id']=='00202':
    gen=torch.Generator().manual_seed(int(r['id']))
    A,B=(Surface(u,normals,n_max=4096,gen=gen) for u in (x,y))
    z=read(Path('halfturn_V4')/fn)
    for p,j in [(a['native_pose'],5),(z['T'],int(z['original'])),(a['native_pose'][5:6],0)]:
     h=refine(torch.from_numpy(p).cuda(),A.S[:1024],A.N[:1024],B,steps=5)[j]
     print(len(p),float(abs(h.cpu().numpy()-a['native_refined_pose'][5]).max()),flush=True)
