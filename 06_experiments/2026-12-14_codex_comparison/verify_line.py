from common import *
import torch
torch.set_num_threads(1)
R=Path('../2026-12-11_registration-accept/scripts')
sys.path[:0]=[str(F/'scripts'),str(F/'src')]
import collect as c
from method import support,Residuals
from svc_fast import both_ways
# Reuse the exact hooks. Skip construction of unrelated TurboReg binary.
ctor=(F/'scripts/collect.py').read_text('utf-8-sig')
scope=vars(c).copy()
exec('class Ctl:\n'+ctor.split('class Controls:')[1].split('def run_pair')[0].replace('self.turbo = B.TurboRegOfficialOrTorch(max_N=7000, metric_str="MSE", **tk)','pass').replace('assert self.turbo.using_cpp, "the official C++ TurboReg is required"','pass'),scope)
ctl=scope['Ctl']()
exec('def line('+ (R/'v2.py').read_text('utf-8-sig').split('def line(')[1].split('def rules')[0])
orig=ctl.select
def capture(T,bij,svc,Us,Uq):
 j,k=orig(T,bij,svc,Us,Uq)
 global info
 info=(T.cpu().numpy(),bij.cpu().numpy(),svc.cpu().numpy(),j,k)
 return j,k
ctl.select=capture
fn=Path('line_replay.csv');done=set(r['id'] for r in csv.DictReader(fn.open())) if fn.exists() else set()
with torch.no_grad(),fn.open('a',newline='') as file:
 for i,p in enumerate(paths()):
  if p.stem in done:continue
  if i%10==0:
   buf=(ctypes.c_ulonglong*8)();buf[0]=64
   ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf))
   if buf[2]<850*1024**2:
    ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1));time.sleep(1)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf))
    if buf[2]<800*1024**2:raise SystemExit('memory pause')
   if torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()<2.2*1024**3:raise SystemExit('VRAM')
  X,Y,s,d=[torch.from_numpy(q).cuda() for q in data(p)]
  w=line(ctl,s,d,X,Y).cpu().numpy()
  T,b,m,j,k=info
  assert np.allclose(w,T[k]) and (m[k] or not m.any())
  z=read(p);gt=z['truth'].astype(float)
  y=(((T[:,:3,:3]*gt[:3,:3]).sum((1,2))-1)*.5>=np.cos(np.deg2rad(15)))&(np.linalg.norm(T[:,:3,3]-gt[:3,3],axis=1)<=.3)
  write(file,dict(id=p.stem,space=space(str(z['scene'])),e06=int(z['ok']),orig=int(z['native_raw'][-1]),replay=int(y[k]),pool=int(y.any()),passpool=int((y&m).any()),fallback=int(not m.any()),after=int(y[m].any() if m.any() else y.any()),bij=int(y[b.argmax()]),gate=int(y[j]),err=float(np.abs(w-z['native_pose'][-1]).max()),n=len(T)))
  if i%50==0:print(i,torch.cuda.max_memory_reserved()/2**20,flush=True)
