from common import *
import torch
torch.set_num_threads(1)
sys.path.insert(0,str(F/'src'))
from dense import Surface,refine
from svc_fast import View,both_ways
from method import normals
from analyze_turn import one
def replay(p):
 z=read(p);row=one(p);a=read(V/p.name)
 X,Y,*_=data(V/p.name)
 X,Y=[torch.from_numpy(q).cuda() for q in (X,Y)]
 gen=torch.Generator().manual_seed(int(p.stem))
 A,B=(Surface(q,normals,n_max=4096,gen=gen) for q in [X,Y])
 t=torch.from_numpy(z['T']).cuda()
 T=refine(t,A.S[:1024],A.N[:1024],B,steps=5)
 mv=both_ways(X,Y,View(X),View(Y),T).cpu().numpy()
 b=z['b'];val=z['val']
 def winner(m):
  if not m.any():m=np.ones_like(m)
  return np.where(m&(b>=.3*b[m].max()),val,-1).argmax()
 raw=int(z['original']);post=winner(mv)
 G=z['truth'].astype(float);out=T.cpu().numpy().astype(float)
 ang=np.degrees(np.arccos(np.clip(((out[:,:3,:3]*G[:3,:3]).sum((1,2))-1)*.5,-1,1)))
 ok=(ang<=15)&(np.linalg.norm(out[:,:3,3]-G[:3,3],axis=1)<=.30)
 return dict(id=p.stem,group=row['group'],stage=row['stage'],low=row['low'],space=row['space'],pre=int(ok[raw]),post=int(ok[post]),off=int(ok[int(z['off'])]),before175=int(ang[raw]>=175),after175=int(ang[post]>=175),delta_pose=np.max(abs(out[raw]-a['native_refined_pose'][5])),label_diff=int(bool(ok[raw])!=bool(a['native_refined'][5])),changed=int(raw!=post),orig_correct_now_pass=int((z['good']&mv).any()),pool=int(ok.any()),kept=int((ok&mv).any()),fallback=int(not mv.any()),still_ok_pass=int((z['good']&ok&mv).any()))
fn=Path('V2_delay.csv');done=set(r['id'] for r in csv.DictReader(fn.open())) if fn.exists() else set()
with torch.no_grad(),fn.open('a',newline='') as file:
 for i,p in enumerate(sorted(Path('halfturn_V2').glob('*.npz'))):
  if p.stem in done:continue
  buf=(ctypes.c_ulonglong*8)();buf[0]=64
  ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf))
  if buf[2]<1050*1024**2:
   ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1));time.sleep(1)
  guard()
  if torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()<2000*1024**2:raise SystemExit('VRAM')
  write(file,replay(p))
  if i%50==0:print(i,torch.cuda.max_memory_reserved()/2**20,flush=True)
