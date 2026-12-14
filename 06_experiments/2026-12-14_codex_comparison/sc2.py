from common import *
import torch
torch.set_num_threads(1)
base=Path('../../05_code/third_party/SC2-PCR').resolve()
sys.path.insert(0,str(base))
# the official module also imports a module named common
import importlib.util
spec=importlib.util.spec_from_file_location('sc2_common',base/'common.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
sys.modules['common']=mod
import SC2_PCR as official
cfg=json.loads((base/'config_json/config_3DMatch.json').read_bytes())
net=official.Matcher(**{k:cfg[k] for k in 'inlier_threshold num_node use_mutual d_thre num_iterations ratio nms_radius max_points k1 k2'.split()})
original=official.rigid_transform_3d
def capture(*a,**kw):
 t=original(*a,**kw)
 if not saved:saved.append(t.detach().cpu().numpy())
 return t
official.rigid_transform_3d=capture
out=Path('sc2_200');out.mkdir(exist_ok=True)
@torch.no_grad()
def generate(p):
 global saved
 saved=[]
 X,Y,s,d=data(p)
 if len(s)<200:raise ValueError(len(s))
 net.ratio=200.01/len(s)
 a,b=[torch.from_numpy(q).cuda()[None] for q in (s,d)]
 net.SC2_PCR(a,b)
 t=saved[0].reshape(-1,4,4)
 assert len(t)==200 and np.isfinite(t).all()
 ic=np.concatenate([((a@v[:,:3,:3].transpose(1,2)+v[:,None,:3,3]-b).norm(dim=-1)<.1).sum(1).cpu().numpy() for v in torch.as_tensor(t,device='cuda').split(50)])
 np.savez(out/p.name,T=t,ic=ic)
for j,p in enumerate(paths()):
 if (out/p.name).exists():continue
 buf=(ctypes.c_ulonglong*8)();buf[0]=64
 ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf))
 if buf[2]<860*1024**2:
  print("trimming own process",ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1)),flush=True)
  time.sleep(1)
  ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf))
  if buf[2]<820*1024**2:raise SystemExit('memory pause')
 if torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()<2200*2**20:raise SystemExit('VRAM')
 generate(p)
 if j%50==0:print(j,torch.cuda.max_memory_reserved()/2**20,flush=True)
 if j>=int(sys.argv[1])-1:break


