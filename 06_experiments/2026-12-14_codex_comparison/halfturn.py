from pathlib import Path
exec(Path('verify_line.py').read_text('utf-8-sig').split("fn=Path('line_replay.csv')")[0])
import svc_fast
run=sys.argv[1]
assert run in ('V2','V4')
exec(('def rate('+ (F/'src/svc_fast.py').read_text('utf-8-sig').split('def one_way(')[1].split('def both_ways')[0]).replace('sum(1) < eta2 * m','sum(1).double()/m'))
rows=list(csv.DictReader(open(run+'_labels.csv')))
cases=[r for r in rows if float(r['rot'])>=175]
ctrl=[r for r in rows if int(r['raw'])]
pairs=[]
for r in cases:
 c0=min((v for v in ctrl if r['low']==v['low']),key=lambda v:(r['space']!=v['space'],abs(float(r['overlap'])-float(v['overlap'])),v['id']))
 ctrl.remove(c0);pairs.extend([(r,'flip'),(c0,'control')])
if run=='V2':
 extra={r['id'] for r in csv.DictReader(open('line_replay.csv')) if r['pool']=='1' and r['after']=='0'}-{r['id'] for r in cases}
 pairs.extend((r,'other_lost') for r in rows if r['id'] in extra)
dest=Path('halfturn_'+run);dest.mkdir(exist_ok=True)
def inspect(T,b,m,U,Q):
 j,k=orig(T,b,m,U,Q)
 vx,vy=svc_fast.View(X),svc_fast.View(Y)
 n=max(1,60000//max(len(X),len(Y)))
 rates=lambda P,V,t:torch.cat([rate(P,V,h) for h in t.split(n)])
 a=rates(X,vy,T);rev=T.clone();rev[:,:3,:3]=T[:,:3,:3].transpose(1,2);rev[:,:3,3]=-(rev[:,:3,:3]@T[:,:3,3:]).squeeze(-1)
 h=rates(Y,vx,rev);w=torch.maximum(a,h)
 S,D1=c.surface_terms(ctl.f,T,U,Q,0)
 val=b*(1+ctl.f.cfg.lambda_F*D1+ctl.f.cfg.lambda_S*S)
 def winner(mask):
  if not mask.any():mask=torch.ones_like(mask)
  keep=mask & (b>=.3*b[mask].max())
  return int(val.masked_fill(~keep,-1).argmax())
 g=torch.tensor(z['truth'],device='cuda',dtype=torch.float64)
 good=torch.tensor(c.good(T,g),device='cuda')
 global record
 record=dict(T=T.cpu().numpy(),b=b.cpu().numpy(),val=val.cpu().numpy(),fwd=a.cpu().numpy(),rev=h.cpu().numpy(),mask=m.cpu().numpy(),good=good.cpu().numpy(),original=k,check=winner(m),mismatch=int((m!=(w<.02)).sum()),off=orig(T,b,torch.ones_like(m),U,Q)[1],weak=winner(w<.03),loose=winner(w<.05),relative=winner(w<w.min()+.02),forward=winner(a<.02),reverse=winner(h<.02),oracle=winner(m|good))
 return j,k
ctl.select=inspect
with torch.no_grad():
 for i,(r,typ) in enumerate(pairs):
  fn=dest/(r['id']+'.npz')
  if fn.exists():continue
  buf=(ctypes.c_ulonglong*8)();buf[0]=64
  ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf))
  if buf[2]<1050*1024**2:
   ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1));time.sleep(1)
  ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf))
  if buf[2]<800*1024**2:raise SystemExit('memory pause')
  if torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()<2300*1024**2:raise SystemExit('VRAM')
  if run=='V2':
   p=V/fn.name;z=read(p);inputs=data(p)
  else:
   from v4inputs import get
   z,inputs=get(fn.name)
  X,Y,s,d=[torch.from_numpy(q).cuda() for q in inputs]
  w=line(ctl,s,d,X,Y).cpu().numpy()
  np.savez(fn,group=typ,low=int(r['low']),space=r['space'],truth=z['truth'],err=float(np.abs(w-z['native_pose'][5]).max()),**record)
  if i%25==0:print(run,i,torch.cuda.max_memory_reserved()/2**20,flush=True)

