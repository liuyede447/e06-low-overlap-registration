from pathlib import Path
exec(Path('verify_line.py').read_text('utf-8-sig').split("fn=Path('line_replay.csv')")[0])
# Fixed V2 diagnostic: all archived raw half-turns and one successful control per failure in
# same overlap band, preferring same space then closest overlap. No V4 inputs.
data_rows=list(csv.DictReader(open('V2_labels.csv')))
cases=[r for r in data_rows if float(r['rot'])>=175]
ctrl=[r for r in data_rows if int(r['raw'])]
pairs=[]
for r in cases:
 c0=min((v for v in ctrl if r['low']==v['low']),key=lambda v:(r['space']!=v['space'],abs(float(r['overlap'])-float(v['overlap'])),v['id']))
 ctrl.remove(c0);pairs.extend([(r,'flip'),(c0,'control')])
fn=Path('stress.csv');done=set(r['id'] for r in csv.DictReader(fn.open())) if fn.exists() else set()
cert=c.F.certify_viewpoint_origin
def hook(*a,**kw):
 global flag
 flag=cert(*a,**kw)
 return flag
c.F.certify_viewpoint_origin=hook
def stress(T,bij,svc,Us,Uq):
 global diag
 j,k=orig(T,bij,svc,Us,Uq);baseflag=flag
 try:
  c.F.certify_viewpoint_origin=lambda *a,**kw:(True,0.)
  _,k2=orig(T,bij,svc,Us,Uq)
 finally:c.F.certify_viewpoint_origin=hook
 m=svc if svc.any() else torch.ones_like(svc)
 e=m & (bij>=.3*bij[m].max())
 gt=torch.tensor(z['truth'],device='cuda',dtype=torch.float64)
 good=torch.tensor(c.good(T,gt),device='cuda')
 deg=np.degrees(np.arccos(np.clip(((T.cpu().numpy()[:,:3,:3]*z['truth'][:3,:3].astype(float)).sum((1,2))-1)*.5,-1,1)))
 diag=dict(cert=int(baseflag[0]),pool=int(good.any()),visible=int((good&m).any()),eligible=int((good&e).any()),fallback=int(not svc.any()),gate=int(good[j]),gate175=int(deg[j]>=175),orig=int(good[k]),orig175=int(deg[k]>=175),oriented=int(good[k2]),oriented175=int(deg[k2]>=175),changed=int(k2!=k))
 return j,k
ctl.select=stress
with torch.no_grad(),fn.open('a',newline='') as out:
 for i,(r,typ) in enumerate(pairs):
  if r['id'] in done:continue
  guard()
  p=V/(r['id']+'.npz');z=read(p)
  X,Y,s,d=[torch.from_numpy(q).cuda() for q in data(p)]
  w=line(ctl,s,d,X,Y).cpu().numpy()
  write(out,dict(id=r['id'],low=r['low'],group=typ,space=r['space'],err=np.abs(w-z['native_pose'][5]).max(),**diag))
  if i%30==0:print(i,flush=True)
