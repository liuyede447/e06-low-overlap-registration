from common import *
import hashlib
root=D/'processed/scenefun3d_v4'
def authorized():
 rows=list(csv.DictReader(open('V4_labels.csv')))
 cases=[r for r in rows if float(r['rot'])>=175]
 ctrl=[r for r in rows if int(r['raw'])]
 allowed=set()
 for r in cases:
  c=min((v for v in ctrl if r['low']==v['low']),key=lambda v:(r['space']!=v['space'],abs(float(r['overlap'])-float(v['overlap'])),v['id']))
  ctrl.remove(c);allowed.update([r['id'],c['id']])
 assert len(allowed)==348
 return allowed
allowed=authorized()
def get(name):
 assert Path(name).name==name and Path(name).stem in allowed
 z=read(Path('../2026-12-12_scenefun3d-validation/results/pairs')/name)
 assert str(z['match_file'])==name
 q=read(root/'pairs'/name)
 assert np.array_equal(z['truth'],q['trans_gt']) and str(z['scene'])==str(q['scene'])
 x,y=[np.ascontiguousarray(q[k],dtype=np.float32) for k in ('kpts_src','kpts_dst')]
 h=hashlib.sha256()
 for v in [x,y]:h.update(str(v.shape).encode());h.update(v.tobytes())
 assert h.hexdigest()==str(q['rows_sha256'])
 P=[]
 for k in ('src','tgt'):
  p=Path(str(q[k]));assert p.parent.name==str(z['scene'])
  P.append(np.load(root/'fragments'/p.parent.name/p.name).astype('f'))
 if len(x)>5000:
  j=np.sort(np.random.default_rng(1000+int(Path(name).stem)).choice(len(x),5000,replace=False));x=x[j];y=y[j]
 assert len(x)==int(z['n'])
 return z,(*P,x,y)
