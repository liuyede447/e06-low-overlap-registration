from common import *
def one(path):
 z=read(path);n=z['good'];mask=z['mask'];T=z['T'].astype(float);G=z['truth'].astype(float)
 rot=np.degrees(np.arccos(np.clip(((T[:,:3,:3]*G[:3,:3]).sum((1,2))-1)*.5,-1,1)))
 trans=np.linalg.norm(T[:,:3,3]-G[:3,3],axis=1)
 assert np.array_equal(n,(rot<=15)&(trans<=.3))
 b=z['b'];val=z['val'];x=z['fwd'];y=z['rev'];cost=np.maximum(x,y)
 base=int(z['original']);off=int(z['off'])
 effective=mask if mask.any() else np.ones_like(mask)
 eligible=effective&(b>=.3*b[effective].max())
 stage='empty' if not n.any() else 'rejected' if not (n&effective).any() else 'support' if not (n&eligible).any() else 'rank' if not n[base] else 'pass'
 r=dict(id=path.stem,group=str(z['group']),low=int(z['low']),space=str(z['space']),stage=stage,err=float(z['err']),diff=int(z['mismatch']),check=int(z['check']!=base),fallback=int(not mask.any()),n=int(n.sum()),base=base,base_fwd=x[base],base_rev=y[base],base_deg=rot[base],base_m=trans[base],no_gate=off,off_deg=rot[off],off_m=trans[off],min_true=float(cost[n].min()) if n.any() else None)
 if n.any():
  a=np.where(n,cost,np.inf).argmin()
  r.update(closest=int(a),true_fwd=x[a],true_rev=y[a],both=int((x[n]>=.02).all() and (y[n]>=.02).all()),fwd_kill=int((x[n]>=.02).all()),rev_kill=int((y[n]>=.02).all()),pass30=int((b[n]>=.3*b.max()).any()))
 else:
  r.update(closest=None,true_fwd=None,true_rev=None,both=None,fwd_kill=None,rev_kill=None,pass30=None)
 for k in ['original','off','oracle','weak','loose','relative','forward','reverse']:
  j=int(z[k]);r[k]=int(n[j]);r[k+'_175']=int(rot[j]>=175)
 return r
def report(run):
 rows=[one(p) for p in sorted(Path('halfturn_'+run).glob('*.npz'))]
 with open(run+'_halfturn.csv','w',newline='') as f:
  for r in rows:write(f,r)
 print(run,len(rows),max(r['err'] for r in rows),sum(r['check'] for r in rows),sum(r['diff'] for r in rows))
 for g in ['flip','control','other_lost']:
  gr=[r for r in rows if r['group']==g]
  if not gr:continue
  for band in [1,0,None]:
   q=[r for r in gr if band==None or r['low']==band]
   if not q:continue
   print(g,band,len(q),*(sum(r['stage']==k for r in q) for k in ['empty','rejected','support','rank','pass']))
   print(' '.join('%s:%s/%s'%(k,sum(r[k] for r in q),sum(r[k+'_175'] for r in q)) for k in ['original','off','oracle','weak','loose','relative','forward','reverse']))
  a=[r for r in gr if r['stage']=='rejected']
  if a:print('rejected',len(a),{k:sum(r[k] for r in a) for k in ['fwd_kill','rev_kill','both','pass30','off','oracle']},'min_true',np.percentile([r['min_true'] for r in a],[0,25,50,75,100]))
 return rows
if __name__=='__main__':report(sys.argv[1])
