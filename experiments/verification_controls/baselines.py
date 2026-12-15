from common import *
def loo():
 for split,r in [('dev',F/'results/development/pairs'),('v1',F/'results/v1/pairs'),('v2',V)]:
  for p in sorted(r.glob('*.npz')):
   guard()
   z=read(p)
   if str(z['dataset']) not in ('dev_lo','lo'):continue
   v=split=='v2'
   e,b,y=[z[('' if v else 'main_')+k] for k in ['e','bij','ok1']]
   m=score(e,b).argmax()
   if v:assert m==z['best']
   out=dict(split=split,id=p.stem,space=space(str(z['scene'])),e06=int(y[m]),pool=int(y.any()),support=int(y[b.argmax()]))
   for ix,cm in [(0,5),(1,10)]:
    t=e[:,[ix,ix+5]]
    for name,vec in [('mean',t.mean(1)),('log',np.log(t+.02).sum(1))]:
     out[name+str(cm)]=int(y[vec.argmax()])
     out['tie'+name+str(cm)]=int((vec==vec.max()).sum()>1)
    out['joint'+str(cm)]=int(y[(W['lbij']*np.log(b.clip(.3))+W['lov10']*np.log(t+.02).sum(1)+W['free']*e[:,[2,7]].sum(1)).argmax()])
   if not v:
    for stage in [0,1]:
     for ix,name in [(3,'svc_fine'),(4,'line_fine')]:out[name+str(stage)]=int(z['ctl_ok'+str(stage)][ix])
    out['finepool']=int(z['fine72_ok'].any())
   else:
    for name,t,ok in [('pose',z['pose'][None],[z['ok']]),('raw',z['native_pose'],z['native_raw']),('ref',z['native_refined_pose'],z['native_refined'])]:
     gt=z['truth'].astype(float);r=t.astype(float)
     good=(((r[:,:3,:3]*gt[:3,:3]).sum((1,2))-1)*.5>=np.cos(np.deg2rad(15)))&(np.linalg.norm(r[:,:3,3]-gt[:3,3],axis=1)<=.3)
     if name!='pose':good &= z['native_found']
     assert np.array_equal(good,ok)
     out[name]=int(good[-1])
   yield out
for split in ['dev','v1','v2']:
 pass
files={k:open('base_'+k+'.csv','w',newline='') for k in ['dev','v1','v2']}
for r in loo():write(files[r['split']],r)
for f in files.values():f.close()
