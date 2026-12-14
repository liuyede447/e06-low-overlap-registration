from common import *
folder=Path('../2026-12-12_scenefun3d-validation/results/pairs')
for name,base in [('V4',folder),('V2',V)]:
 with open(name+'_labels.csv','w',newline='') as file:
  for p in sorted(base.glob('*.npz')):
   guard()
   with np.load(p) as z:
    gt=z['truth'].astype(float);ok=z['native_found'];e=z['e'];b=z['bij'];y=z['ok1']
    assert len(ok)==6
    row=dict(id=p.stem,space=str(z['scene']) if name=='V4' else space(str(z['scene'])),low=int(str(z['dataset'])=='lo'),e06=int(z['ok']),overlap=float(z['overlap']) if name=='V4' else float(np.load(D/'processed/holdout_v2'/p.name)['overlap']),found=int(ok[5]),matches=int(z['n']))
    for stage in ('raw','refined'):
     t=z['native_pose' if stage=='raw' else 'native_refined_pose'].astype(float)
     cos=((t[:,:3,:3]*gt[:3,:3]).sum((1,2))-1)*.5
     err=np.linalg.norm(t[:,:3,3]-gt[:3,3],axis=1)
     label=(cos>=np.cos(np.deg2rad(15)))&(err<=.3)&ok
     assert np.array_equal(label,z['native_'+stage]),(p,stage)
     row[stage]=int(label[5]);row[stage+'alt']=int(label[:5].sum())
     if stage=='raw':
      row.update(det=float(np.linalg.det(t[5,:3,:3])),orth=float(np.max(np.abs(t[5,:3,:3].T@t[5,:3,:3]-np.eye(3)))),rot=float(np.degrees(np.arccos(cos[5].clip(-1,1)))),trans=float(err[5]),identity=int(np.allclose(t[5],np.eye(4))),inverse_ok=int((np.trace(t[5,:3,:3]@gt[:3,:3])>=1+2*np.cos(np.pi/12)) and np.linalg.norm(inverse(t[5])[:,3]-gt[:3,3])<=.3))
    for ix,cm in [(0,5),(1,10)]:
     a=e[:,[ix,ix+5]]
     row['mean'+str(cm)]=int(y[a.mean(1).argmax()])
     row['log'+str(cm)]=int(y[np.log(a+.02).sum(1).argmax()])
    row['support']=int(y[b.argmax()])
    row['pool']=int(y.any())
    assert score(e,b).argmax()==int(z['best'])
    write(file,row)

