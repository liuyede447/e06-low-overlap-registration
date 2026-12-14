from common import *
for name,base in [('V4',Path('../2026-12-12_scenefun3d-validation/results/pairs')),('V2',V)]:
 with open(name+'_angles.csv','w',newline='') as f:
  for p in sorted(base.glob('*.npz')):
   with np.load(p) as z:
    G=z['truth'].astype(float)
    P=z['native_pose'].astype(float)
    rel=P[:,:3,:3]@G[:3,:3].T
    ang=np.degrees(np.arccos(((np.trace(rel,axis1=1,axis2=2)-1)*.5).clip(-1,1)))
    # Angle of the last pose against GT if it were interpreted in the reverse direction
    r=dict(id=p.stem,space=str(z['scene']) if name=='V4' else space(str(z['scene'])),low=int(str(z['dataset'])=='lo'))
    for j,n in enumerate(['IN','MAE','MSE','SC2','Hyper','line']):
     r[n]=int(z['native_found'][j] and ang[j]>=175)
    r['others_only']=int(z['native_raw'][:5].all() and not z['native_raw'][5])
    r['others_only175']=r['others_only']*r['line']
    r['others_only175post']=int(r['others_only175'] and z['native_refined'][5])
    r['post175']=int(z['native_found'][5] and np.trace(z['native_refined_pose'][5,:3,:3].astype(float)@G[:3,:3].T)<=1+2*np.cos(np.deg2rad(175)))
    write(f,r)
 a=list(csv.DictReader(open(name+'_angles.csv')))
 for l in '10':
  q=[r for r in a if r['low']==l]
  print(name,l,len(q),len(set(r['space'] for r in q if int(r['line']))),{k:sum(int(r[k]) for r in q) for k in q[0] if k not in ('id','low','space')})
