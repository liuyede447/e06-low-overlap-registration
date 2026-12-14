from common import *
def direct(x,t,y):
 a=move(x,t);d=np.min(np.linalg.norm(a[:,None,:]-y[None,:,:],axis=2),axis=1)
 a=a[d>.1]
 if not len(a):return 0
 ra=np.linalg.norm(a,axis=1);ry=np.linalg.norm(y,axis=1)
 c=(y/ry[:,None])@(a/ra[:,None]).T
 return int(((np.max(c,1)>.99997)&(ry-ra[c.argmax(1)]>.1)).sum())
g=np.random.default_rng(1214)
for n in range(100):
 X=g.normal(size=(70,3))
 Y=np.vstack([X[:20],X[20:50]*1.9,X[50:]*.4,g.normal(size=(80,3))])
 t=np.eye(4);t[:3,3]=g.normal(size=3)*.002
 for a,b in [(X,Y),(Y,X)]:assert direct(a,t,b)==blocked(a,t,view(b))
for n in (49,50,51):
 y=np.column_stack((np.arange(n)*.05,np.zeros(n),np.full(n,2.)))
 x=y[:1]*.5
 assert blocked(x,np.eye(4),view(y))==1
 assert test(x,y,view(x),view(y),np.eye(4))==(n==51)
print('200 direct directional checks and three strict 2% boundary cases passed')
# Verify the post-hoc selector on ties and all-rejected cases.
t=np.array([np.eye(4)]*2);x=np.array([[0.,0.,1.]]);y=x*2
assert select(x,y,view(x),view(y),t,np.array([1,2]))==(1,0)
assert select(x,x,view(x),view(x),t,np.array([2,2]))==(0,1)
print('Fallback and stable ties passed')
for j,p in enumerate(paths()):
 z=read(p)
 for k in ['native_pose','native_refined_pose']:
  t=z[k][5].astype(float)
  assert np.max(np.abs(inverse(t)[:3,:3]@t[:3,:3]-np.eye(3)))<1e-4
  assert np.linalg.norm(move(move(np.array([[1.,0.,2.]]),t),inverse(t))-[1,0,2])<1e-4
print('1280 V2 inverse checks passed')
