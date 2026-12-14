from pathlib import Path
source=Path('halfturn.py').read_text('utf-8-sig')
# Use the original one-way logic but retain the pre-threshold fractions to avoid a second pass.
changes="""
def both_ways(X,Y,vx,vy,T):
 global ab
 n=max(1,60000//max(len(X),len(Y)))
 rates=lambda P,V,t:torch.cat([rate(P,V,h) for h in t.split(n)])
 a=rates(X,vy,T);rev=T.clone();rev[:,:3,:3]=T[:,:3,:3].transpose(1,2);rev[:,:3,3]=-(rev[:,:3,:3]@T[:,:3,3:]).squeeze(-1)
 h=rates(Y,vx,rev);ab=(a,h)
 return torch.maximum(a,h)<.02
"""
s=source[:source.index('def inspect')]+changes+source[source.index('def inspect'):]
s=s[:s.index(' vx,vy=svc_fast.View')]+''' a,h=ab;w=torch.maximum(a,h)
'''+s[s.index(' S,D1='):]
s=s.replace("  if i%25", """  if float(np.abs(w-z['native_pose'][5]).max())>.001:print('recheck',r['id'],flush=True)
  if i%25""")
exec(s)
