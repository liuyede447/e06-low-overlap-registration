from pathlib import Path
from v4inputs import get
s=Path('delay.py').read_text('utf-8-sig').split("fn=Path('V2_delay.csv')")[0]
s=s.replace("a=read(V/p.name)","a,inputs=get(p.name)").replace("X,Y,*_=data(V/p.name)","X,Y,*_=inputs").replace('T=refine(t,A.S[:1024],A.N[:1024],B,steps=5)','T=torch.cat([refine(u,A.S[:1024],A.N[:1024],B,steps=5) for u in t.split(6)])')
exec(s)
with torch.no_grad():
 p=Path('halfturn_V4/00202.npz')
 rec=replay(p)
 print(rec)
 with open('00202_six.csv','w',newline='') as f:write(f,rec)
