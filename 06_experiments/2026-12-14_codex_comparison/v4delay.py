from pathlib import Path
from v4inputs import get
s=Path('delay.py').read_text('utf-8-sig')
s=s.replace("a=read(V/p.name)","a,inputs=get(p.name)").replace("X,Y,*_=data(V/p.name)","X,Y,*_=inputs").replace("halfturn_V2","halfturn_V4").replace("V2_delay.csv","V4_delay.csv")
s=s.replace("  write(file,replay(p))","  write(file,replay(p))\n  if torch.cuda.memory_reserved()>3200*1024**2:torch.cuda.empty_cache()")
exec(s)
