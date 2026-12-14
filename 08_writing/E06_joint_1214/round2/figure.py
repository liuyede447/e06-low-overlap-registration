from pathlib import Path
import json,fitz
p=Path('../../paper_ivc/redraw')
exec((p/'draw.py').read_text('utf-8-sig').split('def end():')[0].replace("'figures/'","'paper/figures/'").replace("Path('editable').mkdir(exist_ok=True)",""))
d=lambda k:json.loads((p/'data'/(k+'.json')).read_bytes())
start('fig3_main',510,232)
keys=['turbo_IN','turbo_MAE','turbo_MSE','turbo_MAE_wide','sc2pcr','hypergct','line','regscorer_same_pool','hard','support','no_support','no_free']
names=['TurboReg · IN','TurboReg · MAE','TurboReg · MSE','TurboReg · wide','SC²-PCR','HyperGCT','line_fine','RegScorer','Hard threshold','Support only','No support','No conflict']
for i in range(12):
 y=34+16*i+(6 if i>6 else 0)
 txt(3,y,names[i],8,I,int(i==6))
for i,(title,data) in enumerate(zip(['a    V4  ·  721 pairs','b    V2  ·  640 pairs','c    KITTI  ·  1,968 pairs'],[d('v4')['low: frozen minus'],d('v2')['low_frozen_minus'],d('kit')['usual']['far']])):
 u=81+144*i
 x=lambda k:u+2.78*(k+8)
 txt(u,7,title,8.8,I,1)
 for k in [0,10,20,30,40]:
  line(x(k),25,x(k),221,M if k==0 else G,.65);txt(x(k),19,k,7.2,M,0,'m')
 for j,key in enumerate(keys):
  y=34+16*j+(6 if j>6 else 0)
  if key not in data and key+'_raw' not in data:txt(x(15),y,'—',8,M,0,'m');continue
  for variant in (['_raw','_refined'] if j<7 else ['']):
   v=data[key+variant];a,b=next(v[k] for k in v if k.startswith('ci95'));z=y+{'_raw':-3.3,'_refined':3.3,'':0}[variant];col={'_raw':M,'_refined':B,'':T}[variant]
   assert -8<=a<=b<=42,(key,a,b)
   line(x(a),z,x(b),z,col,1.15)
   for q in (a,b):line(x(q),z-1.6,x(q),z+1.6,col,.8)
   dot(x(v['delta_pp']),z,2.22,col,variant=='_raw')
line(3,140,506,140,G)
txt(3,228,'E06 minus comparator (pp)',8,I,1)
for x,l,col in [(185,'Raw',M),(275,'Densely refined',B),(411,'Same pool',T)]:
 dot(x,228,2.4,col,l=='Raw');txt(x+6,228,l,7.8,col,1)
c.save()
with fitz.open('paper/figures/fig3_main.pdf') as f:f[0].get_pixmap(dpi=120).save('Fig3.png')
