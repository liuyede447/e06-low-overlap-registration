import os,hashlib,shutil
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
P=Path('codex_msgs/r8_sync');(P/'assets').mkdir(parents=True,exist_ok=True)
E=Path('../../../06_experiments')
import numpy as np,pickle,csv,_codecs
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
class Reader(pickle.Unpickler):
 def find_class(self,m,k):
  return {('numpy.core.multiarray','_reconstruct'):np._core.multiarray._reconstruct,('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,('_codecs','encode'):_codecs.encode}[m,k]
def cloud(p,root):
 with open('../../../04_data/external/'+root+'/'+str(p),'rb') as f:
  for _ in range(4):a=Reader(f).load()
 return a[:,:3]
from pathlib import Path
import json,math,statistics as st,xml.etree.ElementTree as ET,fitz
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
for f,s in [('A',''),('B','bd')]:fm.registerFont(TTFont(f,'C:/Windows/Fonts/arial'+s+'.ttf'))
I,M,G,B,T,O,W='#172033','#465B70','#D7DFE7','#154DB4','#00736D','#A34A09','#FFFFFF'
read=lambda x:json.loads(Path('data/'+x+'.json').read_bytes())

book=fitz.open()
def start(name,w,h):
 global c,H,R,X,F
 H=h;F=name;c=Canvas(str(P/(F+'.pdf')),pagesize=(w,h))
 X=ET.Element('mxfile');R=ET.SubElement(ET.SubElement(ET.SubElement(X,'diagram',name=name,id=name),'mxGraphModel',page='0',grid='0'),'root')
 ET.SubElement(R,'mxCell',id='0');ET.SubElement(R,'mxCell',id='1',parent='0')
def cell(style,x,y,w,h,v='',edge=False):
 a=ET.SubElement(R,'mxCell',id=str(len(R)),parent='1',value=v,style=style,**{'edge' if edge else 'vertex':'1'})
 return ET.SubElement(a,'mxGeometry',**{'as':'geometry'},**({'relative':'1'} if edge else dict(zip(['x','y','width','height'],[str(i*3) for i in (x,y,w,h)]))))
def box(x,y,w,h,col,round=False):
 c.setFillColor(col);(c.ellipse(x,H-y-h,x+w,H-y,fill=1,stroke=0) if round else c.rect(x,H-y-h,w,h,fill=1,stroke=0))
 cell(('ellipse;' if round else '')+'strokeColor=none;fillColor='+col+';',x,y,w,h)
def dot(x,y,r,col,open=False):
 box(x-r,y-r,2*r,2*r,col,True)
 if open:dot(x,y,r-.95,W)
def txt(x,y,v,s=8,col=I,b=0,a='l'):
 f='B' if b else 'A';v=str(v);w=fm.stringWidth(v,f,s);x-=w*{'l':0,'m':.5,'r':1}[a]
 c.setFont(f,s);c.setFillColor(col);c.drawString(x,H-y-.34*s,v)
 cell(f'text;html=0;align=center;verticalAlign=middle;spacing=0;fontFamily=Arial;fontSize={s*3};fontStyle={b};fontColor={col};strokeColor=none;fillColor=none;',x-2,y-s*.7,w+4,s*1.4,v)
def poly(p,col=G,l=.65,d=False):
 c.setLineWidth(l);c.setStrokeColor(col);c.setDash([2,2] if d else []);u=c.beginPath();u.moveTo(p[0][0],H-p[0][1])
 for x,y in p[1:]:u.lineTo(x,H-y)
 c.drawPath(u)
 g=cell(f'edgeStyle=none;startArrow=none;endArrow=none;strokeColor={col};strokeWidth={3*l};dashed={int(d)};',0,0,0,0,edge=True)
 for (x,y),z in zip([p[0],p[-1]],['sourcePoint','targetPoint']):ET.SubElement(g,'mxPoint',x=str(x*3),y=str(y*3),**{'as':z})
 if len(p)>2:
  h=ET.SubElement(g,'Array',**{'as':'points'})
  for x,y in p[1:-1]:ET.SubElement(h,'mxPoint',x=str(x*3),y=str(y*3))
def line(x,y,u,v,*args):poly([(x,y),(u,v)],*args)

M='#535D69'; B='#124DAF';O='#A5440C'
def end():c.save()
sources=json.loads(Path('../../paper_ivc/redraw/sources.json').read_bytes())
def read(key):
 path,sha=sources[key+'.json'];data=(E/path).read_bytes()
 assert hashlib.sha256(data).hexdigest()==sha,path
 return json.loads(data)
d=read
def mid(x,y,v,s=8,col=I,b=0):txt(x,y,v,s,col,b,'m')
def right(x,y,v,s=8,col=I,b=0):txt(x,y,v,s,col,b,'r')
def img(path,x,y,w,h):c.drawImage(path,x,H-y-h,w,h)
start('fig3_main',510,238)
keys=['turbo_IN','turbo_MAE','turbo_MSE','turbo_MAE_wide','sc2pcr','hypergct','line','regscorer_same_pool','hard','support','no_support','no_free']
names=['TurboReg · IN','TurboReg · MAE','TurboReg · MSE','TurboReg · wide','SC²-PCR','HyperGCT','line_fine','RegScorer','Hard threshold','Support only','No support','No conflict']
for i in range(12):
 y=34+16*i+(6 if i>=6 else 0)
 txt(3,y,names[i],8,T if i==6 else O if i>6 else M,int(i==6))
for i,(title,data) in enumerate(zip(['a    V4  ·  721 pairs','b    V2  ·  640 pairs','c    KITTI  ·  1,968 pairs'],[read('v4')['low: frozen minus'],read('v2')['low_frozen_minus'],read('kit')['usual']['far']])):
 u=81+144*i
 x=lambda k:u+2.78*(k+8)
 txt(u,7,title,8.8,I,1)
 for k in [0,10,20,30,40]:
  line(x(k),25,x(k),221,M if k==0 else G,.65);txt(x(k),19,k,7.2,M,0,'m')
 for j,key in enumerate(keys):
  y=34+16*j+(6 if j>=6 else 0)
  if key not in data and key+'_raw' not in data:txt(x(15),y,'—',8,M,0,'m');continue
  for variant in (['_raw','_refined'] if j<7 else ['']):
   v=data[key+variant];a,b=next(v[k] for k in v if k.startswith('ci95'));z=y+{'_raw':-3.3,'_refined':3.3,'':0}[variant];col=T if j==6 else O if j>6 else M
   assert -8<=a<=b<=42,(key,a,b)
   line(x(a),z,x(b),z,col,1.15)
   for q in (a,b):line(x(q),z-1.6,x(q),z+1.6,col,.8)
   dot(x(v['delta_pp']),z,2.22,col,variant=='_raw')
line(3,125,506,125,G)
line(3,145,506,145,G)
txt(3,228,'E06 minus comparator (pp)',8,B,1)
for x,l,col in [(137,'Raw',M),(182,'Densely refined',M),(266,'line_fine (separate system)',T),(399,'Same-pool controls',O)]:
 dot(x,228,2.4,col,l=='Raw');txt(x+6,228,l,7.8,col,1)
end()
summary=json.loads((E/'2026-12-11_registration-accept/results/final/result.json').read_bytes())
v4=read('v4')
v=[None]*3+[[64.8,2.0],[2.274,0.077]]  # frozen V2 label values checked against prior PDF
start('graphical_abstract',418,169)
txt(5,6,'Full-cloud verification for low-overlap registration',10.6,I,1)
txt(5,17,'E06 refines all retained poses (up to 72), then ranks them by support, overlap and free-space conflict.',8,M)
line(5,23,413,23,G,.8)
txt(5,35,'Same candidate pool',9,I,1)
right(195,35,'V2 · 13497',7.5,M)
for j,(label,col) in enumerate([('Support only',O),('Full E06',B)]):
 x=5+j*98
 img(str(Path('codex_msgs/review_work/assets')/f'13497_all_{j}.png'),x,48,92,92*99/160)
 mid(x+46,114,label,8.2,col,1)
 mid(x+46,127,'%.1f°  /  %.3f m'%(v[3][j],v[4][j]),8.1,I)
txt(211,35,'V4   /   iPad LiDAR',9,I,1)
right(413,35,str(v4['pairs'][0])+' pairs',7.6,M)
for j,(k,label,col) in enumerate([('support','Support only',O),('frozen','E06',B)]):
 y=51+j*15;rate=v4['recall low/high'][k][0]
 txt(211,y,label,7.6,col,1);box(270,y-2.6,103,5.2,'#E8EDF3');box(270,y-2.6,1.03*rate,5.2,col);right(413,y,f'{rate:.2f}%',8.2,col,1)
line(211,78,413,78,G)
txt(211,90,'3DLoMatch   /   E06 recall',8.7,I,1)
right(413,90,'Held-out subset',7.4,M)
for j,(k,label) in enumerate([('fpfh','FPFH'),('fcgf','FCGF'),('predator','Predator')]):
 x=240+j*69;mid(x,106,label,8,M);mid(x,122,f"{summary[k]['recall_low']['frozen']:.2f}%",10.3,B,1)
line(5,137,413,137,G)
delta=v4['low: frozen minus']['support']
mid(209,149,'V4    E06 vs. support only    %+.2f pp    (95%% CI  %.2f to %.2f)'%(delta['delta_pp'],*delta['ci95']),8.4,B,1)
mid(209,162,"3DLoMatch    Criterion A' judged and passed on FPFH and FCGF; Predator descriptive.",7.7,M)
assert list(summary['verdict']['A'].values())==[True,True,False]
end()
