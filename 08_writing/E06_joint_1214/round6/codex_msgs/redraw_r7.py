import os,hashlib,shutil
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
P=Path('codex_msgs/review_work');(P/'assets').mkdir(parents=True,exist_ok=True)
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

M='#535D69'; B='#124DAF';O='#A5440C';T=B
def end():c.save()
sources=json.loads(Path('../../paper_ivc/redraw/sources.json').read_bytes())
def read(key):
 path,sha=sources[key+'.json'];data=(E/path).read_bytes()
 assert hashlib.sha256(data).hexdigest()==sha,path
 return json.loads(data)
d=read
def case(i):
 z=np.load(E/'2026-12-12_false-consensus/results/splits'/(i+'.npz'))
 w=json.loads((E/'2026-12-10_candidate-funnel/results/freeze.json').read_bytes())['config']['weights']
 e,b=z['g0_evidence'].astype(float),z['g0_support'].astype(float)
 S=w['lbij']*np.log(b.clip(.3));L=w['lov10']*np.log(e[:,[1,6]]+.02).sum(1);C=w['free']*e[:,[2,7]].sum(1)
 a=S.argmax();h=(S+L+C).argmax()
 with (E/sources['pairs.csv'][0]).open(encoding='utf-8-sig') as fp:k=next(r['k'] for r in csv.DictReader(fp) if r['set']=='dev' and r['id']==i)
 return dict(a=a,h=h,k=k,ds=S[h]-S[a],do=L[h]-L[a],df=C[h]-C[a])
from matplotlib.colors import to_rgb
from reportlab.lib.utils import ImageReader
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
def mid(x,y,v,s=8,col=I,b=0):txt(x,y,v,s,col,b,'m')
def right(x,y,v,s=8,col=I,b=0):txt(x,y,v,s,col,b,'r')
def load(i,az,el):
 v=i=='13497';file=i+'.npz'
 d=np.load(Path('../../../04_data/processed')/('holdout_v2' if v else 'dev_fpfh')/file)
 s,t=[cloud(d[k],'predator_holdout' if v else 'predator/data/indoor') for k in ['src','tgt']]
 gt=d['trans_gt'];root=Path('../../../06_experiments')
 if v:
  z=np.load(root/'2026-12-11_registration-accept/results/v2/pairs'/file)
  poses=z['T1'][[z['bij'].argmax(),int(z['best'])]]
 else:
  r=case(i)
  z=np.load(root/'2026-12-12_false-consensus/results/splits'/file)
  poses=z['g0_refined'][[int(r[k]) for k in ['a','h']]]
 ang=np.degrees(np.arccos(np.clip(((poses[:,:3,:3]*gt[:3,:3]).sum((1,2))-1)/2,-1,1)))
 dist=np.linalg.norm(poses[:,:3,3]-gt[:3,3],axis=1)
 assert ((ang<=15)&(dist<=.3)).tolist()==([True,False] if i=='01211' else [False,True])
 a,e=np.radians([az,el]);ca,sa,ce,se=np.cos(a),np.sin(a),np.cos(e),np.sin(e)
 R=np.array([[ca,0,-sa],[sa*se,-ce,ca*se],[sa*ce,se,ca*ce]])
 src=[(s@u[:3,:3].T+u[:3,3])@R.T for u in [*poses,gt]]
 tgt=t@R.T
 return (i,src,tgt,ang,dist,s@R.T)
def render(pair,w,h,mode='all'):
 i,src,tgt,ang,dist,raw=pair
 if mode=='all':panels=[(s,tgt) for s in src]
 elif mode=='raw':panels=[(raw,None),(None,tgt)]
 else:panels=[(src[1],tgt)]
 allp=np.vstack([v for p in panels for v in p if v is not None])
 center=(allp.max(0)+allp.min(0))/2;scale=max(np.ptp(allp[:,0])/w,np.ptp(allp[:,1])/h)*1.045
 files=[]
 for j,p in enumerate(panels):
  pts=[];colors=[]
  for a,col in zip(p,['#df710c','#1657b3']):
   if a is None:continue
   pts.append(a);z=(a[:,2]-allp[:,2].min())/max(np.ptp(allp[:,2]),1e-6)
   colors.append(np.clip(np.array(to_rgb(col))[None,:]*(.75+.28*z[:,None])+z[:,None]**2*.35,0,1))
  q=(np.vstack(pts)-center)/scale;idx=np.argsort(-q[:,2]);f=Figure(figsize=(w/72,h/72),dpi=600);FigureCanvasAgg(f);ax=f.add_axes([0,0,1,1]);ax.axis('off')
  ax.set(xlim=(-w/2,w/2),ylim=(-h/2,h/2))
  r=np.clip(.6*np.sqrt(w*h/len(q)),.48,1.38)
  ax.scatter(q[idx,0],q[idx,1],s=r*r,c=np.vstack(colors)[idx],edgecolors='none',alpha=.88)
  path=P/'assets'/f'{i}_{mode}_{j}.png';f.savefig(path,dpi=600);f.clear();files.append(str(path))
 return files
def img(path,x,y,w,h):c.drawImage(path,x,H-y-h,w,h)
def legend(y):
 dot(421,y,2.6,'#df710c');txt(427,y,'Source',8,I,1);dot(468,y,2.6,B);txt(474,y,'Target',8,I,1)
assert round(100*float(np.load('../../../04_data/processed/holdout_v2/13497.npz')['overlap']),1)==16.6
assert read('v2')['n'][0]==640 and read('v4')['pairs'][0]==721 and read('kit')['usual']['far']['hypergct_refined']['n']==1968
assert hashlib.sha256((E/sources['pairs.csv'][0]).read_bytes()).hexdigest()==sources['pairs.csv'][1]
assert len(np.load(E/'2026-12-11_registration-accept/results/v2/pairs/13497.npz')['T1'])==72
v=load('13497',33,32);a=load('00002',-25,27);b=load('01211',42,33)
start('fig1_motivation',510,235)
txt(4,9,'a    One pool, two selections',10,I,1);txt(183,9,'V2   /   Pair 13497   /   16.6% overlap',8.4,M);legend(9)
for j,path in enumerate(render(v,160,99)):
 x=85+j*170;mid(x,28,['Support only','Full E06','Reference pose'][j],9,[O,B,I][j],1)
 img(path,x-80,36,160,99)
 if j<2:mid(x,146,f'{v[3][j]:.1f}°   /   {v[4][j]:.3f} m',9,O if not j else B,1)
 else:mid(x,146,'Ground truth',8,M)
line(4,157,505,157)
txt(4,169,'b    Paired outcomes',9.5,I,1);right(505,169,'640 low-overlap pairs   /   V2',8.4,M)
for x,l in [(207,'E06 wins'),(283,'E06 losses'),(377,'Gain (pp)'),(505,'95% cluster CI')]:right(x,187,l,8,M,1)
txt(4,187,'Comparator',8,M,1);line(4,194,505,194)
d=read('v2')['low_frozen_minus']
for j,k in enumerate(['support','hard']):
 m=d[k];y=205+19*j;co=B
 txt(4,y,['Support only','Hard threshold'][j],9,O,1)
 for x,l in zip([207,283,377,505],[m['better'],m['worse'],'%+.2f'%m['delta_pp'],'[%.2f, %.2f]'%tuple(m['ci95_space'])]):right(x,y,str(l).replace('-','−'),9,co,1)
end()

z=np.load('../../../06_experiments/2026-12-11_registration-accept/results/v2/pairs/13497.npz')
weights=json.load(open('../../../06_experiments/2026-12-10_candidate-funnel/results/freeze.json'))['config']['weights']
e=z['e'].astype(float);s=weights['lbij']*np.log(z['bij'].astype(float).clip(.3));o=weights['lov10']*np.log(e[:,[1,6]]+.02).sum(1);f=weights['free']*e[:,[2,7]].sum(1)
scores=s+o+f;assert scores.argmax()==8 and s.argmax()==0 and abs(scores[8]-z['score'])<.0001
print([(round(t.min(),2),round(t.max(),2),round(t[0],2),round(t[8],2)) for t in [s,o,f,scores,o+f]])
def arrow(x,y):
 line(x,y,x+14,y,M,1);poly([(x+10,y-3),(x+14,y),(x+10,y+3)],M,1)
start('fig1_pipeline',510,251)
txt(4,9,'a    From matches to a ranked pool',10,I,1);right(505,9,'V2   /   Pair 13497',8,M)
raw=render(v,58,52,'raw')
for j,p in enumerate(raw):img(p,3+59*j,24,58,52)
mid(32,83,'Source',8,O,1);mid(91,83,'Target',8,B,1)
for j,(u,l,h) in enumerate([('≤ 4,000','Three-point poses','2,000 pivot edges'),('≤ 384','SE(3) suppression','8 sparse IRLS steps'),('≤ 72','Support ranking','5 dense updates')]):
 x=173+95*j;arrow(x-53,52);mid(x,36,u,13,B,1);mid(x,55,l,8.1,I,1);mid(x,70,h,7.6,M)
arrow(408,52);img(render(v,77,55,'final')[0],427,21,77,55);mid(465,83,'Highest score',8,T,1)
line(4,98,505,98)
txt(4,112,'b    Bidirectional checks',9.5,I,1);txt(204,112,'c    Candidate scores before selection',9.5,I,1)
txt(4,129,'Sensor',7.5,M);mid(88,129,'Surface',7.5,B,1)
for j,(l,col) in enumerate([('Agreement',T),('Conflict',O),('Behind surface',M)]):
 y=146+25*j;line(14,y,116,y,G,1.1);line(88,y-10,88,y+10,B,2);dot(14,y,2.6,I)
 x=[88,55,107][j];line(16,y,x,y,col,1,True);dot(x,y,3.4,col)
 if j==1:
  for k in [-1,1]:line(x-2,y-2*k,x+2,y+2*k,W,1)
 txt(121,y,l,8,col,1)
txt(5,222,'Sparse support at T0',8,I,1);txt(5,237,'Overlap and conflict at T1',8,I,1)
for j,(name,u) in enumerate([('Support',s),('Overlap',o),('Conflict',f),('Total',scores)]):
 y=154+23*j
 if j==3:line(343,y-12,504,y-12)
 txt(343,y,name,8.2,I,int(j==3))
 for ix,x,co in [(0,448,O),(8,501,T)]:right(x,y,('%+.2f'%u[ix]).replace('-','−'),8.3,co,int(j==3))
right(448,133,'ID 0',8,O,1);right(501,133,'ID 8',8,T,1)
txt(204,131,'Total score',7.6,M)
lo=math.floor(min(scores)/10)*10
for k in [lo,lo/2,0]:
 y=154+64*k/lo;line(223,y,326,y,G);right(220,y,('%d'%k).replace('-','−'),7,M)
for j in [i for i in range(72) if i not in [0,8]]+[0,8]:
 x=225+99*j/71;y=154+64*scores[j]/lo;dot(x,y,2.8 if j in [0,8] else 1.55,O if j==0 else T if j==8 else '#7E92AC')
for j in [0,35,71]:mid(225+99*j/71,228,j,7.4,M)
mid(275,241,'Candidate ID',7.6,M)
end()
start('fig3_main',510,238)
keys=['turbo_IN','turbo_MAE','turbo_MSE','turbo_MAE_wide','sc2pcr','hypergct','line','regscorer_same_pool','hard','support','no_support','no_free']
names=['TurboReg · IN','TurboReg · MAE','TurboReg · MSE','TurboReg · wide','SC²-PCR','HyperGCT','line_fine','RegScorer','Hard threshold','Support only','No support','No conflict']
for i in range(12):
 y=34+16*i+(6 if i>=6 else 0)
 txt(3,y,names[i],8,O if i>=6 else M,int(i==6))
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
   v=data[key+variant];a,b=next(v[k] for k in v if k.startswith('ci95'));z=y+{'_raw':-3.3,'_refined':3.3,'':0}[variant];col=O if j>=6 else M
   assert -8<=a<=b<=42,(key,a,b)
   line(x(a),z,x(b),z,col,1.15)
   for q in (a,b):line(x(q),z-1.6,x(q),z+1.6,col,.8)
   dot(x(v['delta_pp']),z,2.22,col,variant=='_raw')
line(3,125,506,125,G)
txt(3,228,'E06 minus comparator (pp)',8,B,1)
for x,l,col in [(185,'Raw',M),(275,'Densely refined',M),(411,'Controls',O)]:
 dot(x,228,2.4,col,l=='Raw');txt(x+6,228,l,7.8,col,1)
end()
def frame(x,y,w,h,c0,l):
 poly([(x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)],c0,l)
def zoom(pair,x0,y0,w0,h0):
 i,src,t,_,_,_=pair
 v=np.vstack([*src,t]);sc=max(np.ptp(v[:,0])/116,np.ptp(v[:,1])/80)*1.045;center=(v.min(0)+v.max(0))/2
 out=[]
 for j,s0 in enumerate(src):
  q=(np.vstack([s0,t])-center)/sc;idx=np.argsort(-q[:,2])
  f=Figure(figsize=(116/72,48/72),dpi=600);FigureCanvasAgg(f);ax=f.add_axes([0,0,1,1]);ax.axis('off')
  ax.set(xlim=(x0-58,x0-58+w0),ylim=(40-y0-h0,40-y0))
  colors=np.array(['#d76407']*len(s0)+['#1759aa']*len(t))
  ax.scatter(q[idx,0],q[idx,1],s=1.55,c=colors[idx],edgecolors='none',alpha=.75)
  name=str(P/'assets'/f'{i}_zoom_{j}.png');f.savefig(name,dpi=600);f.clear();out.append(name)
 return out
start('fig5_cases',510,375)
txt(4,9,'Selected poses and reference',10,I,1);legend(9)
for j,(pair,x0,y0) in enumerate([(load('00002',32,47),54,37),(load('01211',38,44),38,32)]):
 i=pair[0];r=case(i)
 y=20+178*j;co=[T,O][j]
 line(4,y,505,y,G,.8)
 txt(4,y+12,['a    Rescued','b    Lost'][j],9.4,co,1)
 txt(92,y+12,'Pair '+i+'    /    '+r['k']+' true matches',8,M)
 right(364,y+12,'3× detail',8,M,1)
 small=zoom(pair,x0,y0,116/3,16)
 for m,p in enumerate(render(pair,116,80)):
  x=3+123*m
  img(p,x,y+22,116,80)
  frame(x+x0,y+22+y0,116/3,16,W,2.1);frame(x+x0,y+22+y0,116/3,16,I,.85)
  img(small[m],x,y+105,116,48);frame(x,y+105,116,48,G,.65)
  mid(x+58,y+161,['Support only','Full E06','Reference'][m],8.5,[O,B,I][m],1)
  if m<2:mid(x+58,y+171,f'{pair[3][m]:.1f}°   /   {pair[4][m]:.3f} m',8.2,[O,B][m],1)
  else:mid(x+58,y+171,'Ground truth',7.7,M)
 txt(380,y+12,'Weighted score change',8.6,I,1)
 vals=[float(r[k]) for k in ['ds','do','df']]
 for m,(name,n) in enumerate(zip(['Support','Overlap','Conflict','Net change'],vals+[sum(vals)])):
  yy=y+35+36*m;color=B if n>0 else O
  if m==3:line(380,yy-12,505,yy-12,G)
  txt(380,yy,name,8.4,I,int(m==3));right(505,yy,('%+.2f'%n).replace('-','−'),9,color,1)
  box(380,yy+9,125,4,'#EFF3F7');box(min(399,399+n*8.2),yy+9,abs(n)*8.2,4,color);line(399,yy+6,399,yy+16,M,.7)
end()

def whisk(y,lo,m,hi,c,op=False):
 line(lo,y,hi,y,c,1.1)
 for x in (lo,hi):line(x,y-1.9,x,y+1.9,c,.9)
 dot(m,y,2.75,c,op)
def sign(n):return ('%+.2f'%n).replace('-','−')
D=read('curves')
start('fig2_kstar',510,251)
rules=[('support','Support only',O),('hard','Hard threshold',O),('full','E06',B)]
txt(3,8,'Correct selection (%)',9,I,1)
for j,(_,l,col) in enumerate(rules):
 x=195+114*j;line(x,8,x+19,8,col,1.6,j==0);dot(x+9.5,8,2.55,col,True);txt(x+24,8,l,8.3,col,1)
for i,(key,title) in enumerate(zip(['dev_natural','V1_natural','dev_injected'],['a   Development','b   V1','c   Injected'])):
 d=D[key];u=25+i*168
 txt(u-21,30,title,9,I,1);right(u+139,30,'n = '+str(d['pairs']),7.8,M)
 x=lambda k:u+45*math.log10(k);y=lambda p:142-98*p
 box(u,y(1),135,9.8,'#EAF3F7')
 for p in [0,.5,.9,1]:
  line(u,y(p),u+135,y(p),M if p==.9 else G,.65,p==.9)
  if i==0 or p==.9:right(u-4,y(p),int(p*100),7.3,M)
 for k in [1,10,100,1000]:
  line(x(k),142,x(k),145,M,.7);mid(x(k),152,k,7.4,M)
 for j,(rule,name,col) in enumerate(rules):
  f=d[rule];poly([(x(k),y(1/(1+math.exp(-f['a']-f['b']*math.log1p(k))))) for k in [10**(m/40) for m in range(121)]],col,1.55,j==0)
  for a,b in zip([0,10,20,35,70,140],[10,20,35,70,140,1e9]):
   q=[r for r in d['rows'] if a<=r['k']<b]
   if len(q)>=10:dot(x(max(1,st.median(r['k'] for r in q))),y(st.mean(r[rule] for r in q)),1.5+.105*len(q)**.5,col,True)
  v=197+j*16;k=f['k_star'];l,h=f['boot_95']
  xx=lambda t:u-14+115*(t-20)/270
  whisk(v,xx(l),xx(k),xx(h),col,j==0)
  right(u+138,v,'%.1f'%k,8.6,col,1)
 for n in [50,150,250]:
  line(xx(n),236,xx(n),239,M,.7);mid(xx(n),245,n,7.3,M)
 line(xx(20),236,xx(290),236,G)
mid(255,166,'True correspondences, k  (log scale)',8,M,1)
line(4,175,505,175,G);txt(4,184,'k* and 95% CI',8,I,1);right(505,184,'True matches at 90% selection  (linear scale)',8,M)
end()


def forest(y,d,x,col,op=False):
 lo,hi=d.get('ci95_space',d.get('ci95'));m=d['delta_pp']
 line(x(lo),y,x(hi),y,col,1.25)
 for v in [lo,hi]:line(x(v),y-2,x(v),y+2,col,1)
 dot(x(m),y,2.65,col,op)
 return ('%+.2f'%m).replace('-','−'),('[%.2f, %.2f]'%(lo,hi)).replace('-','−')
v2=read('v2')['low_frozen_minus']
start('fig3_same_info',249,219)
txt(2,7,'Pool',8,I,1);txt(123,7,'E06 − hard (pp)',8,B,1,'m');txt(246,7,'Wins / losses',8,I,1,'r')
x=lambda k:77+(k+4)*6.55
for k in [-4,0,4,8,12]:
 txt(x(k),20,str(k).replace('-','−'),7.5,M,0,'m');[line(x(k),z-6,x(k),z+6,M if not k else G,.7) for z in range(35,191,31)]
for i,(title,d) in enumerate(zip(['Dev · fitted','Dev · LOSO','Dev · injected','V1','V2','V4'],[read('four')[k] for k in ['dev_insample_653','dev_loso_653','dev_injected_653','V1_natural_all_653']]+[v2['hard'],read('v4')['low: frozen minus']['hard']])):
 y=35+i*31;co=B
 line(2,y-9,246,y-9);txt(2,y,title,8.3,I,1);m,ci=forest(y,d,x,co)
 txt(246,y,str(d.get('better',d.get('full_only')))+' / '+str(d.get('worse',d.get('hard_only'))),8.3,co,1,'r')
 txt(246,y+12,m+'   '+ci,7.8,co,0,'r');txt(2,y+12,'n = '+'653' if i<4 else 'n = '+str([640,721][i-4]),7.5,M)
end()

start('fig6_failure_map',510,189)
vals=[v for k,v in read('dose')['A'].items() if k.startswith('dev ')]
keys='not_generated lost_at_nms384 lost_at_irls384 lost_at_nms72 lost_at_dense72 misselected'.split()
txt(3,8,'a   Registration success',9.5,I,1);txt(211,8,'b   Failed pairs by stage',9.5,I,1)
for a,t in [(4,'True k'),(49,'Pairs'),(84,'Within-bin rate')]:txt(a,33,t,8,M,1)
for j,t in enumerate(['Never|generated','NMS|384','Sparse|IRLS','NMS|72','Dense|refine','Wrong|winner']):
 for z,s in enumerate(t.split('|')):txt(236+49*j,24+z*10,s,7.8,M,1,'m')
for i,d in enumerate(vals+[dict((k,sum(v[k] for v in vals)) for k in keys+['success','pairs'])]):
 y=55+22*i+(5 if i==5 else 0);rate=d['success']/d['pairs'];assert sum(d[k] for k in keys)+d['success']==d['pairs']
 txt(4,y,['<10','10–19','20–34','35–69','≥70','All'][i],8.5,I,1);txt(68,y,d['pairs'],8,M,0,'r')
 box(84,y-3,77,6,'#EAF0F6');box(84,y-3,77*rate,6,T);txt(198,y,f'{rate:.1%}',8.3,T,1,'r')
 if i==5:line(3,y-14,506,y-14)
 for j,k in enumerate(keys):
  n=d[k];x=236+j*49
  if i<5:box(x-23,y-10,46,20,['#F6F8FA','#E3ECFA','#BDD4F4','#739FE1','#154DB4'][sum(n>=t for t in [1,5,10,20])])
  txt(x,y,n,8.6,W if n>=20 and i<5 else I if n else M,int(n>0),'m')
end()



# Graphical abstract. Only aggregate results for the four held-out scenes.
summary=json.loads((E/'2026-12-11_registration-accept/results/final/result.json').read_bytes())
v4=read('v4')
v=load('13497',33,32)
start('graphical_abstract',418,169)
txt(5,11,'Full-cloud evidence for low-overlap registration',12,I,1)
line(5,23,413,23,G,.8)
txt(5,35,'Same candidate pool',9,I,1)
right(195,35,'V2 · 13497',7.5,M)
for j,(label,col) in enumerate([('Support only',O),('Full E06',B)]):
 x=5+j*98
 img(str(P/'assets'/f'13497_all_{j}.png'),x,48,92,92*99/160)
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
mid(209,162,'3DLoMatch    The pre-specified comparison passed for FPFH and FCGF only.',7.7,M)
assert list(summary['verdict']['A'].values())==[True,True,False]
end()





