# Round10e: redraw_r10.py with a distinct RegScorer marker (fig3), one k* header (fig2) and a bottom margin (fig3).
# Run with python -B redraw_r10e.py
from pathlib import Path
import os,hashlib,math,io,json,shutil,subprocess,re
import fitz
from reportlab.lib.utils import ImageReader
os.chdir(Path(__file__).resolve().parents[1])
P=Path('codex_msgs/r10e_figs')
P.mkdir(exist_ok=True)
paper=Path('../round10/paper')
out=paper/'figures'
old=paper/'figures_agy_backup'
if not old.exists():shutil.copytree(out,old)
assert len(list(old.glob('*.pdf')))==8
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(old/'fig3_same_info.pdf').startswith('40d44f51dc83')
E=Path('../../../06_experiments')
palette=dict(E06='#124DAF',correspondence_based='#535D69',same_pool_controls='#A5440C',other_systems='#303844',ink='#172033',grid='#CFD9E3',paper='#FFFFFF',source='#D76407',target='#1759AA')
(P/'paper-palette.yaml').write_text(json.dumps(palette,indent=2),encoding='utf8')
B,M,O,N,I,G,W,SRC,TGT=palette.values()
T=B
def frozen(name):
 return fitz.open(old/(name+'.pdf'))[0]
def assets(name):
 p=frozen(name)
 return [ImageReader(io.BytesIO(p.parent.extract_image(i['xref'])['image'])) for i in p.get_image_info(xrefs=True)]
def start(name,w,h):
 global c,H
 H=h
 c=Canvas(str(P/(name+'.pdf')),pagesize=(w,h),initialFontName='A',initialFontSize=8,invariant=1)
 c.setTitle(name)
def txt(x,y,v,s=8,col=I,b=0,a='l'):
 f='B' if b else 'A'
 v=str(v)
 m=re.match(r'^([abcd]) +(.+)',v)
 if m:v='('+m[1]+')  '+m[2];s=9.1
 w=fm.stringWidth(v,f,s);x-=w*{'l':0,'m':.5,'r':1}[a]
 assert x>=0 and x+w<=510,(x,v)
 c.setFont(f,s);c.setFillColor(col);c.drawString(x,H-y-.34*s,v)
def end():c.save()
def diamond(x,y,r,col,op=False):
 c.setLineWidth(.95);c.setStrokeColor(col);c.setFillColor(W if op else col);c.setDash([])
 t=c.beginPath();t.moveTo(x-r,H-y);t.lineTo(x,H-y+r);t.lineTo(x+r,H-y);t.lineTo(x,H-y-r);t.close();c.drawPath(t,fill=1)
RS='#0B7A75'
def square(x,y,r,col):box(x-r,y-r,2*r,2*r,col)
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
for f,s in [('A',''),('B','bd')]:fm.registerFont(TTFont(f,'C:/Windows/Fonts/arial'+s+'.ttf'))
def box(x,y,w,h,col,round=False):
 c.setFillColor(col);(c.ellipse(x,H-y-h,x+w,H-y,fill=1,stroke=0) if round else c.rect(x,H-y-h,w,h,fill=1,stroke=0))
def dot(x,y,r,col,open=False):
 box(x-r,y-r,2*r,2*r,col,True)
 if open:dot(x,y,r-.95,W)
def poly(p,col=G,l=.65,d=False):
 c.setLineWidth(l);c.setStrokeColor(col);c.setDash([6,2.5] if d==2 else [2,2] if d else []);u=c.beginPath();u.moveTo(p[0][0],H-p[0][1])
 for x,y in p[1:]:u.lineTo(x,H-y)
 c.drawPath(u)
def line(x,y,u,v,*args):poly([(x,y),(u,v)],*args)
sources=json.loads(Path('../../paper_ivc/redraw/sources.json').read_bytes())
def read(key):
 path,sha=sources[key+'.json'];data=(E/path).read_bytes()
 assert hashlib.sha256(data).hexdigest()==sha,path
 return json.loads(data)
def mid(x,y,v,s=8,col=I,b=0):txt(x,y,v,s,col,b,'m')
def right(x,y,v,s=8,col=I,b=0):txt(x,y,v,s,col,b,'r')
def img(path,x,y,w,h):c.drawImage(path,x,H-y-h,w,h)
def legend(y):
 dot(421,y,2.6,SRC);txt(427,y,'Source',8,I,1);dot(468,y,2.6,TGT);txt(474,y,'Target',8,I,1)
# Copy original display values and camera-matched bitmaps. No raw clouds or fitting.
v2error=[None]*3+[[64.8,2.0],[2.274,.077]]
start('fig1_motivation',510,235)
txt(4,9,'a   V2 / Pair 13497 / 16.6% overlap',9,I,1);legend(9)
for j,path in enumerate(assets('fig1_motivation')):
 x=85+j*170;mid(x,28,['Support only','E06','Reference pose'][j],9,[O,B,I][j],1)
 img(path,x-80,36,160,99)
 if j<2:mid(x,146,f'{v2error[3][j]:.1f}°   /   {v2error[4][j]:.3f} m',9,O if not j else B,1)
 else:mid(x,146,'Ground truth',8,M)
line(4,157,505,157)
txt(4,169,'b    Paired outcomes',9.5,I,1);right(505,169,'640 low-overlap pairs   /   V2',8.4,M)
for x,l in [(207,'E06 wins'),(283,'E06 losses'),(377,'Gain (pp)'),(505,'95% cluster CI')]:right(x,187,l,8,M,1)
txt(4,187,'Comparator',8,M,1);line(4,194,505,194)
d=read('v2')['low_frozen_minus']
for j,k in enumerate(['support','hard']):
 m=d[k];y=205+19*j;co=B
 txt(4,y,['Support only','Same-pool hard threshold'][j],9,O,1)
 for x,l in zip([207,283,377,505],[m['better'],m['worse'],'%+.2f'%m['delta_pp'],'[%.2f, %.2f]'%tuple(m['ci95_space'])]):right(x,y,str(l).replace('-','−'),9,co,1)
end()

s,o,f,scores=[{0:l,8:r} for l,r in [(7.29,6.88),(-6.96,-3.12),(-16.71,-.21),(-16.38,3.55)]]
photos=assets('fig1_pipeline')
def arrow(x,y):
 line(x,y,x+14,y,M,1);poly([(x+10,y-3),(x+14,y),(x+10,y+3)],M,1)
start('fig1_pipeline',510,251)
txt(4,9,'a    From matches to a ranked pool',10,I,1);right(505,9,'V2   /   Pair 13497',8,M)
raw=photos[:2]
for j,p in enumerate(raw):img(p,3+59*j,24,58,52)
mid(32,83,'Source',8,SRC,1);mid(91,83,'Target',8,TGT,1)
for j,(u,l,h) in enumerate([('≤ 4,000','Three-point poses','2,000 pivot edges'),('≤ 384','SE(3) suppression','8 sparse IRLS steps'),('≤ 72','Support ranking','5 point-to-plane steps')]):
 x=173+95*j;arrow(x-53,52);mid(x,36,u,13,B,1);mid(x,55,l,8.1,I,1);mid(x,70,h,7.6,M)
arrow(408,52);img(photos[2],427,21,77,55);mid(465,83,'Highest score',8,T,1)
line(4,98,505,98)
txt(4,112,'b    Bidirectional visibility',9.5,I,1);txt(204,112,'c    Scores for 72 refined candidates',9.5,I,1)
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
lo=-40
for k in [lo,lo/2,0]:
 y=154+64*k/lo;line(223,y,326,y,G);right(220,y,('%d'%k).replace('-','−'),7,M)

pts=frozen('fig1_pipeline').get_drawings()[30:]
assert len(pts)==72
for j,t in enumerate(pts):
 r=t['rect'];x=(r.x0+r.x1)/2;y=(r.y0+r.y1)/2
 if j==70:diamond(x,y,3,O)
 else:dot(x,y,2.85 if j==71 else 1.55,B if j==71 else '#8292A4')
for j in [0,35,71]:mid(225+99*j/71,228,j,7.4,M)
mid(275,241,'Candidate ID',7.6,M)
end()
def main_panel(alt):
 start('fig3_main_alt_3dlomatch' if alt else 'fig3_main',510,248 if alt else 244)
 names=['TurboReg · IN','TurboReg · MAE','TurboReg · MSE','TurboReg · wide','SC²-PCR','HyperGCT','line_fine','RegScorer','Same-pool hard threshold','Support only','No support','No conflict']
 keys=['turbo_IN','turbo_MAE','turbo_MSE','turbo_MAE_wide','sc2pcr','hypergct','line','regscorer_same_pool','hard','support','no_support','no_free']
 step=13.1 if alt else 14.65
 def ypos(j):return 34+j*step+(4 if j>=6 else 0)+(4 if j>=7 else 0)
 def ink(j):return M if j<6 else N if j==6 else RS if j==7 else O
 box(3,ypos(6)-step*.55,503,step*1.1,'#EFF2F5')
 for j,name in enumerate(names):
  txt(5,ypos(j),name,7.2 if j==8 else 8,ink(j),int(j in (6,8)))
 for i,(title,data) in enumerate(zip(['a   V4 · 721 pairs','b   V2 · 640 pairs','c   KITTI · 1,968 pairs'],[read('v4')['low: frozen minus'],read('v2')['low_frozen_minus'],read('kit')['usual']['far']])):
  u=106+134*i
  x=lambda k:u+2.58*(k+8)
  txt(u,8,title,9,I,1)
  for k in [0,10,20,30,40]:
   line(x(k),25,x(k),ypos(11)+6,M if k==0 else G,.65);mid(x(k),19,k,7.2,M)
  for j,key in enumerate(keys):
   y=ypos(j)
   if key not in data and key+'_raw' not in data:mid(x(15),y,'—',8,M);continue
   for variant in (['_raw','_refined'] if j<7 else ['']):
    v=data[key+variant];a,b=next(v[k] for k in v if k.startswith('ci95'));z=y+{'_raw':-3,'_refined':3,'':0}[variant];col=ink(j)
    line(x(a),z,x(b),z,col,1.1)
    for q in (a,b):line(x(q),z-1.6,x(q),z+1.6,col,.75)
    square(x(v['delta_pp']),z,2.1,col) if j==7 else (diamond if j==6 else dot)(x(v['delta_pp']),z,2.1,col,variant=='_raw')
 y=ypos(11)+13
 line(3,y-4,506,y-4)
 txt(4,y+3,'E06 minus comparator (pp)',8,B,1)
 txt(132,y+3,'Correspondence-based',7.5,M,1)
 diamond(230,y+3,2.1,N);txt(236,y+3,'line_fine (separate system)',7.5,N,1)
 txt(350,y+3,'Same-pool controls',7.5,O,1)
 square(434,y+3,2.1,RS);txt(440,y+3,'RegScorer',7.5,RS,1)
 dot(7,y+14,2.2,M,True);txt(13,y+14,'Raw',7.4,M)
 dot(42,y+14,2.2,M);txt(48,y+14,'Densely refined',7.4,M)
 txt(132,y+14,'RegScorer and the controls below it use the same refined pool. Bars show 95% CIs.',7.4,M)
 if alt:
  line(3,221,506,221)
  txt(4,230,'d   3DLoMatch · four held-out scenes',9,I,1)
  txt(4,242,'Range across correspondence-based baselines (pp)',7.5,M)
  for j,(label,l,h) in enumerate([('FPFH',20.11,23.43),('FCGF',14.25,18.56)]):
   v=229+j*12;txt(216,v,label,8,I,1);line(260,v,385,v,G,1)
   line(260+5*l,v,260+5*h,v,B,3)
   right(500,v,f'+{l:.2f} to +{h:.2f} pp',8,B,1)
 end()
main_panel(False)
main_panel(True)
def frame(x,y,w,h,c0,l):
 poly([(x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)],c0,l)
start('fig5_cases',510,375)
txt(4,9,'Development pairs    /    Selected poses and reference',10,I,1);legend(9)
photos=assets('fig5_cases')
for j,(pair,x0,y0) in enumerate([(('00002',None,None,[100.,3.1],[1.912,.042]),54,37),(('01211',None,None,[5.4,16.6],[.266,1.158]),38,32)]):
 i=pair[0];r={'k':['59','70'][j]}
 y=20+178*j;co=[T,O][j]
 line(4,y,505,y,G,.8)
 txt(4,y+12,['a    Rescued','b    Lost'][j],9.4,co,1)
 txt(92,y+12,'Pair '+i+'    /    '+r['k']+' true matches',8,M)
 right(364,y+12,'3× detail',8,M,1)
 small=photos[j*6+1:j*6+6:2]
 for m,p in enumerate(photos[j*6:j*6+6:2]):
  x=3+123*m
  img(p,x,y+22,116,80)
  frame(x+x0,y+22+y0,116/3,16,W,2.1);frame(x+x0,y+22+y0,116/3,16,I,.85)
  img(small[m],x,y+105,116,48);frame(x,y+105,116,48,G,.65)
  mid(x+58,y+161,['Support only','E06','Reference'][m],8.5,[O,B,I][m],1)
  if m<2:mid(x+58,y+171,f'{pair[3][m]:.1f}°   /   {pair[4][m]:.3f} m',8.2,[O,B][m],1)
  else:mid(x+58,y+171,'Ground truth',7.7,M)
 txt(380,y+12,'Weighted score change',8.6,I,1)
 vals=[[-1.43,4.41,9.57,12.56],[-.92,1.23,-.02,.29]][j]
 for m,(name,n) in enumerate(zip(['Support','Overlap','Conflict','Net change'],vals)):
  yy=y+35+36*m;color=B if n>0 else O
  if m==3:line(380,yy-12,505,yy-12,G)
  txt(380,yy,name,8.4,I,int(m==3));right(505,yy,('%+.2f'%n).replace('-','−'),9,color,1)
  box(380,yy+9,125,4,'#EFF3F7');box(min(399,399+n*8.2),yy+9,abs(n)*8.2,4,color);line(399,yy+6,399,yy+16,M,.7)
end()

def whisk(y,lo,m,hi,c,op=False):
 line(lo,y,hi,y,c,1.1)
 for x in (lo,hi):line(x,y-1.9,x,y+1.9,c,.9)
 (diamond if c==B else dot)(m,y,2.6,c,op)
def sign(n):return ('%+.2f'%n).replace('-','−')
D=read('curves')
paths=frozen('fig2_kstar').get_drawings()
indices=[i for i,t in enumerate(paths) if len(t['items'])==120]
assert len(indices)==9
start('fig2_kstar',510,251)
rules=[('support','Support only',O),('hard','Same-pool hard threshold',O),('full','E06',B)]
txt(3,8,'In-pool selection accuracy (%)',9,I,1)
for j,(_,l,col) in enumerate(rules):
 x=[166,273,447][j];line(x,8,x+19,8,col,1.6,[1,0,2][j]);(diamond if j==2 else dot)(x+9.5,8,2.55,col,j==0);txt(x+24,8,l,8.3,col,1)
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
  f=d[rule]
  ix=indices[3*i+j]
  path=paths[ix]['items']
  poly([path[0][1]]+[p[2] for p in path],col,1.55,[1,0,2][j])
  for n in range(ix+1,len(paths),2):
   if paths[n]['items'][0][0]!='c':break
   r=paths[n]['rect'];dot((r.x0+r.x1)/2,(r.y0+r.y1)/2,r.width/2,col,True)
  v=197+j*16;k=f['k_star'];l,h=f['boot_95']
  xx=lambda t:u-14+115*(t-20)/270
  whisk(v,xx(l),xx(k),xx(h),col,j==0)
  right(u+138,v,'%.1f'%k,8.6,col,1)
 for n in [50,150,250]:
  line(xx(n),236,xx(n),239,M,.7);mid(xx(n),245,n,7.3,M)
 line(xx(20),236,xx(290),236,G)
mid(255,166,'True correspondences, k  (log scale)',8,M,1)
line(4,175,505,175,G);txt(4,184,'True matches k* at 90% selection, with 95% CIs (linear scale)',8,I,1)
end()


def forest(y,d,x,col,op=False):
 lo,hi=d.get('ci95_space',d.get('ci95'));m=d['delta_pp']
 line(x(lo),y,x(hi),y,col,1.25)
 for v in [lo,hi]:line(x(v),y-2,x(v),y+2,col,1)
 dot(x(m),y,2.65,col,op)
 return ('%+.2f'%m).replace('-','−'),('[%.2f, %.2f]'%(lo,hi)).replace('-','−')
v2=read('v2')['low_frozen_minus']
start('fig3_same_info',249,219)
txt(2,7,'Pool',8,I,1);txt(109,7,'E06 − same-pool hard threshold (pp)',8,B,1,'m');txt(246,7,'Wins / losses',8,I,1,'r')
x=lambda k:77+(k+4)*6.55
for k in [-4,0,4,8,12]:
 txt(x(k),20,str(k).replace('-','−'),7.5,M,0,'m');[line(x(k),z-6,x(k),z+6,M if not k else G,.7) for z in range(35,191,31)]
for i,(title,d) in enumerate(zip(['Dev · fitted','Dev · LOSO','Dev · injected','V1','V2','V4'],[read('four')[k] for k in ['dev_insample_653','dev_loso_653','dev_injected_653','V1_natural_all_653']]+[v2['hard'],read('v4')['low: frozen minus']['hard']])):
 y=35+i*31;co=B
 line(2,y-9,246,y-9);txt(2,y,title,8.3,I,1);m,ci=forest(y,d,x,co)
 txt(246,y,str(d.get('better',d.get('full_only')))+' / '+str(d.get('worse',d.get('hard_only'))),8.3,co,1,'r')
 txt(246,y+12,m+'   '+ci,7.8,I,0,'r');txt(2,y+12,'n = '+'653' if i<4 else 'n = '+str([640,721][i-4]),7.5,M)
end()

start('fig6_failure_map',510,189)
vals=[v for k,v in read('dose')['A'].items() if k.startswith('dev ')]
keys='not_generated lost_at_nms384 lost_at_irls384 lost_at_nms72 lost_at_dense72 misselected'.split()
txt(3,8,'a   Registration success',9.5,I,1);txt(211,8,'b   Failed pairs by stage',9.5,I,1)
for a,t in [(4,'True k'),(49,'Pairs'),(84,'Within-bin rate')]:txt(a,33,t,8,M,1)
for j,t in enumerate(['Never|generated','NMS|384','Sparse|IRLS','NMS|72','Dense|refine','Wrong|winner']):
 for z,s in enumerate(t.split('|')):txt(236+49*j,24+z*10,s,7.8,M,1,'m')
for i,d in enumerate(vals+[dict(zip(keys+['pairs'],[71,26,11,8,2,27,653]))]):
 y=55+22*i+(5 if i==5 else 0);rate=[.056,.091,.345,.748,.982,.778][i]
 txt(4,y,['<10','10–19','20–34','35–69','≥70','All'][i],8.5,I,1);txt(68,y,d['pairs'],8,M,0,'r')
 box(84,y-3,77,6,'#EAF0F6');box(84,y-3,77*rate,6,T);txt(198,y,f'{rate:.1%}',8.3,T,1,'r')
 if i==5:line(3,y-14,506,y-14)
 for j,k in enumerate(keys):
  n=d[k];x=236+j*49
  if i<5:box(x-23,y-10,46,20,['#F6F8FA','#E3ECFA','#BDD4F4','#739FE1',B][sum(n>=t for t in [1,5,10,20])])
  txt(x,y,n,8.6,W if n>=20 and i<5 else I if n else M,int(n>0),'m')
end()



# Graphical abstract. Only aggregate results for the four held-out scenes.
summary=json.loads((E/'2026-12-11_registration-accept/results/final/result.json').read_bytes())
v4=read('v4')
for suffix,term in [('', 'Full-cloud'),('_fullscan','Full-scan')]:
 start('graphical_abstract'+suffix,418,169)
 txt(5,7,term+' verification for low-overlap registration',10.4,I,1)
 txt(5,18,'E06 batch-refines up to 72 poses and ranks them by support, overlap and graded free-space conflict.',8,M)
 line(5,24,413,24,G)
 photos=assets('graphical_abstract')
 txt(5,35,'Same candidate pool',9,I,1)
 right(195,35,'V2 · 13497',7.5,M)
 for j,(label,col) in enumerate([('Support only',O),('E06',B)]):
  x=5+j*98
  img(photos[j],x,48,92,92*99/160)
  mid(x+46,114,label,8.2,col,1)
  mid(x+46,127,'%.1f°  /  %.3f m'%(v2error[3][j],v2error[4][j]),8.1,I)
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
 mid(209,161,'3DLoMatch    Criterion A′ judged and passed on FPFH and FCGF; Predator descriptive.',7.7,M)
 end()

# Publication checks and copies. Keep the first-generation backups intact.
from collections import Counter
from PIL import Image
def numbers(p):
 return Counter(re.findall(r'[+−]?\d+(?:\.\d+)?',p.get_text()))
audit={}
for path in sorted(P.glob('*.pdf')):
 name=path.stem
 page=fitz.open(path)[0]
 fonts=subprocess.check_output(['pdffonts',str(path)],stderr=subprocess.DEVNULL).decode()
 assert len(fonts.splitlines())>=3 and all(re.search(r'\byes\s+yes\s+yes\s+\d+',l) for l in fonts.splitlines()[2:]),fonts
 recursive=page.get_fonts(full=True)
 assert recursive and all(page.parent.extract_font(t[0])[-1] for t in recursive)
 plain=subprocess.check_output(['pdftotext','-enc','UTF-8',str(path),'-'],stderr=subprocess.DEVNULL).decode('utf8')
 assert not re.search(r'continuous|causal|mechanism|outperforms all|visits|match-based|representative',plain,re.I)
 if name.startswith('graphical'):assert 'A′' in plain
 if name=='fig3_same_info':assert 'E06 − same-pool hard threshold (pp)' in plain
 before=old/path.name
 if before.exists():
  origin=frozen(name)
  assert page.rect==origin.rect or (name=='fig3_main' and page.rect.width==origin.rect.width)
  assert not numbers(origin)-numbers(page)
  assert [q['digest'] for q in origin.get_image_info(hashes=True)]==[q['digest'] for q in page.get_image_info(hashes=True)]
 dpi=[]
 for q in page.get_image_info():
  r=fitz.Rect(q['bbox']);dpi.extend([q['width']*72/r.width,q['height']*72/r.height])
 assert not dpi or min(dpi)>=500
 spans=[t for block in page.get_text('dict',flags=0)['blocks'] for l in block.get('lines',[]) for t in l['spans']]
 minimum=min(t['size'] for t in spans)
 assert minimum>=6 and all(page.rect.contains(fitz.Rect(t['bbox'])) for t in spans),name
 pix=page.get_pixmap(matrix=fitz.Matrix(4,4))
 pix.save(P/(name+'.png'))
 audit[name]=dict(old=sha(before) if before.exists() else '新增',new=sha(path),size=list(page.rect)[2:],pdffonts=fonts,embedded=[t[3] for t in recursive],dpi=min(dpi) if dpi else None,minimum=minimum)
 if name.startswith('graphical'):
  png=P/(name+'.png')
  assert pix.width>=1328
  audit[name]['png']=[pix.width,pix.height,sha(png)]
assert len(audit)==10
(P/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf8')
for name in audit:
 for ext in (['.pdf','.png'] if name.startswith('graphical') else ['.pdf']):
  f=P/(name+ext)
  shutil.copyfile(f,out/f.name)
  assert sha(out/f.name)==sha(f)
print('Round10e validated and copied',len(audit),'PDF + 2 PNG')
