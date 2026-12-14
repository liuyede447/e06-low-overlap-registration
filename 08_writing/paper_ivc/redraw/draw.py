from pathlib import Path
import json,math,statistics as st,xml.etree.ElementTree as ET,fitz
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
for f,s in [('A',''),('B','bd')]:fm.registerFont(TTFont(f,'C:/Windows/Fonts/arial'+s+'.ttf'))
I,M,G,B,T,O,W='#172033','#465B70','#D7DFE7','#154DB4','#00736D','#A34A09','#FFFFFF'
read=lambda x:json.loads(Path('data/'+x+'.json').read_bytes())
Path('editable').mkdir(exist_ok=True)
book=fitz.open()
def start(name,w,h):
 global c,H,R,X,F
 H=h;F=name;c=Canvas('figures/'+F+'.pdf',pagesize=(w,h))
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
def end():
 c.save();ET.ElementTree(X).write('editable/'+F+'.drawio',encoding='utf-8')
 with fitz.open('figures/'+F+'.pdf') as doc:
  book.insert_pdf(doc);p=doc[0];p.get_pixmap(dpi=150).save('v%d.png'%len(book));p.get_pixmap(dpi=600).save('figures/'+F+'.png')
def forest(y,d,x,col,op=False):
 lo,hi=d.get('ci95_space',d.get('ci95'));m=d['delta_pp']
 line(x(lo),y,x(hi),y,col,1.25)
 for v in [lo,hi]:line(x(v),y-2,x(v),y+2,col,1)
 dot(x(m),y,2.65,col,op)
 return ('%+.2f'%m).replace('-','−'),('[%.2f, %.2f]'%(lo,hi)).replace('-','−')
v2=read('v2')['low_frozen_minus']
start('fig4_public',510,225)
x=lambda k:143+6.45*(k+8)
for a,t in [(4,'Comparator'),(98,'Output'),(195,'E06 minus comparator (pp)'),(416,'Gap'),(451,'95% CI')]:txt(a,8,t,8.5,I,1)
for k in [-5,0,5,10,15,20,25,30]:
 line(x(k),20,x(k),207,M if k==0 else G,.8);txt(x(k),216,k,8,M,0,'m')
line(3,18,507,18)
for i,(key,title) in enumerate(zip(['turbo_IN','turbo_MAE','turbo_MSE','sc2pcr','hypergct','line','regscorer'],['TurboReg · IN','TurboReg · MAE','TurboReg · MSE','SC²-PCR','HyperGCT','line_fine','RegScorer'])):
 y=27+i*28;txt(4,y+(6 if i<6 else 4),title,8.5,I,1)
 if i:line(3,y-8,507,y-8,G,.55)
 for j in range(2 if i<6 else 1):
  z=y+(12*j if i<6 else 4);col=(B if j else M) if i<6 else O
  txt(98,z,['Raw','Refined'][j] if i<6 else 'Same pool',7.7,col)
  m,ci=forest(z,v2[key+(['_raw','_refined'][j] if i<6 else '_same_pool')],x,col,i<6 and not j)
  txt(432,z,m,8,col,1,'r');txt(505,z,ci,8,I,0,'r')
end()
start('fig5_kitti',249,174)
rec=read('kit')['usual']['recall']
txt(2,8,'Success (%)',8.3,I,1)
for j,v in enumerate(['0–10 m','10–20 m','20–30 m']):txt(119+j*52,8,v,8.2,I,1,'m')
for i,(key,title) in enumerate(zip(['frozen','hard','no_support','turbo_MAE_refined','turbo_MAE_wide_refined','sc2pcr_refined','hypergct_refined'],['E06','Hard conflict test','No match support','TurboReg · MAE','TurboReg · wide','SC²-PCR','HyperGCT'])):
 y=26+i*21+(4 if i>=3 else 0);co=B if i==0 else T if i<3 else M
 if i in [0,3]:line(2,y-11,246,y-11)
 txt(2,y+2,title,8.2,co,int(i==0))
 for j in range(3):
  x=119+j*52;m=rec[key]['lc'+str(j)]
  txt(x,y-1,f'{m:.1f}',8.4,co,int(i==0),'m');box(x-20,y+5,40,2.8,G);box(x-20,y+5,.4*m,2.8,co)
end()
start('fig3_same_info',249,219)
txt(2,7,'Pool',8,I,1);txt(123,7,'E06 − hard (pp)',8,I,1,'m');txt(246,7,'Wins / losses',8,I,1,'r')
x=lambda k:77+(k+4)*6.55
for k in [-4,0,4,8,12]:
 txt(x(k),20,k,7.5,M,0,'m');[line(x(k),z-6,x(k),z+6,M if not k else G,.7) for z in range(35,191,31)]
for i,(title,d) in enumerate(zip(['Dev · fitted','Dev · LOSO','Dev · injected','V1','V2','V4'],[read('four')[k] for k in ['dev_insample_653','dev_loso_653','dev_injected_653','V1_natural_all_653']]+[v2['hard'],read('v4')['low: frozen minus']['hard']])):
 y=35+i*31;co=B if i==5 else M
 line(2,y-9,246,y-9);txt(2,y,title,8.3,I,1);m,ci=forest(y,d,x,co)
 txt(246,y,str(d.get('better',d.get('full_only')))+' / '+str(d.get('worse',d.get('hard_only'))),8.3,co,1,'r')
 txt(246,y+12,m+'   '+ci,7.8,co,0,'r');txt(2,y+12,'n = '+'653' if i<4 else 'n = '+str([640,721][i-4]),7.5,M)
end()

D=read('curves')
rules=[('support','Support',M),('hard','Hard test',O),('full','E06',B)]
start('fig2_kstar',510,223)
txt(3,7,'Correct selection (%)',8.6,I,1);txt(506,7,'True correspondences, k  (log scale)',8.4,M,0,'r')
for i,(key,title) in enumerate(zip(['dev_natural','V1_natural','dev_injected'],['a   Development','b   V1','c   Development · injected'])):
 d=D[key];u=26+i*168
 txt(u-21,24,title,9,I,1);txt(u+140,24,'n = '+str(d['pairs']),7.6,M,0,'r')
 x=lambda k:u+45*math.log10(k);y=lambda p:134-98*p
 for p in [0,.25,.5,.75,.9,1]:
  line(u,y(p),u+135,y(p),M if p==.9 else G,.65,p==.9)
  if i==0 or p==.9:txt(u-4,y(p),int(p*100),7.2,M,0,'r')
 for k in [1,10,100,1000]:
  line(x(k),36,x(k),134,G,.5);txt(x(k),144,k,7.4,M,0,'m')
 txt(u-20,161,'Rule',7.6,M,1);txt(u+64,161,'k*',7.6,M,1,'r');txt(u+139,161,'95% CI',7.6,M,1,'r');line(u-20,168,u+139,168)
 for j,(rule,name,col) in enumerate(rules):
  f=d[rule];poly([(x(k),y(1/(1+math.exp(-f['a']-f['b']*math.log1p(k))))) for k in [10**(m/40) for m in range(121)]],col,1.45,j==0)
  for a,b in zip([0,10,20,35,70,140],[10,20,35,70,140,1e9]):
   q=[r for r in d['rows'] if a<=r['k']<b]
   if len(q)>=10:dot(x(max(1,st.median(r['k'] for r in q))),y(st.mean(r[rule] for r in q)),1.5+.105*len(q)**.5,col,True)
  v=179+j*16;line(u-20,v,u-11,v,col,1.4,j==0);txt(u-8,v,name,8,col,1);txt(u+64,v,'%.1f'%f['k_star'],8.3,col,1,'r');txt(u+139,v,'[%.1f, %.1f]'%tuple(f['boot_95']),8,I,0,'r')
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

def room(cx,cy,s,col,other=None):
 def p(a,b,z):return cx+s*(a-b),cy+s*(.43*(a+b)-z)
 def path(q,ink=col,l=1):poly([p(*v) for v in q],ink,l)
 for j in range(0,41,4):
  ink=other if other and j>18 else col
  for t in range(0,41,3):
   dot(*p(j,t,0),.43,ink)
   if t<31:
    dot(*p(j,0,t),.46,other or col);dot(*p(0,j,t),.46,col)
 path([(0,40,30),(0,0,30),(0,0,0),(0,40,0),(0,40,30)])
 path([(0,40,0),(40,40,0),(40,0,0),(40,0,30),(0,0,30)],other or col)
 path([(0,0,0),(40,0,0)],other or col)
 path([(0,9,11),(0,29,11),(0,29,24),(0,9,24),(0,9,11)])
 path([(0,19,11),(0,19,24)])
 for a,b in [(12,8),(34,8),(34,20),(12,20)]:path([(a,b,0),(a,b,12)],other or col,1.2)
 path([(12,8,12),(34,8,12),(34,20,12),(12,20,12),(12,8,12)],other or col,1.4)
 return [p(0,29,24),p(34,8,12),p(12,20,0)]
def rays(u,y):
 for j,(tag,color) in enumerate([('Agreement',T),('Conflict',O),('Behind surface',M)]):
  a=y+j*24;line(u,a,u+87,a,G,1.4);dot(u,a,2.4,I);line(u+62,a-8,u+62,a+8,B,2)
  b=u+[62,35,81][j];line(u,a,b,a,color,1.1,True);dot(b,a,3.3,color)
  if j==1:
   for k in [-1,1]:line(b-2,a-k*2,b+2,a+k*2,W,.95)
  txt(u+92,a,tag,7.5,color,1)
def arrow(x,y):
 line(x,y,x+17,y,M,1);poly([(x+13,y-3),(x+17,y),(x+13,y+3)],M,1)
start('fig1_pipeline',510,199)
for x,t in [(4,'a   Match two fragments'),(196,'b   Check both views'),(381,'c   Select the best pose')]:txt(x,9,t,9.6,I,1)
a=room(38,57,.82,B);b=room(136,49,.82,T)
for h in [a,b]:
 poly(h+h[:1],O,1)
 for z in h:dot(*z,2.1,O)
for h,k in zip(a,b):poly([h,k],O,.8,True)
arrow(174,55);rays(201,32);arrow(354,55);room(442,51,1.14,B,T)
for x,t,col in [(38,'Source',B),(136,'Target',T),(267,'Origin to measured surface',M),(442,'Maximum score',B)]:txt(x,97,t,8.1,col,1,'m')
line(4,110,505,110)
for i,(title,num,action,note) in enumerate([('Generate','≤ 4,000','Three-point poses','2,000 pivot edges'),('Suppress','≤ 384','SE(3) suppression','8 sparse IRLS steps'),('Rank','≤ 72','Unique target votes','Support at T0'),('Refine','5 steps','Point-to-plane fit','All retained poses'),('Verify','1 pose','Overlap and conflict','T1 plus T0 support')]):
 x=5+i*102;txt(x,124,title,8.5,M,1);txt(x,145,num,14,B,1);txt(x,165,action,8.2,I,1);txt(x,180,note,7.8,M)
 if i<4:arrow(x+75,144)
end()
start('graphical_abstract',368,155)
txt(4,10,'Bidirectional verification',10,I,1);room(52,62,1.12,B,T);rays(110,37)
txt(299,10,'90% selection',9,I,1,'m');txt(299,24,'True matches, k*',8,M,0,'m')
for j,(r,n,col) in enumerate(rules):
 v=D['dev_injected'][r]['k_star'];y=42+j*24;txt(266,y,n,8,col,1);txt(361,y,f'{v:.1f}',8.5,col,1,'r');box(266,y+7,v*.7,3,col)
line(4,113,364,113)
txt(4,126,'Low-overlap point cloud registration',10,I,1)
txt(4,142,'Development pools with a reference pose injected  ·  653 pairs  ·  Logistic estimates',8,M)
end()
out=fitz.open();[out.insert_pdf(book,from_page=i,to_page=i) for i in [5,0,1,3,2,4,6]];out.save('figures.pdf',garbage=4,deflate=True)

