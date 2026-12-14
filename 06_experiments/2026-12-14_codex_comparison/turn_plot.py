from turn_summary import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import fitz
for name,path in [('r','arial'),('b','arialbd')]:pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+path+'.ttf'))
rows=read_csv('V2_reference');assert len(rows)==210
fl=[r for r in rows if r['group']=='flip'];ct=[r for r in rows if r['group']=='control']
lost=sorted([r for r in fl if r['stage']=='rejected'],key=lambda r:float(r['min_true']))
c=Canvas('halfturn.pdf',pagesize=(560,317));I='#192B40';G='#D8E1EB';T='#00746A';O='#B84C0E';B='#1F54A8';M='#4E6275'
def t(x,y,s,col=I,size=8,b=False,a=0):
 c.setFillColor(col);c.setFont('b' if b else 'r',size);[c.drawString,c.drawCentredString,c.drawRightString][a](x,317-y,str(s))
def bar(x,y,w,h,col):
 c.setFillColor(col);c.rect(x,317-y-h,w,h,fill=1,stroke=0)
def dot(x,y,r,col):
 c.setFillColor(col);c.circle(x,317-y,r,fill=1,stroke=0)
t(12,17,'V2   /   Near-half-turn failures of line_fine',I,12,True)
t(548,17,'Retrospective diagnostic',M,8,False,2)
t(12,36,'a    Last stage with a valid pose',I,9,True)
for x,l,m,col in [(12,'None in the pool',56,M),(270,'Removed by visibility',34,O),(455,'Still eligible',2,T)]:
 t(x,57,m,col,14,True);t(x+24,56,l,I,8)
bar(12,65,526*56/92,5,M);bar(12+526*56/92,65,526*34/92,5,O);bar(12+526*90/92,65,526*2/92,5,T)
t(12,92,'b    What changes when the gate is relaxed?',I,9,True)
t(310,92,'c    Does the reference also fail?',I,9,True)
for x,l,col in [(105,'Rescues',T),(180,'Other errors',M),(258,'Still ≥175°',O)]:t(x,111,l,col,7.7,True,1)
for i,(k,l) in enumerate([('original','2% gate'),('weak','3% gate'),('loose','5% gate'),('off','No gate')]):
 y=126+25*i;r=n(fl,k);h=n(fl,k+'_175');e=92-r-h
 t(12,y,l,I,8,True)
 for x,v,col in [(105,r,T),(180,e,M),(258,h,O)]:t(x,y,v,col,9,True,1)
 x=12
 for v,col in [(r,T),(e,M),(h,O)]:bar(x,y+5,v*2.98,4,col);x+=v*2.98
t(12,234,'Successes lost among 92 matched controls',I,8.5,True)
for j,(k,l) in enumerate([('original','2%'),('weak','3%'),('loose','5%'),('off','Off')]):
 t(13+j*70,252,l,M);t(35+j*70,252,92-n(ct,k),O,9,True)
f=lambda r:max(float(r['gt_fwd']),float(r['gt_rev']))*100
mx=int(max([f(r) for r in lost]+[100*float(r['min_true']) for r in lost])//5+1)*5
y=lambda a:235-113*a/mx
for v in range(0,mx+1,5):
 bar(333,y(v),207,.55,G);t(329,y(v)+3,str(v)+'%',M,7,False,2)
bar(333,y(2),207,.7,O);t(545,y(2)+3,'2%',O,7)
t(313,111,'Larger of the two blocked fractions',M)
for j,r in enumerate(lost):
 x=337+j*6;v=100*float(r['min_true']);u=f(r)
 bar(x,min(y(v),y(u)),.5,abs(y(v)-y(u)),G);dot(x,y(v),2.2,O);dot(x,y(u),1.95,B)
dot(318,250,2.3,O);t(324,253,'Least blocked valid pose',I,7.6);dot(452,250,2.3,B);t(458,253,'Reference pose',I,7.6)
t(312,270,f"Reference rejected in {n(lost,'gt_reject')} of {len(lost)} cases",B,8.6,True)
bar(12,280,536,.55,G);t(12,294,'Selected failures and controls are not a representative test set. Rescue and loss counts must not be combined into a recall gain.',M,8)
t(12,307,'Panel c includes only the 34 pairs for which the original gate removed every valid candidate. Pairs are ordered by the orange point.',M,8)
c.save()
with fitz.open('halfturn.pdf') as d:d[0].get_pixmap(dpi=145).save('halfturn.png')
