from turn_summary import *
import fitz
a=Path('turn_plot.py').read_text('utf-8-sig').replace("V2_reference","V4_turn_contact").replace("len(rows)==210","len(rows)==348").replace("'halfturn.","'v4turn.").replace("V2   /","V4   /").replace("56,M","61,M").replace("34,O","110,O").replace("2,T)]","3,T)]").replace("526*56/92","526*61/174").replace("526*34/92","526*110/174").replace("526*90/92","526*171/174").replace("526*2/92","526*3/174").replace("e=92-r-h","e=174-r-h").replace("v*2.98","v*1.575").replace("among 92","among 174").replace("92-n","174-n").replace("337+j*6","335+j*1.84").replace("y(v),2.2","y(v),1.22").replace("y(u),1.95","y(u),1.12").replace("the 34 pairs","the 110 pairs")
exec(a.replace('t(x+24,57','t(x+29,57'))
doc=fitz.open()
for f in ['v4turn','halfturn','case_panel']:
 with fitz.open(f+'.pdf') as d:doc.insert_pdf(d)
doc.save('turn_figures.pdf',deflate=True,garbage=4)
with open('turn_comparison.csv','w',newline='') as file:
 for name in ['V2','V4']:
  raw=read_csv(name+'_turn_contact');post=read_csv(name+'_delay')
  assert set(r['id'] for r in raw)==set(r['id'] for r in post)
  assert not n(raw,'diff') and not n(raw,'check') and not n(post,'label_diff') and max(float(r['err']) for r in raw)==0
  for group in ['flip','control']:
   for low in ['1','0','all']:
    for data,base,fields in [(raw,'original',['weak','loose','relative','off','forward','reverse','oracle']),(post,'pre',['post','off'])]:
     q=[r for r in data if (low=='all' or r['low']==low) and r['group']==group]
     for key in fields:
      rec=dict(run=name,group=group,low=low,base=base,method=key,n=len(q),base_ok=n(q,base),ok=n(q,key),rescued=sum(int(r[key])>int(r[base]) for r in q),lost=sum(int(r[key])<int(r[base]) for r in q))
      write(file,rec)
      if key=='post':print(rec)

