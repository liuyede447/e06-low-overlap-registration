from stats import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'Arial','pdf.fonttype':42,'text.color':'#193043','font.size':9})
fig=plt.figure(figsize=(9.2,5.55))
t=fig.text
t(.02,.955,'Visibility rejection on V2',weight='bold',fontsize=14)
t(.98,.955,'Two illustrative cases   /   Same view within each row',ha='right')
for j,l in enumerate(['Selected with gate','Selected without gate','Reference']):
 t(.226+j*.306,.89,l,ha='center',weight='bold',fontsize=11)
for ii,i in enumerate(['07219','10807']):
 z=read(Path('halfturn_V2')/(i+'.npz'));r=next(r for r in read_csv('V2_turn_contact') if r['id']==i)
 X,Y,*_=data(V/(i+'.npz'));T=[z['T'][int(r[k])] for k in ('base','no_gate')]+[z['truth']]
 assert r['closest']==r['no_gate']
 def proj(q):return np.column_stack([q[:,0]-.55*q[:,2],-q[:,1]+.4*q[:,2]])
 u=proj(Y);a=[proj(move(X,v)) for v in T];p=np.vstack([u,*a]);mid=(p.max(0)+p.min(0))/2
 w=max(np.ptp(p,axis=0)*[1,1.84])*.515
 y=.61-.375*ii
 t(.014,y+.12,i,weight='bold');t(.014,y-.035,'Blocked',size=8);t(.014,y-.071,'Contact',size=8)
 for j,b in enumerate(a):
  x=.226+j*.306
  ax=fig.add_axes([x-.143,y,.286,.257]);ax.axis('off');ax.set_aspect('equal');ax.set_xlim(mid[0]-w,mid[0]+w);ax.set_ylim(mid[1]-w/1.84,mid[1]+w/1.84)
  for q,col in [(u,'#2059aa'),(b,'#da690e')]:ax.scatter(*q.T,color=col,alpha=.62,s=.78,lw=0,rasterized=True)
  k=['base','true','gt'][j];v=max(float(r[k+'_fwd']),float(r[k+'_rev']))
  t(x,y-.035,f"{v:.2%}   /   "+('Rejected' if v>=.02 else 'Pass'),color='#a94b07' if v>=.02 else '#00756a',ha='center',weight='bold')
  t(x,y-.071,'%.1f%%'%(100*float(r[['winner','offpose','reference'][j]+'_contact'])),ha='center')
  if j<2:
   h=['base','off'][j];t(x,y-.107,f"{float(r[h+'_deg']):.1f}°    /    {float(r[h+'_m']):.3f} m",ha='center',weight='bold')
t(.014,.128,'Error',size=8);t(.014,.503,'Error',size=8)
t(.015,.062,'Orange source, blue target. Blocked share is the larger of two directions. The gate requires both fractions below 2%.',size=8.5)
t(.015,.026,'Contact is the mean fraction within 10 cm of the other cloud in both directions, with no normal filter. It is a diagnostic only.',size=8.5)
fig.savefig('case_panel.pdf',dpi=500);fig.savefig('case_panel.png',dpi=110)
