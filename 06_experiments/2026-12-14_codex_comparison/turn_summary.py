from stats import *
def n(q,k):return sum(int(r[k]) for r in q)
def med(q,k):return round(np.median([float(r[k]) for r in q])*100,2)
def table():
 a=read_csv('V2_reference')
 assert len(set(r['id'] for r in a))==len(a)==210
 a.sort(key=lambda r:r['id'])
 allbad=[r for r in a if r['stage']=='rejected' and r['low']=='1']
 assert len(allbad)==48
 assert all(float(r['err'])==0 and not int(r['check']) and not int(r['diff']) and not int(r['recheck_disagree']) for r in a)
 assert sum(int(r['original_175']) for r in a)==92
 print('actual candidates',sum(len(read(p)['b']) for p in Path('halfturn_V2').glob('*.npz')))
 for g,q in [('flip',[r for r in a if r['group']=='flip']),('ctrl',[r for r in a if r['group']=='control']),('rejected_flip',[r for r in a if r['group']=='flip' and r['stage']=='rejected']),('rejected_low',allbad),('empty_flip',[r for r in a if r['group']=='flip' and r['stage']=='empty'])]:
  print(g,len(q),'gt_rejected',n(q,'gt_reject'),'median_gt%',med(q,'gt_fwd'),med(q,'gt_rev'))
  print(' '.join(f"{k} {n(q,k)}/{n(q,k+'_175')}" for k in ['original','off','oracle','weak','loose','relative','forward','reverse']))
  if g.startswith('rejected'):
   print('failed dirs',n(q,'fwd_kill'),n(q,'rev_kill'),n(q,'both'),'recheck',n(q,'recheck_correct_reject'),'median',med(q,'true_fwd'),med(q,'true_rev'))
   print('GT passes / tried off / oracle',[(v,len(t),n(t,'off'),n(t,'oracle')) for v in '01' if (t:=[r for r in q if r['gt_reject']==v])])
   print('direction exclusive',[(v,len(t)) for v in ['01','10','11','00'] if (t:=[r for r in q if r['fwd_kill']+r['rev_kill']==v])])
 if Path('V2_delay.csv').exists():
  h=read_csv('V2_delay');print('delay',len(h),'max err',max(float(r['delta_pose']) for r in h),n(h,'label_diff'))
  for g,q in [('flip',[r for r in h if r['group']=='flip']),('ctrl',[r for r in h if r['group']=='control']),('rejected_flip',[r for r in h if r['group']=='flip' and r['stage']=='rejected']),('rejected_low',[r for r in h if r['stage']=='rejected' and r['low']=='1'])]:
   print(g,len(q),[(k,n(q,k)) for k in ('pre','post','off','before175','after175','pool','kept','fallback','still_ok_pass','changed')])
if __name__=='__main__':table()
