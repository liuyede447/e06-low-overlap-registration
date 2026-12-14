from stats import *
import itertools
def count(q,k):return sum(int(r[k]) for r in q)
def table(n,spec):
 q=read_csv(n); assert len(q)==640
 for a,b in spec:
  t=versus(q,a,b)
  print(f"|{n}|{a}|{b}|{t['a_ok']}|{t['b_ok']}|{t['wins']}/{t['losses']}|{t['delta']:+.2f} [{t['lo']:.2f}, {t['hi']:.2f}]|{t['min_loo']} … {t['max_loo']}|")
def extra():
 q=read_csv('line_replay');assert len(q)==640
 print('LINE',[(k,count(q,k)) for k in ['pool','after','fallback','bij','gate','replay','orig']])
 print('failure partition',640-count(q,'pool'),count(q,'pool')-count(q,'after'),count(q,'after')-count(q,'replay'))
 print('max error',max(float(r['err']) for r in q))
 assert all(r['orig']==r['replay'] for r in q)
 z={r['id']:r for r in read_csv('svc')}
 print('pass mismatch',sum(r['fallback']==z[r['id']]['linepass'] for r in q))
 for fn in ['sensitivity','contact']:
  if not Path(fn+'.csv').exists():continue
  a=read_csv(fn);print(fn,len(a),max(float(r['maxdiff']) for r in a),[(k,count(a,k)) for k in a[0] if 'switch_' in k])
 if Path('stress.csv').exists():
  a=read_csv('stress');print('stress',len(a))
  for group in ['flip','control']:
   for l in ['1','0']:
    v=[r for r in a if r['group']==group and r['low']==l]
    if v:print(group,l,len(v),max(float(r['err']) for r in v),[(k,count(v,k)) for k in ['cert','pool','visible','eligible','fallback','gate','gate175','orig','orig175','oriented','oriented175','changed']])
if __name__=='__main__':
 for n in ['rank200','svc']:table(n,[('svc','ic'),('e06','svc')])
 if Path('cross.csv').exists() and len(read_csv('cross'))==640:
  table('cross',[('e06',k) for k in ['bij_gate','ovbij','ovbij_gate','reverseIC_gate']]+[('ovbij_gate','svc'),('bij_gate','svc'),('ovbij_gate','ovbij')])
 if len(read_csv('line_replay'))==640:
  table('line_replay',[('gate','bij'),('replay','gate')])
  extra()
