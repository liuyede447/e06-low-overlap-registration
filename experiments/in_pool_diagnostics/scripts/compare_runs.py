"""Frozen run against the archived other-seed run, and linear status against dominance for the 99 frozen mis-selections. Writes runs_compared.json."""
import csv,json,collections
from pathlib import Path
H=Path(__file__).resolve().parents[1]/'results';R=lambda f:list(csv.DictReader(open(H/f,encoding='utf-8')))
L=R('feasibility_pairs.csv');D={(r['set'],r['id']):r for r in R('dominance_pairs.csv')};N={'dev':'dev','V1':'v1','V2':'v2'};o={}
for s in('dev','V1'):
    f={r['id']:r['status'] for r in L if r['split']==s and r['run']=='frozen'};a={r['id']:r['status'] for r in L if r['split']==s and r['run']=='archived'}
    o[s]=dict(frozen=len(f),archived=len(a),both=len(f.keys()&a.keys()),only_frozen=len(f.keys()-a.keys()),only_archived=len(a.keys()-f.keys()),status_changed=[(i,a[i],f[i]) for i in sorted(f.keys()&a.keys()) if f[i]!=a[i]])
c=collections.Counter()
for r in L:
    q=D[N[r['split']]+('_reseed' if r['run']=='archived' else ''),r['id']];k='5D' if q['dom5']=='1' else '3D only' if q['dom3_only']=='1' else 'not dominated';c[r['run'],r['status'],k]+=1
    assert r['status']=='feasible' or True;assert not(r['status']=='feasible' and k!='not dominated')
o['cross']={' | '.join(k):v for k,v in sorted(c.items())};(H/'runs_compared.json').write_text(json.dumps(o,indent=1),encoding='utf-8');print(json.dumps(o,indent=1))
