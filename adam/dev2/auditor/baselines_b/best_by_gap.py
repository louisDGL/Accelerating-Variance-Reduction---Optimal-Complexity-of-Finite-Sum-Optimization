import json,os,sys
sys.path.insert(0,'./paper/adam/report')
from roster import ROSTER
B=os.path.expanduser('~/adam-study-v2/evaluator/adam/results/bench/scaled/main'); R='./adam/results/bench/scaled/main'
MINE=[m for m in ROSTER if m[:3] in('sf_','zm_','zp_','zv_')]
print(len(MINE),MINE)
for ds in sorted(os.listdir(B)):
    o=[]; mine=[]
    for x in ('0.001','1e-06','1e-09'):
        L=[]
        for m in ROSTER:
            for T in (R,B):
                f=f'{T}/{ds}/{m}.json'
                if os.path.exists(f):
                    s=(json.load(open(f))['tuned'] or {}).get('summary',{}).get(x)
                    if s and s['passes_median'] and s['reached']>=6: L.append((s['passes_median'],m))
                    break
        L.sort(); q=[(i+1,l) for i,l in enumerate(L) if l[1] in MINE][:1]
        o.append(f"{x}: {[(round(a,2),b) for a,b in L[:2]]} first of mine {q}")
    print(ds,' || '.join(o))
