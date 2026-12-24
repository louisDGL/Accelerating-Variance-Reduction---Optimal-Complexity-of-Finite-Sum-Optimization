"""argv: b datasets. Equal configuration (same lr, seeds 0 to 9, beta1 = 0.9 ** (b/128)): passes + matrix passes to 1e-6 of ms_adam_one_v2 (rows 1024,
law 20), without the minimum of rows (rows 0, law 20), and also with the law refreshed 4 times per pass (rows 0, law 4).
lr = the value selected for ms_adam_one_v2 by the evaluator (b = 128) or for fa_ms_b4 (b > 128), times 1 and times sqrt 2 and 1/sqrt 2. Median, reached."""
import sys,os,json,math; sys.path[:0]=["adam/bench","adam/bench/methods"]
import numpy as np, core, fa_ms
from multiprocessing import Pool
V={"original":{},"law 4":{"_law_per_pass":4},"rows 0":{"_rows":0},"rows 0, law 4":{"_rows":0,"_law_per_pass":4}}
B=int(sys.argv[1]); CELL="ms_adam_one_v2" if B==128 else "fa_ms_b4__b%d"%B
def f(a):
    ds,v,q,s=a; p=core.load_problem(ds); p.b=B
    lr=json.load(open(f"adam/results/bench/scaled/main/{ds}/{CELL}.json"))["tuned"]["selected"]["lr"]*q
    r=core.Recorder(p,100,1e-6); fa_ms.run(p,dict(V[v],lr=lr,_beta1_law='passes'),s,r); r.finish()
    h=[x for x in r.points if x[2]<=1e-6]
    return (h[0][0]+h[0][3],h[0][0]) if h else (math.inf,math.inf)
D=sys.argv[2].split(",")
T=[(d,v,q,s) for d in D for q in (1,2**.5,2**-.5) for v in V for s in range(10)]
if __name__=="__main__":
    with Pool(len(os.sched_getaffinity(0))) as P: R=dict(zip(T,P.map(f,T,chunksize=1)))
    for d in D:
        for q in (1,2**.5,2**-.5):
            print("%-10s lr x %.2f  "%(d,q)+"   ".join("%s: %.2f (%.2f passes) %d/10"%(v,*np.median([R[d,v,q,s] for s in range(10)],axis=0),sum(R[d,v,q,s][0]<math.inf for s in range(10))) for v in V))
