"""(1) PLAIN_ADAM = adam.py; (2) fa_adam_one = ms_adam_one_v2 at b = 128 and = fa_ms_b4 at b = 1024; iterates, 4 passes."""
import sys; sys.path[:0]=["adam/bench","adam/bench/methods"]
import numpy as np, core, _fa_one as F, adam, fa_adam_one as A, fa_ms_b4 as B, ms_adam_one_v2 as B128
class Rec:
    stop=False
    def __init__(s,p): p.grads=0;p.matrix=0.;s.p=p;s.L=[]
    def room(s,c): return s.p.grads+c<=4*s.p.n
    def note_memory(s,x): pass
    def after_update(s,W): s.L.append((W.copy(),s.p.grads,s.p.matrix))
def go(f,p,c):
    r=Rec(p); f(p,c,0,r); return r.L
def cmp(a,b): return "updates %d %d max|dW| %.1e max|W| %.1e charges %s"%(len(a),len(b),max(np.abs(x[0]-y[0]).max() for x,y in zip(a,b)),max(np.abs(x[0]).max() for x in a),all(x[1]==y[1] and abs(x[2]-y[2])<1e-9 for x,y in zip(a,b)))
for ds in ("mushrooms","phishing","codrna","shuttle","ijcnn1","protein","w8a","seismic","connect4","sensorless","rcv1","realsim","mnist"):
    p=core.load_problem(ds)
    if ds in ('phishing','connect4','rcv1'):
     o=dict(A.FIXED);
     o.update(F.PLAIN_ADAM)
     print(ds,"plain Adam:",cmp(go(lambda p,c,s,r:F.run_ms(p,c,s,r,o),p,{"lr":3e-3}),go(adam.run,p,{"lr":3e-3})))
    for b in (128,1024):
        p.b=b; print(ds,"b",b,"against the reference:",cmp(go(A.run,p,{"lr":.1*b/128}),go((B128 if b==128 else B).run,p,{"lr":.1*b/128})),flush=True)
