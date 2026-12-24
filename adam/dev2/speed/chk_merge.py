"""Merge (stamp form) against the sorted form, and fa_ms_b4 at b = 2048 with either form: iterates."""
import sys; sys.path[:0]=["adam/bench","adam/bench/methods"]
import numpy as np, core, _fa_core as F, fa_ms_b4 as M
r=np.random.default_rng(1); A=F.Merge(500,True); B=F.Merge(500,False); ok=True
for _ in range(2000):
    i=r.permutation(500)[:100]; d=r.integers(0,500,r.integers(1,60)); (a,ca),(b,cb)=A(i,d),B(i,d)
    ca=np.ones(len(a),int) if ca is None else ca; cb=np.ones(len(b),int) if cb is None else cb
    o=np.argsort(a); ok&=np.array_equal(a[o],b) and np.array_equal(ca[o],cb)
print("merge equal:",ok)
class Rec:
    stop=False
    def __init__(s,p): p.grads=0;p.matrix=0.;s.p=p;s.L=[]
    def room(s,c): return s.p.grads+c<=5*s.p.n
    def note_memory(s,x): pass
    def after_update(s,W): s.L.append((W.copy(),s.p.grads,s.p.matrix))
for ds in ("mushrooms","codrna","connect4"):
    p=core.load_problem(ds); p.b=2048; out=[]; init=F.Merge.__init__
    for big in (True,False):
        F.Merge.__init__=lambda s,n,l,big=big: init(s,n,big)
        q=Rec(p); M.run(p,{"lr":0.3},0,q); out.append(q.L)
    F.Merge.__init__=init
    print(ds,len(out[0]),len(out[1]),"max|dW| %.1e"%max(np.abs(a[0]-b[0]).max() for a,b in zip(*out)),"charges equal",all(a[1]==b[1] and abs(a[2]-b[2])<1e-9 for a,b in zip(*out)))
