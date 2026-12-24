"""Equality of the fast engine with the originals: iterate after every update, charges at every update.
argv: datasets passes [pairs]. One process per (dataset, pair), pool of the cores of the job."""
import sys,os,json,time
sys.path.insert(0,"adam/bench"); sys.path.insert(0,"adam/bench/methods")
import numpy as np, core, importlib
from multiprocessing import Pool
E=os.environ["FA_CELLS"]
class Rec:
    def __init__(s,prob,passes,store):
        s.prob=prob; prob.grads=0; prob.matrix=0.0; s.lim=passes*prob.n; s.stop=False; s.store=store; s.i=0; s.err=0.0; s.ch=0.0; s.mx=0.0; s.t=[]; s.el=0; s.t0=time.perf_counter()
    def room(s,c): return s.prob.grads+c<=s.lim
    def note_memory(s,x): pass
    def after_update(s,W):
        s.el+=time.perf_counter()-s.t0
        key=float(np.linalg.norm(W))
        rng=s.pick
        if s.store is not None and s.ref is None: s.store.append((s.prob.grads,s.prob.matrix,W[:, rng].copy()))
        else:
            g,m,W0=s.ref[s.i]; s.err=max(s.err,float(np.abs(W0-W[:,rng]).max())); s.mx=max(s.mx,float(np.abs(W0).max()))
            s.ch=max(s.ch,abs(g-s.prob.grads),abs(m-s.prob.matrix))
        s.i+=1; s.t0=time.perf_counter()
def job(a):
    ds,old,new,passes=a
    prob=core.load_problem(ds)
    cfg=json.load(open(f"{E}/{ds}/{old}.json"))["tuned"]["selected"]
    pick=np.arange(prob.d) if prob.d*prob.K<3e4 else np.sort(np.random.default_rng(0).choice(prob.d,1500,replace=False))
    out=[]
    A=importlib.import_module(old); B=importlib.import_module(new)
    st=[]; r=Rec(prob,passes,st); r.pick=pick; r.ref=None; A.run(prob,cfg,0,r); ta=r.el
    q=Rec(prob,passes,None); q.pick=pick; q.ref=st; B.run(prob,cfg,0,q); tb=q.el
    d=lambda M: dict(M.LAST)
    return "%-10s %-14s upd %5d/%5d  max|dW| %.2e  max|W| %.2e  charge diff %.1e  us/update %.0f -> %.0f (%.2fx)"%(ds,new,r.i,q.i,q.err,q.mx,q.ch,1e6*ta/r.i,1e6*tb/q.i,ta/r.i*q.i/tb)
def safe(a):
    try: return job(a)
    except Exception:
        import traceback; return str(a)+traceback.format_exc()
if __name__=="__main__":
    ps=float(sys.argv[2]); pr=[("ms_adam_one_v2","fa_ms"),("msi_half_v2","fa_msi"),("acc_ms_gate","fa_acc")]
    T=[(d,o,n,ps) for d in sys.argv[1].split(",") for o,n in pr if os.path.exists(f"{E}/{d}/{o}.json")]
    with Pool(min(len(T),len(os.sched_getaffinity(0)))) as p:
        for x in p.imap(safe,T,chunksize=1): print(x,flush=True)
