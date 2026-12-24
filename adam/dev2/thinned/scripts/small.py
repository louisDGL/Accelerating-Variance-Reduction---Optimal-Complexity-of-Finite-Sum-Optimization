"""Small-n robustness: random subsamples of N rows of the development datasets (seed 123), lam = 1/N, features rescaled.
python3 work/small.py N. Methods at their default rule and at the best lr of a ratio-2 grid; seeds 0 to 3; cost = passes +
matrix passes to 1e-6, interpolated between checkpoints 0.25 pass apart, budget 60."""
import os, sys, importlib
B=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","adam","bench"); sys.path.insert(0,B); sys.path.insert(0,B+"/methods")
import multiprocessing as mp, numpy as np, core
sys.argv=[sys.argv[0],os.devnull]+sys.argv[1:]
N=int(sys.argv[2])
core.checkpoint_grid=lambda b:[.5+.25*i for i in range(int(4*b)-1)]
def cross(pts,tg=1e-6):
    for a,b in zip(pts,pts[1:]):
        if b[2]<=tg:
            f=(np.log(a[2])-np.log(tg))/(np.log(a[2])-np.log(max(b[2],1e-16))); return a[0]+a[3]+f*(b[0]+b[3]-a[0]-a[3])
    return float("inf")
def sub(ds):
    X,y=core._get_data().load(ds); r=np.random.default_rng(123).choice(X.shape[0],N,replace=False); X,y=X[r],np.unique(y[r],return_inverse=True)[1]
    if isinstance(X,np.ndarray):
        q=np.sqrt((X*X).mean(0)); X=np.ascontiguousarray(X[:,q>0]/q[q>0],dtype=float)
    else: X=X.tocsr().astype(float)
    p=core.Problem(ds,X,y,1.0/N); z=core.reference(p,max_seconds=120,log=lambda s:None); p.set_reference(z["fref"],z["cert"]); return p
METH=["th_log2","nothin","acc_ms_gate","msi_half_v2"]
def work(ds):
    p=sub(ds); out=[]
    for m in METH:
        M=importlib.import_module("th_log2" if m=="nothin" else m)
        def run(cfg,s):
            rec=core.Recorder(p,budget=60,stop_gap=1e-6)
            try: M.run(p,dict(cfg,**({"_thin":0.0} if m=="nothin" else {})),s,rec)
            except Exception as e: return float("nan")
            rec.finish(); return cross(rec.points)
        dl=M.SPEC["default"](p)["lr"]; h=M.SPEC["hypers"]["lr"]["center"]; c=h(p) if callable(h) else h
        d=[run({"lr":dl},s) for s in range(4)]
        g={c*2.0**k:[run({"lr":c*2.0**k},s) for s in range(4)] for k in range(-6,5)}
        b=min(g,key=lambda l:(sum(~np.isfinite(g[l])),np.median(g[l]))); stab=[l/b for l in g if np.isfinite(g[l]).all()]
        out.append(f"{ds:<10} n={N} d={p.d} K={p.K} {m:<12} default lr {dl:.3g}: {np.median(d):6.2f} max {max(d):6.2f} | best lr {b:.3g}: {np.median(g[b]):6.2f} max {max(g[b]):6.2f} | all seeds reach for lr/best in [{min(stab,default=0):.3g}, {max(stab,default=0):.3g}]")
    return "\n".join(out)
if __name__=="__main__":
    ds=sys.argv[3].split(",")
    with mp.Pool(len(os.sched_getaffinity(0))) as P:
        for o in P.imap_unordered(work,ds): print(o,flush=True)
