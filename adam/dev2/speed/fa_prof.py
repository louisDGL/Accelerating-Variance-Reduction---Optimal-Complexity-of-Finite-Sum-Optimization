"""Exclusive time of the parts of one run (seed 10, selected lr, run to 1e-6 or 100 passes), by wrappers around the
primitives and the numpy calls. argv: datasets methods. One process, sequential."""
import sys,os,json,time
sys.path.insert(0,"adam/bench"); sys.path.insert(0,"adam/bench/methods")
import numpy as np, core, importlib, run as RUN
E=os.environ["FA_CELLS"]
acc={}; stack=[]; pc=time.perf_counter
def wrap(f,name):
    def g(*a,**k):
        nm=name(a,k) if callable(name) else name
        t=pc(); stack.append(0.0)
        try: return f(*a,**k)
        finally:
            dt=pc()-t; ch=stack.pop(); e=acc.setdefault(nm,[0,0.0]); e[0]+=1; e[1]+=dt-ch
            if stack: stack[-1]+=dt
    return g
P=core.Problem
P._block=wrap(P._block,"slice")
P._block2=wrap(P._block2,"square of the block")
P.residuals=wrap(P.residuals,"forward + softmax")
P.backproject=wrap(P.backproject,lambda a,k:"backproj squared" if (k.get("squared") or len(a)>3) else "backproj")
for nm in ("probabilities","weighted_gram","feature_stats","full_backproject"): setattr(P,nm,wrap(getattr(P,nm),nm))
P.objective=wrap(P.objective,"OBJECTIVE")
R=core.Recorder; R.after_update=wrap(R.after_update,"recorder")
np.linalg.eigh=wrap(np.linalg.eigh,"eigh")
for nm in ("cumsum","searchsorted","unique"): setattr(np,nm,wrap(getattr(np,nm),"law+draws"))
_b=core.batches
def batches(*a,**k):
    it=_b(*a,**k); nx=wrap(it.__next__,"permutation")
    while True: yield nx()
core.batches=batches
for ds in sys.argv[1].split(","):
    prob=core.load_problem(ds)
    for m in sys.argv[2].split(","):
        src={"fa_ms":"ms_adam_one_v2","fa_msi":"msi_half_v2","fa_acc":"acc_ms_gate"}.get(m,m)
        b=128
        f=f"{E}/{ds}/{src}.json"
        if "__b" in m:
            f=f"adam/results/bench/scaled/main/{ds}/{m}.json"; m,b=m.split("__b"); b=int(b)
        prob.b=b
        if not os.path.exists(f): continue
        cfg=json.load(open(f))["tuned"]["selected"]; mod=RUN.load_method(m)
        if src=="ms_adam_one_v2":
            import _ms_one_v2 as Z
            if not hasattr(Z,"_w"): Z._w=1; Z.MatrixMoment.apply=wrap(Z.MatrixMoment.apply,"operator x m"); Z.MatrixMoment._factor=wrap(Z.MatrixMoment._factor,"factor (rest)")
        import _fa_core as FF
        if not hasattr(FF,"_w"): FF._w=1; FF.Operator.__call__=wrap(FF.Operator.__call__,"operator x m")
        best=None
        for rep in range(2):
            acc.clear(); rec=core.Recorder(prob,100,1e-6); mod.run(prob,cfg,10,rec); rec.finish()
            if best is None or rec.elapsed<best[0]: best=(rec.elapsed,rec.updates,rec.passes(),{k:list(v) for k,v in acc.items()})
        el,u,ps,A=best; ob=A.pop("OBJECTIVE")[1]
        tot=sum(v[1] for v in A.values())
        A["rest: recurrences, table, numpy"]=[u,el-tot+A.get("recorder",[0,0])[1]*0]
        print("%s %s b=%d n=%d d=%d K=%d: %.4f s, %d updates, %.2f passes, %.0f us/update; parts in us/update:"%(ds,m,b,prob.n,prob.d,prob.K,el,u,ps,1e6*el/u))
        print("   "+"; ".join("%s %.0f"%(k,1e6*v[1]/u) for k,v in sorted(A.items(),key=lambda z:-z[1][1])),flush=True)
