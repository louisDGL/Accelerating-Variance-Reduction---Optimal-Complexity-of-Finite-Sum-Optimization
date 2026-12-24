import os, sys, json
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench"); sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, core, importlib
E = importlib.import_module(sys.argv[1]); ds, seed, bud = sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
prob = core.load_problem(ds, os.environ.get("LAM", "ill")); rec = core.Recorder(prob, budget=bud, stop_gap=1e-9)
f = E.DenseTable(prob, seed, rec)
with np.errstate(all="ignore"): W = E.adam(prob, rec, f)
rec.finish(); T = f.T
c = T.l <= -690.7
stale = ((c[:, T.a] | c[:, T.c]) & (T.U > 0))
print(sys.argv[1], ds, seed, "end", " ".join(f"{p[0]+p[1]:.1f}:{p[2]:.0e}" for p in rec.points[-3:]), "| rows clipped", int(c.any(1).sum()), "pairs clipped with U>0", int(stale.sum()), "largest U n2", float((T.U * prob.feature_stats()[0][:, None])[stale].max()) if stale.any() else 0)
pred = T.model(W); full = prob.full_backproject(T.R) / prob.n
print("  |H[W]-h|", float(np.abs(pred).max()), "|G + lam W|", float(np.abs(T.G + prob.lam * W).max()), "G drift", float(np.abs(T.G - full).max()), "logit range", float((T.l.max(1) - T.l.min(1)).max()))
