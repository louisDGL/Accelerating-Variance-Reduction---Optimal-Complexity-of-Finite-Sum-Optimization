"""The diagonal shape on dense data with many features: does a smaller or larger kappa help? (version 2; first checkpoint 1.5 passes, budget 30)"""
from common import *
import multiprocessing as mp
import _ct_adam2 as v2
core.checkpoint_grid = lambda b: [1.5 + 0.5 * i for i in range(int(2 * b) - 3)]
def one(t):
    seed, k = t; rec = core.Recorder(P, budget=30, stop_gap=1e-7)
    with np.errstate(all="ignore"): v2.run(P, seed, rec, {"kappa": k})
    rec.finish(); q = rec.points; return t, rec.status, [f"{x[2]:.0e}" for x in q[1::8]] + [f"{q[-1][2]:.0e} at {q[-1][0]:.1f}"]
for name in ("px_highd", "synthetic"):
    if name == "px_highd": P = core.load_problem(name)
    else: P = synth(6000, 5000, 2, 0, "gauss", scale=4.0); r = core.reference(P, 500, log=lambda *a: None); P.set_reference(r["fref"], r["cert"]); print("cert/scale", r["cert"] / (P.f0 - P.fref))
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        for x in pool.imap(one, [(s, k) for k in (0.0625, 0.25, 0.5, 1.0, 2.0, 4.0) for s in (20, 21)]): print(name, "seed, kappa", *x, flush=True)
