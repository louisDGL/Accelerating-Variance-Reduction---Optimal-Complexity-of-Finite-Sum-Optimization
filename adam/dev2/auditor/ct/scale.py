"""Small checks: many classes; validity radius against T9; the ridge of the first pass and the scale of the features; the saturation of kappa."""
from common import *
core.checkpoint_grid = fine
def go(p, seed=20, given=None, budget=30):
    rec = core.Recorder(p, budget=budget, stop_gap=1e-7)
    with np.errstate(all="ignore"): eng.run(p, seed, rec, given)
    rec.finish(); h = next((q for q in rec.points if q[2] <= 1e-6), None); return (round(h[0] + h[3], 2) if h else f"no ({rec.points[-1][2]:.0e})"), rec
# features times c, lam times c^2: the same problem
for ds in ("px_shuttle2k", "phishing"):
    p = core.load_problem(ds)
    for g in ({}, {"guard": 0.0}):
        out = []
        for c in (0.1, 1.0, 10.0):
            q = core.Problem(ds, p._X * c, p._y, p.lam * c * c); q.set_reference(p.fref, p.cert); out.append(np.median([float(str(go(q, s, g)[0]).replace("no", "inf").split()[0]) for s in (20, 21, 22, 23)]))
        print(f"{ds} {g or 'default'}: features x 0.1, 1, 10 (lam x c^2): median cost {out}", flush=True)
