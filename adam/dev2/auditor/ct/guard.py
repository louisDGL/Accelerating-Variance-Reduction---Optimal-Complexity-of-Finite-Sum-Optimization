"""First-pass ridge in the units of the features: guard = mean(norm2)/d (1 on the scaled track). Same problem with features x c, lam x c^2."""
from common import *
import _ct_adam2 as v2
core.checkpoint_grid = fine
for ds in ("px_shuttle2k", "phishing"):
    p = core.load_problem(ds)
    for free in (False, True):
        out = []
        for c in (0.1, 1.0, 10.0):
            q = core.Problem(ds, p._X * c, p._y, p.lam * c * c); q.set_reference(p.fref, p.cert); v = []
            for s in (20, 21, 22, 23):
                rec = core.Recorder(q, budget=30, stop_gap=1e-6); g = float(q.feature_stats()[0].mean()) / q.d if free else 1.0; v2.run(q, s, rec, {"guard": g}); rec.finish(); v.append(round(rec.points[-1][0] + rec.points[-1][3], 2))
            out.append(v)
        print(ds, "ridge in the units of the features" if free else "as written", "costs at c = 0.1, 1, 10:", out, "mean square of a feature", round(float(p.feature_stats()[0].mean()) / p.d, 12), flush=True)
