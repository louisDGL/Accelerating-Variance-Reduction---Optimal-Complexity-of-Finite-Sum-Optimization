"""Version 6: is any row unseen when the second pass starts (the case for which H is scaled by n / rows seen)?"""
from common import *
import _ct_adam6 as v6
v6.D_MAX = 0
for (n, d, K) in ((3000, 40, 3), (2000, 30, 5), (5000, 60, 2)):
    p = synth(n, d, K, 3, "heavy"); p.set_reference(0.0, 0.0); rec = core.Recorder(p, budget=4); f = v6.feed(p, 20, rec); low = [n]; o = f.second_moment
    def sm(V, g):
        if not f.first: low[0] = min(low[0], f.T.nseen)
        return o(V, g)
    f.second_moment = sm; v6.adam(p, rec, f); print(type(f).__name__, n, d, K, "fewest rows seen after the first pass:", low[0], "of", n, flush=True)
