"""Version 7: how long can a weight that should be zero wait? Every weight with p_a p_c < 1e-12 and U > 1e-12 after a payment, its age in passes, and the bias sum U (log error) it can carry."""
from common import *
import importlib, edge2
import rob7
core.checkpoint_grid = fine
ds, lam, seed, budget = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); p = rob7.problem(ds, lam, "")
for name in ("10",):
    e = importlib.import_module("_ct_adam" + name); rec = core.Recorder(p, budget=budget, stop_gap=0.0); f = e.feed(p, seed, rec); T = f.T; pay = T.pay; since = {}; ages = []; pend = []; paidrows = [0]
    def paid():
        i = np.unique(np.concatenate(T.waiting)) if T.waiting else np.zeros(0, int); pay()
        if f.first: return
        q = np.exp(T.l[i]); w = q[:, T.a] * q[:, T.c]; now = p.grads / p.n; bad = (w < 1e-12) & (T.U[i] > 1e-12); r, c = np.nonzero(bad); live = set(zip(i[r].tolist(), c.tolist()))
        for k in live: since.setdefault(k, now)
        ii = set(i.tolist())
        for k in [k for k in since if k[0] in ii and k not in live]: ages.append(now - since.pop(k))
        n2 = T.norm2[i][:, None]; fl = min(f.o["floor"] * T.weight_sum / p.n, f.o["floor_ridge"] * p.n * p.lam); pend.append((now, float((np.abs(w - T.U[i]) * n2 > 0.3 * np.maximum(w * n2, fl)).sum() / len(i))))
    T.pay = paid; e.adam(p, rec, f); rec.finish()
    g9 = next((round(q[0] + q[3], 2) for q in rec.points if q[2] <= 1e-9), None); at = [next((round(b, 2) for a, b in pend if a >= x), None) for x in (2, 4, 6, 8, 12, 16)]
    print(f"{ds} {lam} seed {seed} v{name}: 1e-9 at {g9}, last gap {rec.points[-1][2]:.0e} at {rec.points[-1][0]:.1f} passes; zeroings delayed {len(ages)} (longest {max(ages, default=0):.1f} passes), still waiting at the end {len(since)}; changes above the tolerance left unpaid, per row read, at passes 2 4 6 8 12 16: {at}", flush=True)
