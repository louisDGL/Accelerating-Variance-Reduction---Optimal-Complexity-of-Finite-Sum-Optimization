"""Version 1 against version 2 (Table.pay). (1) bias of H[W] - h at a fixed point: after a run, every row is read again at the final W and paid; what
is left of H[W] - h should be zero. (2) are runs without tiny weights bit-identical?   python3 bias.py fixed|same dataset lam seeds [budget]"""
from common import *
import _ct_adam9 as v6, _ct_adam7 as v7
core.checkpoint_grid = fine
REREAD = int(os.environ.get("REREAD", "2"))
mode, ds, lam, seeds = sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4].split(",")]; budget = float(sys.argv[5]) if len(sys.argv) > 5 else 14
if ds.startswith("syn"):                                                # syn10: K = 10, 20,000 rows of log-normal length, 6 features, strong signal
    import edge2; K = int(ds[3:]); rng = np.random.default_rng([5, K]); X = rng.standard_normal((20000, 6)) * np.exp(1.5 * rng.standard_normal((20000, 1))); X /= np.sqrt((X * X).mean(0))
    y = np.unique((X @ (rng.standard_normal((K, 6)) * 5).T + rng.gumbel(size=(20000, K))).argmax(1), return_inverse=True)[1]
    p = core.Problem(ds, X, y, (1.0 if lam == "main" else 0.01) / 20000); r = edge2.newton(p); p.set_reference(r["fref"], r["cert"]); print(ds, "K", p.K, "cert/scale %.0e" % (r["cert"] / (p.f0 - p.fref)))
else: p = core.load_problem(ds, lam)
for s in seeds:
    out = []
    for e in (v6, v7):
        tiny = [0, 0]; rec = core.Recorder(p, budget=budget, stop_gap=0.0 if mode == "same" else 1e-14); f = e.feed(p, s, rec); T = f.T; pay = T.pay
        def paid():
            i = np.unique(np.concatenate(T.waiting)) if T.waiting else np.zeros(0, int); q = np.exp(T.l[i]); w = q[:, T.a] * q[:, T.c]
            tiny[0] += int(((w < 1e-12) & (T.U[i] != 0)).sum()); pay(); tiny[1] += int(((w < 1e-12) & (T.U[i] != 0)).sum())
        T.pay = paid
        with np.errstate(all="ignore"): W = e.adam(p, rec, f)
        rec.finish(); g9 = next((q[0] + q[3] for q in rec.points if q[2] <= 1e-9), None); m = p.matrix
        msg = ""
        if mode == "fixed":
            for _ in range(REREAD):
                for j in range(0, p.n, 1000):
                    i = np.arange(j, min(p.n, j + 1000)); res = p.residuals(W, i); lp = np.log(np.maximum(p.probabilities(res, i), 1e-300))
                    B = p.backproject(np.hstack([res - T.R[i], T.predicted(lp - T.l[i], i)]), i); T.write(i, res, lp, B[:p.K], B[p.K:])
                    if j % 5000 == 4000: T.pay()
                T.pay()
            b = T.model(W); M = T.H + p.lam * np.eye(len(T.H)); q = (T.Q.T @ b).ravel()
            msg = f"bias |H[W]-h| {np.linalg.norm(b):.1e}, gap it causes about {0.5 * q @ np.linalg.solve(M, q) / rec.scale:.1e}; entries with p_a p_c < 1e-12 and a weight: {int(((np.exp(T.l)[:, T.a] * np.exp(T.l)[:, T.c] < 1e-12) & (T.U != 0)).sum())}"
        out.append(W); print(f"{ds} {lam} seed {s} {e.__name__}: last gap {rec.points[-1][2]:.1e} at {rec.points[-1][0]:.1f}, 1e-9 at {g9 and round(g9, 2)}; tiny weights still held before/after a payment {tiny}; {msg}", flush=True)
    print(f"   identical iterates: {np.array_equal(*out)}")
