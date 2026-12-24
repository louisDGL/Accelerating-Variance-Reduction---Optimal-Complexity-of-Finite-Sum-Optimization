"""Small checks: many classes; validity radius against T9; the ridge of the first pass and the scale of the features; the saturation of kappa."""
from common import *
core.checkpoint_grid = fine
def go(p, seed=20, given=None, budget=30):
    rec = core.Recorder(p, budget=budget, stop_gap=1e-7)
    with np.errstate(all="ignore"): eng.run(p, seed, rec, given)
    rec.finish(); h = next((q for q in rec.points if q[2] <= 1e-6), None); return (round(h[0] + h[3], 2) if h else f"no ({rec.points[-1][2]:.0e})"), rec
# 1. many classes
for K in (26, 60, 80):
    p = synth(6000, 6, K, 0, "gauss"); r = core.reference(p, 20, log=lambda *a: None); p.set_reference(r["fref"], r["cert"])
    c, rec = go(p); f = eng.feed(p, 0, rec); print(f"K = {p.K}, d = 6, n = 6000: {type(f).__name__}, cost to 1e-6 {c}, matrix passes {p.matrix:.2f}", flush=True)
# 2. radius: residual error in the metric of the step, |e|_{C^+}, at the radius of the code, with and without the kept curvature
rng = np.random.default_rng(5); eta = 0.5; bad = {2: [0, 0], 3: [0, 0], 5: [0, 0], 10: [0, 0]}
for K in bad:
    w = [0.0] * 4
    for _ in range(6000):
        z = rng.standard_normal(K) * rng.uniform(0, 8); P = np.exp(z - z.max()); P /= P.sum(); k = 1 - P @ P
        if k < 1e-10: continue
        D = rng.standard_normal(K); D -= D.mean(); r = np.log1p(2 * eta / np.sqrt(np.clip(2 * k, 2e-12, 1)))
        a, c = np.triu_indices(K, 1)
        def Pn(d): q = P * np.exp(d - d.max()); return q / q.sum()
        def moved(d): Q = Pn(d); M = 0.5 * (P + Q); u = M[a] * M[c]; return np.sqrt((u * (d[a] - d[c]) ** 2).sum() / u.sum())
        Ci = np.linalg.pinv(np.diag(P) - np.outer(P, P), rcond=1e-13)
        for j, size in enumerate((lambda d: d.max() - d.min(), moved)):
            lo, hi = 0.0, 50.0
            for _ in range(45):
                mid = (lo + hi) / 2
                if size(mid * D) < r: lo = mid
                else: hi = mid
            d = lo * D; e = Pn(d) - P; e1 = e - (P * d - P * (P @ d))
            for v, i in ((e, 0), (e1, 1)): w[2 * j + i] = max(w[2 * j + i], float(np.sqrt(max(v @ Ci @ v, 0))))
    print(f"radius, K = {K}, tolerance {eta}: largest error of the stored residual with the move measured as the range {w[0]:.2f} (first-order corrected {w[1]:.2f}), as the code measures it {w[2]:.2f} ({w[3]:.2f})", flush=True)
# 3. features times c, lam times c^2: the same problem
for ds in ("px_shuttle2k", "phishing"):
    p = core.load_problem(ds)
    for g in ({}, {"guard": 0.0}):
        out = []
        for c in (0.1, 1.0, 10.0):
            q = core.Problem(ds, p._X * c, p._y, p.lam * c * c); q.set_reference(p.fref, p.cert); out.append(np.median([float(str(go(q, s, g)[0]).replace("no", "inf").split()[0]) for s in (20, 21, 22, 23)]))
        print(f"{ds} {g or 'default'}: features x 0.1, 1, 10 (lam x c^2): median cost {out}", flush=True)
