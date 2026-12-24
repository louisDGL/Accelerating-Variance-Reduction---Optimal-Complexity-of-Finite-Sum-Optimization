"""Point 6: synthetic problems (random features, labels from a softmax model of three strengths) of the sizes of the brief. One process per case."""
from common import *
import json, time, resource, subprocess
import _ct_adam8 as eng
core.checkpoint_grid = lambda b: [1.5 + 0.125 * i for i in range(int(8 * b) - 12)]


def newton(p, tol=1e-13):
    """Reference by Newton with the exact Hessian in the K-1 free class directions (D <= 1100), with backtracking."""
    Q = core.gauge_basis(p.K); W = np.zeros((p.K, p.d)); D = (p.K - 1) * p.d
    for it in range(60):
        F, g = p.value_and_grad(W); gn = np.linalg.norm(g)
        if gn ** 2 / (2 * p.lam) < tol * max(p.f0 - F, 1e-300) * 1e-4: break
        P = core.softmax_rows(p._X @ W.T); H = np.zeros((D, D)); PQ = P @ Q
        for a in range(p.K - 1):
            for c in range(a, p.K - 1):
                w = (P * Q[:, a] * Q[:, c]).sum(1) - PQ[:, a] * PQ[:, c]; B = (p._X * w[:, None]).T @ p._X / p.n
                H[a * p.d:(a + 1) * p.d, c * p.d:(c + 1) * p.d] = B; H[c * p.d:(c + 1) * p.d, a * p.d:(a + 1) * p.d] = B
        S = Q @ np.linalg.solve(H + p.lam * np.eye(D), (Q.T @ g).ravel()).reshape(p.K - 1, p.d); s = 1.0
        while s > 1e-6 and p.objective(W - s * S) > F - 1e-4 * s * (g * S).sum() + 1e-15: s /= 2
        W = W - s * S
    F, g = p.value_and_grad(W); return {"fref": F, "cert": np.linalg.norm(g) ** 2 / (2 * p.lam)}
CASES = [(3000, 3, 2, "gauss"), (3000, 4, 2, "heavy"), (245000, 3, 2, "gauss"), (245000, 4, 2, "heavy"), (25000, 10, 10, "gauss"), (25000, 10, 10, "heavy"), (2000, 500, 2, "gauss"),
         (2000, 180, 3, "binary"), (2300, 19, 7, "gauss"), (350000, 254, 2, "gauss"), (24300, 2048, 5, "gauss"), (6000, 5000, 2, "gauss")]


def own(p):
    """Large D: the point of smallest certificate |grad F|^2 / (2 lam) along a long run of the method itself (seed 0); any point with a small certificate is a valid reference."""
    p.set_reference(-1e9, 0.0); best = [np.inf, None, 0]; rec = core.Recorder(p, budget=16); a = rec.after_update
    def after(W):
        a(W); best[2] += 1
        if best[2] % 95 == 0:
            F, g = p.value_and_grad(W); c = np.linalg.norm(g) ** 2 / (2 * p.lam)
            if c < best[0]: best[:2] = c, F
            if c < 1e-13 * (p.f0 - F): rec.stop = True
    rec.after_update = after; eng.run(p, 0, rec); return {"fref": best[1], "cert": best[0]}


def case(i, s):
    n, d, K, kind = CASES[i]; t = time.time(); p = synth(n, d, K, 0, kind, scale=s); r = newton(p) if (K - 1) * d <= 1100 else own(p); p.set_reference(r["fref"], r["cert"]); tr = time.time() - t
    m0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6; out = []
    for seed in ((20, 21, 22, 23, 24) if n * d < 1e7 else (20,)):
        rec = core.Recorder(p, budget=30, stop_gap=1e-9 if n * d < 1e7 else 1e-7); eng.run(p, seed, rec, None); rec.finish(); q = rec.points; h = next((x for x in q if x[2] <= 1e-6), None); h9 = next((x for x in q if x[2] <= 1e-9), None)
        out.append((round(h[0] + h[3], 2) if h else None, rec.elapsed / q[-1][0], rec.status if not h else "", q[-1][2], rec.memory, eng.LAST.get("shortened"), round(h9[0] + h9[3], 2) if h9 else None))
    print(f"{n} x {d} K {p.K} {kind} signal {s}: {type(eng.feed(p, 0, rec)).__name__}; passes + matrix to 1e-6 {[o[0] for o in out]}, 1e-9 {[o[6] for o in out]} {set(o[2] for o in out)} last gap {max(o[3] for o in out):.0e}; {np.median([o[1] for o in out]):.2f} s per pass; "
          f"declared memory {out[0][4] * 8 / 1e9:.3f} GB, data {n * d * 8 / 1e9:.3f} GB, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB (before the runs {m0:.2f}); cert/scale {r['cert'] / (p.f0 - p.fref):.0e}; reference {tr:.0f} s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2: case(int(sys.argv[1]), float(sys.argv[2]))
    else:
        jobs = [(11, 1.0), (10, 1.0), (11, 0.0), (11, 4.0), (9, 1.0), (9, 0.0)] + [(i, s) for i in (0, 1, 2, 3, 4, 5, 6, 7, 8) for s in (0.0, 1.0, 4.0)]; run = []
        while jobs or run:
            run = [q for q in run if q.poll() is None]
            if jobs and len(run) < 7: i, s = jobs.pop(0); run.append(subprocess.Popen([sys.executable, __file__, str(i), str(s)]))
            else: time.sleep(0.2)
