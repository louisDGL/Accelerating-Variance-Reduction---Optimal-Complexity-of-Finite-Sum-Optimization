"""Note T9, part B, statements on one row and on the whole estimate (softmax loss).  Written from the statements of the note.
  R1  row bounds: C(z+dz) between exp(-R) and exp(R) times C(z); chi-square of p' against p; remainder with the stored curvature;
      exact supremum f(eps); Euclidean versions; constants s(eps) and kappa.   R = range(dz) = max dz - min dz.
  R2  the radius: log(1 + eta sqrt(2/kappa)) (stored residual), solution of e^x - 1 - x = eta sqrt(2/kappa) (stored residual and
      curvature), and the rule of the engine tau0 (1 + log(1/(2 kappa))): largest error allowed by each.
  R3  the whole estimate: |table gradient - gradient| in the inverse metric of the table <= root mean square of the row errors, and <= (1/n) sum S_i |e_i|_1 / 2;
      mean and variance of the estimator with the batch, against max(1, D_eff/b).
Usage: python3 t9_radius.py [--part R1,R2,R3] [--seed 0]"""
import argparse, itertools, math, time
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--part", default="R1,R2,R3"); ap.add_argument("--seed", type=int, default=0)
A = ap.parse_args(); rng = np.random.default_rng([A.seed, 9]); t0 = time.time()


def soft(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def s2(eps): return np.where(eps <= 0.5, eps * (1 - eps), 0.25)
def f(a, L): return a * (1 - a) * L ** 2 / (1 + a * L) ** 2


if "R1" in A.part:
    worst = dict(loewner=0.0, chi=0.0, chik=0.0, rem=0.0, remk=0.0, euc=0.0, euc2=0.0, sup=0.0, supatt=1.0, sinh=0.0, var=0.0, l1=0.0, l1c=0.0); nt = 0
    for K in (2, 3, 4, 6, 10):
        for conf in (0.3, 1.0, 3.0, 8.0):
            z = conf * rng.standard_normal((4000, K)); p = soft(z); q_ = np.sort(p, 1)[:, :-1]; eps = q_.sum(1); kap = 2 * eps - eps ** 2 - (q_ ** 2).sum(1)      # without cancellation
            # displacements: random, two-valued on a random set, two-valued on the set of all classes but the top one
            for kind in range(4):
                R = 10 ** rng.uniform(-2, 1, 4000)
                if kind == 0: d = rng.random((4000, K))
                elif kind == 1: d = (rng.random((4000, K)) < 0.5).astype(float)
                elif kind == 2: d = np.ones((4000, K)); d[np.arange(4000), p.argmax(1)] = 0
                else: d = np.sort(rng.random((4000, K)), 1) ** 3
                rg = d.max(1) - d.min(1); ok = rg > 0; d = d[ok] * (R[ok] / rg[ok])[:, None]
                P, Z, e, k, r = p[ok], z[ok], eps[ok], kap[ok], R[ok]; pp = soft(Z + d); L = np.expm1(r)
                top = P.argmax(1); I = np.arange(len(P)); d0 = d - d[I, top][:, None]; mu = (P * np.expm1(d0)).sum(1)      # exact forms, no cancellation for small eps
                wm = (np.expm1(d0) - mu[:, None]) / (1 + mu)[:, None]                       # p'/p - 1
                v = rng.standard_normal(P.shape); v0 = v - v[I, top][:, None]; pq = P * (1 + wm)
                va = (P * v0 ** 2).sum(1) - (P * v0).sum(1) ** 2; topq = pq.argmax(1); v1 = v - v[I, topq][:, None]; vb = (pq * v1 ** 2).sum(1) - (pq * v1).sum(1) ** 2
                worst["loewner"] = max(worst["loewner"], np.max((np.abs(np.log(vb / va)) / r)[r > 0.03]))
                chi = (P * wm ** 2).sum(1); worst["chi"] = max(worst["chi"], np.max(np.sqrt(chi / s2(e)) / L)); worst["chik"] = max(worst["chik"], np.max(np.sqrt(chi / (k / 2)) / L))
                worst["sinh"] = max(worst["sinh"], np.max(chi / np.sinh(r / 2) ** 2))
                dbar = (P * d0).sum(1); E = P * (wm - (d0 - dbar[:, None])); Vd = (P * d0 ** 2).sum(1) - dbar ** 2
                worst["var"] = max(worst["var"], np.max(Vd / (s2(e) * r ** 2)))
                rem = (P * (wm - (d0 - dbar[:, None])) ** 2).sum(1); big = r > 0.03                       # below, rounding errors of the remainder
                worst["rem"] = max(worst["rem"], np.max(np.sqrt(rem[big] / s2(e[big])) / (L - r)[big])); worst["remk"] = max(worst["remk"], np.max(np.sqrt(rem[big] / (k[big] / 2)) / (L - r)[big]))
                worst["euc"] = max(worst["euc"], np.max(np.linalg.norm(P * wm, axis=1) / (k * L / math.sqrt(2)))); worst["euc2"] = max(worst["euc2"], np.max(np.linalg.norm(E, axis=1)[big] / (k * (L - r) / math.sqrt(2))[big]))
                oth = np.ones(P.shape, bool); oth[I, top] = False; l1 = (np.abs(P * wm) * oth).sum(1); l1c = (np.abs(E) * oth).sum(1)      # half of the l1 norm is at most the sum over the classes other than the first
                worst["l1"] = max(worst["l1"], np.max(l1 / (e * L))); worst["l1c"] = max(worst["l1c"], np.max(l1c[big] / (e * (L - r))[big]))
                c = e <= 1 / (1 + np.exp(r)); worst["sup"] = max(worst["sup"], np.max(chi[c] / f(e[c], L[c]), initial=0.0))
                if kind == 2: worst["supatt"] = min(worst["supatt"], np.min(chi[c] / f(e[c], L[c]), initial=1.0))
                nt += len(r)
    print(f"R1  {nt} random (p, dz), K in 2..10. Largest value of (left side / bound); a value above 1 refutes the bound")
    for k_, t in (("loewner", "|log(Var_p'(v) / Var_p(v))| / R"), ("var", "Var_p(dz) / (s^2 R^2)"), ("chi", "chi / (s (e^R - 1))"), ("chik", "chi / (sqrt(kappa/2) (e^R - 1))"), ("sinh", "chi^2 / sinh^2(R/2)"),
                  ("rem", "remainder with curvature / (s (e^R - 1 - R))"), ("remk", "the same with sqrt(kappa/2)"), ("euc", "|p' - p|_2 / (kappa (e^R - 1)/sqrt 2)"), ("euc2", "|p' - p - C dz|_2 / (kappa (e^R - 1 - R)/sqrt 2)"),
                  ("l1", "|p' - p|_1 / 2 / (eps (e^R - 1))"), ("l1c", "|p' - p - C dz|_1 / 2 / (eps (e^R - 1 - R))"), ("sup", "chi^2 / f(eps) when eps <= 1/(1+e^R)")):
        print(f"      {t:58s} {worst[k_]:.6f}")
    print(f"      smallest chi^2 / f(eps) for dz = R on all classes but the top one: {worst['supatt']:.9f} (attained: 1)")
    K = 5; bad = 0                                                              # all subsets, exact maximum over the vertices of the box
    for _ in range(300):
        p = soft(rng.uniform(1, 6) * rng.standard_normal(K)); R = rng.uniform(0.05, 6); L = math.expm1(R); e = 1 - p.max()
        m = max(f(p[list(S)].sum(), L) for q in range(1, K) for S in itertools.combinations(range(K), q))
        if e <= 1 / (1 + math.exp(R)): bad += abs(m / f(e, L) - 1) > 1e-9
    print(f"      maximum over all subsets of classes different from f(eps): {bad} of the cases with eps <= 1/(1+e^R)  [{time.time()-t0:.0f}s]")

if "R2" in A.part:
    def inv(y):                                                                # e^x - 1 - x = y
        lo, hi = 0.0, 60.0
        for _ in range(200):
            m = (lo + hi) / 2
            if math.expm1(m) - m > y: hi = m
            else: lo = m
        return lo
    print("R2  radius in units of range(dz).  kappa = 1 - |p|^2;  a = stored residual only, b = residual and curvature; engine = tau0 (1 + log(1/(2 kappa)))")
    print("    kappa    | a eta=.5  a eta=1 | b eta=.5  b eta=1 | engine .5    .7     1   | error bound sqrt(kappa/2)(e^x-1) at the engine's radius: .5   .7    1  | Euclidean kappa (e^x-1)/sqrt2: .5   .7   1")
    for kap in (0.5, 0.2, 0.05, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8):
        q = math.sqrt(2 / kap); a = [math.log1p(e * q) for e in (.5, 1)]; b = [inv(e * q) for e in (.5, 1)]; g = [t * (1 + max(0, math.log(0.5 / kap))) for t in (.5, .7, 1)]
        print(f"    {kap:8.0e} | {a[0]:7.3f} {a[1]:8.3f} | {b[0]:7.3f} {b[1]:8.3f} | {g[0]:7.3f} {g[1]:7.3f} {g[2]:7.3f} | " + " ".join(f"{math.expm1(x)/q:9.3f}" for x in g) + "  | " + " ".join(f"{min(math.sqrt(2), kap*math.expm1(x)/math.sqrt(2)):7.3f}" for x in g))
    print("    limits for kappa -> 0 at the engine's radius: tau0 = 1/2 gives e^(1/2)/2 =", round(math.exp(.5) / 2, 4), "in the row's metric; tau0 = 1 gives e/(2 sqrt 2) =", round(math.e / 2 / math.sqrt(2), 4), "in Euclidean norm")

if "R3" in A.part:
    print("R3  whole estimate: random softmax problems, rows stored at different points; ratio (error in the inverse metric) / (root mean square row error)")
    out = []
    for (n, d, K) in ((1, 3, 3), (40, 3, 2), (200, 5, 3), (600, 10, 4)):
        for scale in (0.1, 1.0, 3.0):
            r0, r1, ra, r2, r3, rb = [], [], [], [], [], []
            for rep in range(6):
                X = rng.standard_normal((n, d)) * np.exp(rng.standard_normal(n))[:, None]; lam = 1.0 / n; Q = np.linalg.qr(np.eye(K) - 1.0 / K)[0][:, :K - 1]
                W0 = rng.standard_normal((K, d)); D1 = scale * rng.standard_normal((K, d)); tt = rng.random(n)
                Zt = X @ W0.T + tt[:, None] * (X @ D1.T); Zn = X @ (W0 + D1).T; Pt, Pn = soft(Zt), soft(Zn); dz = Zn - Zt
                B = Q.T
                H = np.zeros(((K - 1) * d,) * 2)
                for i in range(n):
                    C = np.diag(Pt[i]) - np.outer(Pt[i], Pt[i]); H += np.kron(B @ C @ B.T, np.outer(X[i], X[i])) / n
                Hl = H + lam * np.eye(len(H)); Li = np.linalg.cholesky(np.linalg.inv(Hl)).T
                E0 = Pn - Pt; E1 = E0 - Pt * (dz - (Pt * dz).sum(1)[:, None])
                V0 = np.stack([np.kron(B @ E0[i], X[i]) for i in range(n)]); V1 = np.stack([np.kron(B @ E1[i], X[i]) for i in range(n)])
                chi0, chi1 = (E0 ** 2 / np.maximum(Pt, 1e-300)).sum(1), (E1 ** 2 / np.maximum(Pt, 1e-300)).sum(1)
                r0.append(np.linalg.norm(Li @ V0.mean(0)) / math.sqrt(chi0.mean())); r1.append(np.linalg.norm(Li @ V1.mean(0)) / math.sqrt(chi1.mean()))
                S = np.array([max(np.linalg.norm(Li @ np.kron(B[:, a] - B[:, c], X[i])) for a in range(K) for c in range(a)) for i in range(n)])      # second bound: triangle inequality, S_i
                b0, b1 = np.mean(S * np.abs(E0).sum(1) / 2), np.mean(S * np.abs(E1).sum(1) / 2); r2.append(np.linalg.norm(Li @ V0.mean(0)) / b0); r3.append(np.linalg.norm(Li @ V1.mean(0)) / b1); rb.append(b1 / math.sqrt(chi1.mean()))
                # estimator with the batch: V visited (random half), U the others, b rows; exact conditional second moment
                if n >= 40:
                    b = 4; perm = rng.permutation(n); u = n // 2; U, Vv = perm[:u], perm[u:]
                    Y = (V1 @ Li.T); mean = -Y[Vv].sum(0) / n; var = (u / n) ** 2 / b * (u - b) / (u - 1) * ((Y[U] - Y[U].mean(0)) ** 2).sum(1).mean()
                    Deff = np.trace(np.linalg.solve(Hl, H)); ra.append((mean @ mean + var) / (max(1, Deff / b) * chi1.max()))
            out.append((n, d, K, scale, max(r0), max(r1), max(ra) if ra else float("nan"), max(r2), max(r3), min(rb), max(rb)))
    print("       n   d  K  scale | residual only (max of 6) | with curvature | second moment of the error with the batch / (max(1, D_eff/b) max row error^2) | second bound (1/n) sum S_i |e_i|_1/2: residual only, with curvature | second bound / first bound, with curvature, min and max")
    for o in out: print(f"    {o[0]:4d} {o[1]:3d} {o[2]:2d}  {o[3]:4.1f}  | {o[4]:.4f} | {o[5]:.4f} | {o[6]:.4f} | {o[7]:.4f} {o[8]:.4f} | {o[9]:.2f} {o[10]:.2f}")
print(f"[{time.time()-t0:.0f}s]")
