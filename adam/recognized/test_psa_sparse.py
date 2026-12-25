#!/usr/bin/env python3
"""Checks of the row method on sparse rows (psa_sparse.c, psa_sparse.py). About twenty seconds.
    python3 adam/recognized/test_psa_sparse.py [iterates | spacing | single | all]
iterates: the compiled code (double precision, row equation solved to rounding) against its definition written with dense arrays and numpy in this file, on the same order of the rows:
          the average A and the point W agree to 1e-10 after 8 passes (K = 2, 3, 7, 20; more columns than rows; rows of very unequal lengths; both ridges; columns in units spread over six orders of magnitude;
          power of the metric chosen by the rule, or given; the options for columns in different units); the steps, the numbers of visits and the power of the metric are those of the rules, computed again here from the definition.
single:   single precision with the fast row solver reaches the same gaps in the same number of passes."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench")]
import psa_sparse as S       # noqa: E402  (first: BLAS settings)
import numpy as np           # noqa: E402
import scipy.sparse as sp    # noqa: E402
import core                  # noqa: E402


def problem(K, n, d, ridge=1.0, units=0, seed=0):
    """Counts with columns of very different frequencies and rows of very different lengths; labels drawn from a softmax model."""
    r = np.random.default_rng([K, n, d, seed])
    f = 1.0 / np.arange(2, d + 2); L = np.maximum(2, (12 * np.exp(r.standard_normal(n))).astype(int))
    X = np.stack([r.multinomial(m, f / f.sum()) for m in L]).astype(float); X = X[:, X.sum(0) > 0]
    y = np.argmax(X @ r.standard_normal((X.shape[1], K)) * 0.7 + r.gumbel(size=(n, K)), 1); y = np.unique(y, return_inverse=True)[1]
    X *= 10.0 ** r.uniform(-units, units, X.shape[1])                    # columns in very different units
    return core.Problem("made up", sp.csr_matrix(X), y, ridge / n, lam_name="main")


def soft(z):
    p = np.exp(z - z.max()); return p / p.sum()


def implicit(v, s, lab, r):
    """r = p(v - s r) - e_lab to rounding (damped Newton on the convex function log sum exp(v - s r) - (v - s r)_lab + s |r|^2 / 2)."""
    K = len(v)
    def phi(r): z = v - s * r; m = z.max(); return m + np.log(np.exp(z - m).sum()) - z[lab] + s * (r @ r) / 2
    for _ in range(200):
        p = soft(v - s * r); F = r - p; F[lab] += 1; step = np.linalg.solve(np.eye(K) + s * (np.diag(p) - np.outer(p, p)), F); a, f0 = 1.0, phi(r)
        while np.abs(step).max() > 1e-6 and phi(r - a * step) > f0 and a > 1e-9: a /= 2
        r = r - a * step
        if np.abs(step).max() < 1e-15: break
    return r


def scales(s, f, share, a2, lam, o, power):
    """The metric of the rules: M_c = (s_c + ridge lam)^-p w_c^(1-p), p given or (power < 0) the one of 0, 1/4, 1/2, 3/4, 1 with the smallest product; rounded to 16 groups. Returns M, the mean of 1/M_c, p."""
    b = s + o["ridge"] * lam; P = [1.0, 0.75, 0.5, 0.25, 0.0] if power < 0 else [power]
    w = np.ones(len(s)) if o["unit"] == 0 else np.where(s > 0, f / np.where(s > 0, s, 1), 1) if o["unit"] == 1 else np.where((share > o["unit"]) & (s > 0), 1 / b, 1)      # w_c = 1 unless the option unit is used
    p = min(P, key=lambda p: (s * b ** -p * w ** (1 - p)).sum() * (a2 * b ** p * w ** (p - 1)).sum()) if power < 0 else power; M = np.where(s > 0, b ** -p * w ** (1 - p), np.nan); l = np.log2(M); e0 = np.floor(np.nanmin(l) + 0.5); wide = np.nanmax(l) - e0
    unit = np.ceil(8 * wide / 15) / 8 if wide > 15.4 else 1.0; e = np.where(s > 0, np.clip(np.floor((np.nan_to_num(l) - e0) / unit + 0.5), 0, 15), 0); M = 2.0 ** (e0 + e * unit)
    return M, (1 / M[s > 0]).max() if o["low"] else (1 / M[s > 0]).mean(), p


def reference(prob, o, order, passes):
    """The definition with dense arrays: returns A, W; per visit, the own step and the step of the drift; per pass, the numbers of visits asked for; the power of the metric. K = 2: both rows are kept (one equation of size 2)."""
    X, y, n, K, lam = prob._X.toarray(), prob._y, prob.n, prob.K, prob.lam; d = X.shape[1]; Q = X ** 2; N = (X != 0) * 1.0; o["met"] = 1.0 if o["met"] < 0 and N.mean() > o["full"] else o["met"]; half = 2 if K == 2 else 1      # K = 2: the code keeps one row of the two, hence half of the squares
    W, J, A = (np.zeros((K, d)) for _ in range(3)); tab = np.zeros((n, K)); L = np.zeros(n); x2 = np.zeros(n); q = np.zeros(d); steps, want, k, t = [], [], 0, 0
    ms = min(n, int(o["ms"])); limit = lambda L: o["acc"] / np.sqrt(n * lam * L / hm); cols = d * n // prob._X.nnz; due = max(2 * ms, cols); far = S2 = Ls = 0.0; power = 0.0; M, hm = np.ones(d), 1.0
    def moment(rows, Q=Q):
        q = Q[rows].sum(0); return (q + (o["prior"] * q.mean() / len(rows) if len(rows) < n else 0)) / (len(rows) + (o["prior"] if len(rows) < n else 0))
    if o["met"]: M, hm, power = scales(moment(order[:ms]), moment(order[:ms], N), N[order[:ms]].mean(0), None, lam, o, 1.0 if o["met"] < 0 else o["met"])
    L0 = (0.5 if K == 2 else 1 / K) * (Q[order[:ms]] * M).sum(1).mean(); eta = min(o["first"] / L0, limit(L0)); stop = min(n, max(int(o["least"]), cols))
    for T in range(1, passes + 1):
        if T == 1: v = np.ones(n); m = n; g = eta
        else:
            if T == 2:
                c1 = min(1.0, eta * Ls / n / o["slope"]) if o["kappa"] else 1.0
                if o["met"]: old = M; M, hm, power = scales(Q.mean(0), N.mean(0), N.mean(0), (A ** 2).sum(0), lam, o, o["met"]); L *= (q @ M) / L.sum() if o["look"] else (Q.sum(0) @ M) / (Q.sum(0) @ old)
                x2 = (Q * M).sum(1)
            Lm = L.mean(); eta = min(o["slope"] * (c1 + T - 1) / Lm, limit(Lm)); v = np.clip(1 / (2 * T) + np.sqrt(1 / (4 * T * T) + L / Lm), o["fl"], o["vmax"]); m = int(o["sizes"][T - 1]); g = eta * n / m
        want.append(v.copy())
        for pos in range(m):
            i = order[k]; x = X[i]; own = eta / v[i]; y_ = own * L[i]; own *= 1 if T == 1 or not o["fit"] else max(0.5, 1 - 0.6 / max(y_, 1e-300)) if o["fit"] == 4 else (3 + y_) / (6 + y_); steps.append((own, g)); k += 1
            if T == 1: x2[i] = (Q[i] * M).sum()
            W = (W - g * M * J * (1 if T > 1 else o["jw"])) / (1 + g * lam * M); s = own * x2[i]; r = implicit(W @ x + s * tab[i], s, y[i], tab[i].copy()); e = r - tab[i]
            W = W - own * np.outer(e, M * x); J = J + np.outer(e, x) / n; tab[i] = r; t += 1; A = A + max(3 / (t + 3), min(1, 1 / (o["avg"] * n))) * (W - A); p = r.copy(); p[y[i]] += 1
            if K == 2: h = 2 * p[1] * (1 - p[1])
            else: a = np.delete(p, y[i]); u = -r[y[i]]; h = ((p[y[i]] * u) ** 2 + ((a * (1 - a)) ** 2).sum() + 2 * p[y[i]] ** 2 * (a @ a) + (a @ a) ** 2 - (a ** 4).sum()) / (p[y[i]] * u + (a * (1 - a)).sum())   # tr(C^2) / tr(C)
            L[i] = max(h * x2[i], o["mem"] * L[i])
            if T == 1:
                S2 += r @ r / half * x2[i]; Ls += L[i]; q = q + h * Q[i]
                if t >= stop:
                    if o["met"] and t >= due and t < n:
                        due = 2 * t; raw = Q[order[:t]].sum(0); old = raw @ M; M, hm, power = scales(moment(order[:t]), moment(order[:t], N), N[order[:t]].mean(0), (W ** 2).sum(0), lam, o, o["met"]); c = raw @ M / old; S2 *= c; c = (q @ M) / Ls if o["look"] else c; Ls *= c; L *= c; far = 0.0
                    far = max(far, np.sqrt((W ** 2 / M).sum() / half)); eta = min(o["kappa"] * far / np.sqrt(S2) if o["kappa"] else o["slope"] * t / Ls, limit(Ls / t)); g = eta
                    stop = min(n, t + max(min(max(int(o["least"]), int(o["part"] * t)), max(1, int(o["cap"] * n))), cols))
    return A, W, np.array(steps), want, power


def compare(prob, cfg, passes=8, seed=1):
    o = {**S.DEF, **cfg, "delta": -1.0, "dtype": 0}; n = prob.n
    out, A, W, (order, st, sizes) = S.call(prob, o, seed, [int(3.0 * passes * n)], False, log=True, passes=passes); o["sizes"] = sizes; k = int(sizes.sum()); A1, W1, st1, want, power = reference(prob, o, order, passes)
    full = (lambda a: a) if prob.K > 2 else (lambda a: np.concatenate([-a, a]))
    dA, dW = (np.abs(full(a) - b).max() / np.abs(b).max() for a, b in ((A, A1), (W, W1))); ds = np.abs(st[:k] / st1 - 1).max(); cut = np.r_[0, np.cumsum(sizes)]; bad = 0
    for T in range(passes): c = np.bincount(order[cut[T]:cut[T + 1]], minlength=n); bad += int(((c < np.floor(want[T] - 1e-9)) | (c > np.ceil(want[T] + 1e-9))).sum())
    return dA, dW, ds, bad + (power != prob._psas_power), power


CASES = [(K, n, d, ridge, units, cfg) for K, n, d in ((2, 300, 60), (2, 160, 300), (3, 300, 60), (7, 300, 40), (20, 300, 50)) for ridge in (1.1, 1e-2) for units, cfg in ((0, {}), (3, {}), (0, S.R1), (3, {"met": 1.0}), (0, {**S.R1, "met": 0.0}), (3, {"kappa": 0.0, "pmin": 1e-2, "look": 1.0, "jw": 0.5}), (1, {"unit": 0.5}), (3, {"unit": 1.0}), (3, {"full": 0.0}), (0, {"fit": 2.0, "ord": 0.0}))]


def iterates(show=True):
    worst = np.zeros(4)
    for K, n, d, ridge, units, cfg in CASES:
        dA, dW, ds, bad, p = compare(problem(K, n, d, ridge, units), cfg); worst = np.maximum(worst, (dA, dW, ds, bad))
        if show: print(f"K {K:2d} n {n} d {d} ridge {ridge:g}/n units 10^+-{units} {str(cfg):30s} power {p:g}: A {dA:.1e} W {dW:.1e}  steps {ds:.1e}  rows with a wrong number of visits {bad}", flush=True)
    assert worst[0] < 1e-10 and worst[1] < 1e-10, worst
    assert worst[2] < 1e-9 and worst[3] == 0, worst
    return worst


def spacing(show=True):
    """From the second pass on a row comes back at regular intervals of 1 / v_i of the pass, each visit moved by at most a quarter of the interval: distances between its visits inside a pass, in units of 1 / v_i (first and last visit of the pass left out: reflected at the ends)."""
    p = problem(2, 3000, 100); n = p.n; _, _, _, (order, _, sizes) = S.call(p, {"delta": -1.0, "dtype": 0}, 3, [40 * n], False, log=True, passes=12); cut = np.r_[0, np.cumsum(sizes)]; D = []
    for T in range(2, 12):
        o = order[cut[T]:cut[T + 1]]; m = len(o); c = np.bincount(o, minlength=n); at = np.argsort(o, kind="stable"); s = np.r_[0, np.cumsum(c)]
        for i in np.flatnonzero(c >= 5): D.append(np.diff(at[s[i]:s[i + 1]][1:-1]) / m * c[i])
    D = np.concatenate(D)
    if show: print(f"distances between the visits of a row, in units of 1 / v_i: mean {D.mean():.3f}, from {D.min():.2f} to {D.max():.2f} ({len(D)} distances)")
    assert abs(D.mean() - 1) < 0.05 and D.min() > 0.25 and D.max() < 1.75      # 1 -+ jit, plus what the whole number of visits in place of v_i and the ranks in place of the times change
    return D


def rows(show=True):
    """The row equation r = p(v - s r) - e_lab for steps from 1e-3 to 1e7 and margins up to 1e4: error of the equation, safe solver and fast ones."""
    r = np.random.default_rng(5); worst = {}; L = S.lib()
    for j in range(20000):
        K = int(r.choice([1, 3, 10, 20])); s = 10.0 ** r.uniform(-3, 7); v = r.standard_normal(K) * 10.0 ** r.uniform(-1, 4); lab = int(r.integers(max(K, 2))); q0 = -soft(r.standard_normal(K) * 3) if K > 1 else np.array([-r.random()])
        q0 = q0 + 1 if K == 1 and lab == 0 else q0
        if K > 1: q0 = -q0; q0[lab] -= 1
        for name, f, delta, tol in (("safe", L.row_d, -1.0, 0), ("fast, double", L.row_d, 0.3, 0), ("fast, single", L.row_s, 0.3, 0)):
            q = q0.copy(); f(K, v.ctypes.data, s, lab, q.ctypes.data, delta)
            e = q[0] - (1 / (1 + np.exp(np.clip(-2 * (v[0] - s * q[0]), -700, 700))) - lab) if K == 1 else np.abs(q + np.eye(K)[lab] - soft(v - s * q)).max()
            # distance to the solution, bounded with the slope of the equation: an error e of the equation is at most an error e / (1 + s h) of r
            h = 2 * (q[0] + lab) * (1 - q[0] - lab) if K == 1 else 0; w = abs(e) / (1 + s * h) if K == 1 else e / (1 + s * 1e-300); worst[name, K > 1] = max(worst.get((name, K > 1), 0), w)
    if show: print({f"{a}, K {'> 2' if b else '= 2'}": f"{w:.1e}" for (a, b), w in worst.items()})
    return worst


def single(show=True):
    R = []
    for K, n, d in ((2, 2000, 300), (5, 2000, 200)):
        p = problem(K, n, d); f = S.call(p, {"delta": -1.0, "dtype": 0}, 0, [80 * n], True)[0][-1, 2]; p.set_reference(f, 1e-12)
        for dt, delta in ((0, -1.0), (1, 0.3)):
            r = [next((q[0] for q in S.run_full(p, {"dtype": dt, "delta": delta}, s, 60)["points"] if q[2] <= 1e-6), np.inf) for s in range(10)]; R.append(np.median(r))
        if show: print(f"K {K}: median passes to 1e-6, double and exact {R[-2]:.4g}, single and fast {R[-1]:.4g}")
        assert abs(R[-1] / R[-2] - 1) < 0.15
    return R


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("iterates", "all"): print("largest differences (A, W, steps, wrong visits):", iterates())
    if what in ("rows",): rows()
    if what in ("spacing", "all"): spacing()
    if what in ("single", "all"): single()
    print("ok")
