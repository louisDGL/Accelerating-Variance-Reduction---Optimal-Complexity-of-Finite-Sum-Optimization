#!/usr/bin/env python3
"""Tests of the rivals: the compiled published methods (rows.{c,py}), their tuning and runs (rivals.py), and a second look at the compiled standard solvers (solvers.{c,py}, whose own tests are in test_solvers.py).
python3 test_rivals.py [rows | law | solvers | tune]          (up to twenty seconds each, one process)
rows   every method of rows.c, in every version (order, 1 or 8 rows per step, both metrics), against a plain numpy version written here from the formulas of the papers: full tables, one class per row of W also for two classes,
       the metric as a change of variables with a dense matrix (so the ridge becomes a full quadratic form), prox by a dense Newton method, the random numbers by an own xoshiro256++ in Python: same iterates;
       the solution with an exact table is a fixed point; single precision close to double
law    the draws: frequencies of the uniform, weighted and permutation orders; reads counted; timing_entry gives the reads and the gaps of `curve`, seconds that increase, stops at the target, leaves the problem unchanged
solvers  each solver against a Newton method written here in numpy, on the same two problems: same minimizer; Newton and Bohning's method: same iterates as the textbook formulas; L-BFGS: the value found by scipy's L-BFGS-B
tune   rivals.py on a small synthetic problem: the lines of the result file (choices, ten seeds, reads, end at the target); the configuration chosen for the reads is at least as good as the best of an exhaustive search of the
       grid done here run by run, without any cut; its confirmation on twenty other seeds; the same choice after a job cut in the middle; Point-SAGA refused where its table is too large; the grid extended from its edge"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for q in (HERE, HERE.parent / "bench"):
    sys.path.append(str(q))
import rows                # noqa: E402  (first: BLAS settings)
import numpy as np         # noqa: E402
import core                # noqa: E402


DAMPED = []                                                         # share a of the mean direction taken away by the metric, in the runs of `plain`


def toy(n, d, K, ridge, seed=0, sep=1.0, centred=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)) * rng.uniform(0.3, 3, d) + rng.normal(size=d) * 0.8
    X = X - X.mean(0) if centred else X
    Z = X @ (rng.normal(size=(K, d)) * sep).T
    P = np.exp(Z - Z.max(1, keepdims=True))
    y = np.array([rng.choice(K, p=q) for q in P / P.sum(1, keepdims=True)])
    y[:K] = np.arange(K)
    p = core.Problem(f"toy {n} {d} {K}", np.ascontiguousarray(X), y, ridge / n)
    W, p.path = np.zeros((K, d)), []
    for _ in range(60):                                            # Newton, dense, halved steps (Armijo 1e-4)
        f, g = p.value_and_grad(W)
        Q = softmax(X @ W.T)
        H = p.lam * np.eye(K * d)
        for a in range(K):
            for b in range(K):
                H[a * d:(a + 1) * d, b * d:(b + 1) * d] += (X * (Q[:, a] * ((a == b) - Q[:, b]))[:, None]).T @ X / n
        s, t = -np.linalg.solve(H, g.ravel()).reshape(W.shape), 1.0
        while p.objective(W + t * s) > f + 1e-4 * t * np.vdot(g, s) and t > 1e-10:
            t /= 2
        W = W + t * s
        p.path.append(W - W.mean(0))
        if -np.vdot(g, s) < 1e-30:
            break
    p.set_reference(p.objective(W), 1e-14)
    p.solution = W - W.mean(0)
    return p


def softmax(Z):
    P = np.exp(Z - Z.max(-1, keepdims=True))
    return P / P.sum(-1, keepdims=True)


# ------------------------------------------------------------------ an independent version
MASK = (1 << 64) - 1


class Xoshiro:
    def __init__(self, s):
        self.s = [int(v) for v in s]

    def next(self):
        s = self.s
        x = (s[0] + s[3]) & MASK
        out = (((x << 23) | (x >> 41)) + s[0]) & MASK
        t = (s[1] << 17) & MASK
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = ((s[3] << 45) | (s[3] >> 19)) & MASK
        return out

    def below(self, n):
        return (self.next() * n) >> 64

    def real(self):
        return (self.next() >> 11) * 2.0 ** -53


def prox_row(v, s, k):
    """r with r = softmax(v - s r) - e_k, by Newton on the K equations with a dense matrix"""
    r = np.zeros(len(v))
    size = lambda r: np.abs(r - softmax(v - s * r) + np.eye(len(v))[k]).max()
    for _ in range(200):
        p = softmax(v - s * r)
        f = r - p + np.eye(len(v))[k]
        if np.abs(f).max() < 1e-15:
            break
        step, t = np.linalg.solve(np.eye(len(v)) + s * (np.diag(p) - np.outer(p, p)), f), 1.0
        while size(r - t * step) > (1 - 0.1 * t) * size(r) and t > 1e-4:
            t /= 2
        r = r - t * step
    return r


def plain(p, cfg, seed, T, start=None):
    """The method in the variables V = W S^-T, rows z = S'x, S = D P^(1/2) (metric 1) or the identity: Euclidean geometry, regularizer h(V) = (lam/2)|V S'|^2 = tr(V H V')/2. Returns W after T visits (the first
    multiple of b at or above T gradients) and the gradients counted."""
    o = {**rows.DEF, **cfg}
    alg, b, step, c2 = o["alg"], o["b"], o["step"], o["c2"]
    X, y, n, d, K, lam = p._X, p._y, p.n, p.d, p.K, p.lam
    M = np.ones(d)
    S = np.eye(d)
    if o["metric"]:
        M = 1 / ((X ** 2).mean(0) + 4 * lam)
        u = X.mean(0) * np.sqrt(M)
        e = (u ** 2).sum()                                                                      # energy of the mean row
        u = u / np.sqrt(e)
        rest = ((X * np.sqrt(M)) ** 2).sum(1).mean() - e + n * lam / np.mean(1 / M)
        a = 1 - min(1, rest / (15 * e))
        DAMPED.append(a)
        S = np.diag(np.sqrt(M)) @ (np.eye(d) - (1 - np.sqrt(1 - a)) * np.outer(u, u))
    Z, H, E = X @ S, lam * S.T @ S, np.eye(K)[y]
    shrink = lambda V, g: np.linalg.solve(np.eye(d) + g * H, V.T).T                             # prox of g h
    x2 = (Z ** 2).sum(1)
    L = x2 / 2
    Lm, Lb, lamL, mu = L.max(), L.mean(), lam * M.max(), lam * M.min()
    seeds = np.random.SeedSequence(seed).spawn(3)[1:]
    dice, coin = (Xoshiro(q.generate_state(4, np.uint64)) for q in seeds)
    law, extra = np.full(n, 1 / n), None
    if alg == "saga_half":
        law = 0.5 / n + 0.5 * L / L.sum()
    if alg in ("spdhg", "spdhg_opt"):
        kt = np.sqrt(1 + L / (n * mu * 0.99))
        kt = kt if alg == "spdhg_opt" else np.full(n, kt.max())
        tau, sigma, theta = step / (mu * (n - 2 + kt.sum())), 1 / (2 * n * (kt - 1)) * (c2 / step), 1 - 2 / (n + kt.sum())      # mu_i = 2 n: strong convexity of (loss_i / n)*
        if alg == "spdhg_opt":
            law = (1 + kt) / (n + kt.sum())
    law = law / law.sum()
    keep, other, light, heavy = n * law, np.arange(n), [i for i in range(n) if n * law[i] < 1], [i for i in range(n) if n * law[i] >= 1]
    while light and heavy:                                                                       # alias table, as rows.c fills it (the draws must be the same)
        l, h = light.pop(), heavy[-1]
        other[l] = h
        keep[h] -= 1 - keep[l]
        if keep[h] < 1:
            light.append(heavy.pop())
    for i in light + heavy:
        keep[i] = 1
    perm, at = np.arange(n), n

    def draw():
        nonlocal at
        if alg in rows.OWN_LAW:
            i = dice.below(n)
            return i if dice.real() < keep[i] else other[i]
        if o["order"] == "draws":
            return dice.below(n)
        if at == n:
            for i in range(n - 1, 0, -1):
                j = dice.below(i + 1)
                perm[i], perm[j] = perm[j], perm[i]
            at = 0
        at += 1
        return perm[at - 1]
    V, tab, count, prob = np.zeros((K, d)), np.zeros((n, K)), 0, None
    mean = lambda: tab.T @ Z / n
    residual = lambda V, i: softmax(V @ Z[i]) - E[i]
    if alg == "svrg":
        prob = min(1.0, c2 * b / n)
    if alg == "katyusha":
        prob = min(1.0, b / n)
    wait = lambda: 1 if prob >= 1 else 1 + int(np.floor(np.log1p(-coin.real()) / np.log1p(-prob)))
    if start is not None:
        V, tab = np.linalg.solve(S, start.T).T, softmax(X @ start.T) - E
    elif prob:
        tab, count = softmax(Z @ V.T) - E, n
    if prob:
        left, ref = wait(), V.copy()
    Y, points, seen, Lline, visits = V.copy(), np.repeat(V[None], n, 0) if alg == "point_saga" else None, np.zeros(n, bool) | (start is not None), None, 0
    if alg == "point_saga":
        G = (tab[:, :, None] * Z[:, None, :] + points @ H) if start is not None else np.zeros((n, K, d))
    dual, bar = tab / n, tab / n                                                                  # y_i of SPDHG
    if alg == "da_spdhg":
        tau = step / Lm
        st = (2 * c2 / n) / (tau * x2.max() + 4 * c2 * (1 - 1 / n))
    if alg == "bs_point_saga":
        kk = (Lm + lamL) / mu
        roots = np.roots([2, -(4 * n - 6), -(2 * n * kk + 4 * n - 6), -(n * kk + n - 2)])
        g = step / (mu * max(r.real for r in roots if abs(r.imag) < 1e-9 * abs(r)))
    while count < T:
        block, new = [draw() for _ in range(b)], None
        if prob:
            left -= 1
            if left == 0:
                new = V.copy()
        i = block[0]
        if alg in ("saga", "saga_half", "svrg"):
            g = b * step * {"saga": 1 / (3 * Lm), "saga_half": (1 / Lm + 1 / Lb) / 6, "svrg": 1 / (6 * (Lm + lamL))}[alg]
            old, inc = mean(), 0
            for j in block:
                r = residual(V, j)
                inc = inc + np.outer(r - tab[j], Z[j]) / (n * law[j]) / b
                if alg != "svrg":
                    tab[j] = r
            V = shrink(V - g * (inc + old), g)
        elif alg in ("sag", "sag_ls"):
            for j in block:
                r, was = residual(V, j), tab[j].copy()
                tab[j], seen[j] = r, True
            al = b * step / (Lm + lamL)
            if alg == "sag_ls":
                Lline = (L[i] if Lline is None else Lline) * 2 ** (-1 / n)
                f = lambda v: np.log(np.exp(v - v.max()).sum()) + v.max() - v[y[i]]
                g2, v = (r ** 2).sum() * x2[i], V @ Z[i]
                while g2 > 1e-8 and f(v - x2[i] / Lline * r) > f(v) - g2 / (2 * Lline):
                    Lline *= 2
                al = step / (Lline + lamL)
            V = shrink(V - al * mean() * n / seen.sum(), al)
        elif alg == "katyusha":
            Lk = (Lm + lamL) / (step * b)
            sg, t2 = mu / Lk, 0.5
            t1 = min(0.5, c2 * np.sqrt(2 * sg / (3 * prob)))
            eta = t2 / ((1 + t2) * t1)
            x = t1 * Y + t2 * ref + (1 - t1 - t2) * V                                             # Y = z^k, V = y^k
            g = sum(np.outer(residual(x, j) - tab[j], Z[j]) for j in block) / b + mean() + x @ H
            z = (eta * sg * x + Y - eta / Lk * g) / (1 + eta * sg)
            V, Y = x + t1 * (z - Y), z
        elif alg == "point_saga":
            LL = Lm + lamL
            g = step * (np.sqrt((n - 1) ** 2 + 4 * n * LL / mu) / (2 * LL * n) - (1 - 1 / n) / (2 * LL))
            z = V + g * (G[i] - G.mean(0))
            q = shrink(Z[i][None], g)[0]
            r = prox_row(z @ q, g * Z[i] @ q, y[i])
            V = shrink(z, g) - g * np.outer(r, q)
            G[i] = (z - V) / g
        elif alg == "bs_point_saga":
            z = V + g * (np.outer(tab[i], Z[i]) - mean())
            q = shrink(Z[i][None], g)[0]
            tab[i] = prox_row(z @ q, g * Z[i] @ q, y[i])
            V = shrink(z, g) - g * np.outer(tab[i], q)
        elif alg in ("spdhg", "spdhg_opt", "da_spdhg"):
            if alg == "da_spdhg":
                si, theta = st / (2 * n * c2 * (1 / n - 2 * (1 - 1 / n) * st)), 1 / np.sqrt(1 + 2 * st)
            else:
                si = sigma[i]
            V = shrink(V - tau * bar.T @ Z, tau)
            w = dual[i] + si * (V @ Z[i])                                                         # prox of sigma f* by Moreau: w - sigma u, u = prox of loss/(n sigma) at w/sigma
            r = prox_row(w / si, 1 / (n * si), y[i])
            y1 = w - si * (w / si - r / (n * si))
            bar = dual.copy()
            bar[i] = y1 + theta / law[i] * (y1 - dual[i])
            dual[i] = y1
            if alg == "da_spdhg":
                tau, st = tau / theta, theta * st
        elif alg == "sdca":
            r = prox_row(V @ Z[i] + x2[i] / (lam * n) * tab[i], x2[i] / (lam * n), y[i])
            V = V - np.outer(r - tab[i], Z[i]) / (lam * n)
            tab[i] = r
        else:
            g = step * 4 / Lb / (1 + visits / (c2 * n))
            q = shrink(Z[i][None], g)[0]
            V = shrink(V, g) - g * np.outer(prox_row(V @ q, g * Z[i] @ q, y[i]), q)
        visits += b
        count += b
        if new is not None:
            tab, ref, left, count = softmax(Z @ new.T) - E, new, wait(), count + n
    return V @ S.T, count


def check(ok, text):
    print(("ok      " if ok else "FAILED  ") + text, flush=True)
    return int(not ok)


def versions():
    for alg in rows.CODE:
        for order in ("draws",) if alg in rows.OWN_LAW else ("draws", "passes"):
            for b in (1, 8) if alg in rows.BY_EIGHT else (1,):
                for metric in (0,) if alg == "sdca" else (0, 1):
                    yield dict(alg=alg, order=order, b=b, metric=metric)


def test_rows():
    bad, problems = test_equation(), [toy(36, 5, 2, 1.0, 1), toy(30, 6, 4, 1e-1, 2), toy(33, 4, 3, 1.0, 4, centred=True)]
    DAMPED.clear()
    lo = lambda W: W - W.mean(0)
    worst = {}
    for p in problems:
        T = 2 * p.n + 3
        for cfg in versions():
            cfg = dict(cfg, step={"sag_ls": 0.5, "isgd": 0.25}.get(cfg["alg"], 1.0), c2={"svrg": 1.0, "katyusha": 2.0, "spdhg": 2.0, "spdhg_opt": 2.0, "da_spdhg": 1.0}.get(cfg["alg"], 1.0))
            r = rows.Run(p, cfg, 3)
            r.go([T // 3, T])
            W, count = plain(p, cfg, 3, T)
            e = np.abs(lo(r.last()) - lo(W)).max() / np.abs(W).max()
            if not (e < 1e-9 and r.a.grads == count):
                print("   ", p.name, cfg, e, r.a.grads, count)
            worst[cfg["alg"]] = max(worst.get(cfg["alg"], 0), e if r.a.grads == count else np.inf)
            small = rows.Run(p, dict(cfg, single=1), 3)
            small.go([T])
            es = np.abs(lo(small.last()) - lo(W)).max() / np.abs(W).max()
            worst["single " + cfg["alg"]] = max(worst.get("single " + cfg["alg"], 0), es)
    for alg in rows.CODE:
        bad += check(worst[alg] < 1e-9, f"rows   {alg}: iterates of rows.c = plain numpy version, three problems, all versions (largest difference {worst[alg]:.1e}; single precision {worst['single ' + alg]:.1e})")
        bad += check(worst["single " + alg] < 2e-3, f"rows   {alg}: single precision near double")
    bad += check(max(DAMPED) > 0.3 and min(DAMPED) == 0 and rows.view(problems[2], 1)[4] == 0, f"rows   the metric damps the mean direction ({max(DAMPED):.2f} of it) and leaves centred columns alone")
    for p in problems:
        e = 0
        for cfg in versions():
            if cfg["alg"] == "isgd":
                continue
            r = rows.Run(p, cfg, 5, init=p.solution)
            r.go([3 * p.n])
            e = max(e, np.abs(lo(r.last()) - p.solution).max() / np.abs(p.solution).max())
        bad += check(e < 1e-7, f"rows   {p.name}: the solution with an exact table is a fixed point of all the methods but isgd (largest move {e:.1e})")
    return bad


def test_equation():
    """The row equation q = p(v - s q) - e_k alone, from any start, for any size of the step and any number of classes, against the exact solution (two classes: bisection)."""
    rng, worst, slow = np.random.default_rng(6), {0: [0.0, 0.0], 1: [0.0, 0.0]}, 0
    for K in (1, 3, 4, 6, 9, 20):
        for s in (1e-3, 0.1, 1.0, 5.0, 20.0, 150.0, 3000.0):
            for size in (0.3, 4.0, 40.0):
                v, k = size * rng.standard_normal(K), int(rng.integers(max(K, 2)))
                p = rng.dirichlet(np.ones(max(K, 2)) * 0.3)
                start = np.array([p[1] - k]) if K == 1 else p - np.eye(K)[k]
                if K == 1:
                    lo, hi = -float(k), 1.0 - k
                    for _ in range(80):
                        x = 0.5 * (lo + hi)
                        lo, hi = (lo, x) if x - 1 / (1 + np.exp(np.clip(-2 * (v[0] - s * x), -700, 700))) + k > 0 else (x, hi)
                    want = np.array([0.5 * (lo + hi)])
                else:
                    want = prox_row(v, s, k)
                    p = softmax(v - s * want)
                    slow += np.abs(want - p + np.eye(K)[k]).max() > 1e-11           # the dense method itself did not arrive: not compared
                    if np.abs(want - p + np.eye(K)[k]).max() > 1e-11:
                        continue
                for single in (0, 1):
                    q = start.copy()
                    rows.lib(single).row_step(K, v.ctypes.data, s, k, q.ctypes.data, 1e-6 if single else 1e-12)
                    j = int(s > 20)                                                  # single precision: the margins v - s q carry an error of s * 6e-8
                    worst[single][j] = max(worst[single][j], float(np.abs(q - want).max()))
    return check(worst[0][0] < 1e-11 and worst[0][1] < 1e-10 and worst[1][0] < 1e-5 and worst[1][1] < 1e-3 and slow < 10,
                 f"rows   row equation, two to 20 classes, steps 0.001 to 3,000: largest error {worst[0][0]:.1e} (steps up to 20), {worst[0][1]:.1e}; single precision {worst[1][0]:.1e}, {worst[1][1]:.1e}; {slow} cases left out")


def test_law():
    bad, p = 0, toy(40, 4, 3, 1.0, 3)
    for cfg in (dict(alg="saga"), dict(alg="saga_half"), dict(alg="saga", order="passes")):
        r = rows.Run(p, cfg, 1)
        r.a.chunk = 40
        f, buffers = np.zeros(40), []
        for _ in range(5000):
            r.lib.draw(rows.C.byref(r.a), 40)
            buffers.append(r.mem.arrays["order"][:40].copy())
            f += np.bincount(buffers[-1], minlength=40)
        want = 1 / r.keep[6] / 40 * 200000                           # rowp = 1/(n p)
        chi = float(((f - want) ** 2 / want).sum())
        if cfg.get("order") == "passes":
            bad += check(all(len(set(q)) == 40 for q in buffers) and len({tuple(q) for q in buffers[:50]}) == 50, "law    passes: every pass is a permutation, a new one each time")
        else:
            bad += check(chi < 39 + 5 * np.sqrt(78), f"law    {cfg['alg']}: frequencies of 200,000 draws (chi-square {chi:.0f} for 39 degrees of freedom)")
    p = toy(600, 12, 3, 1.0, 4)
    X, y = p._X.copy(), p._y.copy()
    for cfg in (dict(alg="point_saga", order="passes"), dict(alg="saga", b=8, step=8.0, out=1), dict(alg="svrg", step=32.0), dict(alg="spdhg_opt", metric=1), dict(alg="sdca", order="passes", single=1)):
        c = rows.curve(p, cfg, 2, stop=0, limit=60, give_up=lambda q: q[-1][3 if cfg.get("out") else 2] <= 1e-3)
        t = rows.timing_entry(p, cfg, 2, (1e-2, 1e-3), 60)
        same = [q[0] for q in c] == [q[0] for q in t] and [q[3 if cfg.get("out") else 2] for q in c] == [q[2] for q in t]
        bad += check(same and all(a[1] < b[1] for a, b in zip(t, t[1:])) and t[-1][2] <= 1e-3 < t[-2][2], f"law    timing_entry {cfg}: reads and gaps of `curve`, arrives after {t[-1][0]:.2f} reads, {1e6 * t[-1][1]:.0f} microseconds")
    bad += check(np.array_equal(X, p._X) and np.array_equal(y, p._y) and p.grads == 0, "law    the problem is unchanged")
    e = 0
    for q in (toy(301, 7, 2, 1.0, 8), p):
        for cfg in (dict(alg="saga", metric=1), dict(alg="point_saga", single=1)):
            r = rows.Run(q, cfg, 1)
            r.go([2 * q.n])
            e = max(e, *(abs(a - (q.objective(w) - q.fref) / (q.f0 - q.fref)) for a, w in zip(r.gaps(), (r.last(), r.average()))))
    bad += check(e < 1e-13, f"law    the compiled objective is the one of the harness (largest difference of the relative gaps {e:.1e})")
    return bad


def test_solvers():
    import solvers
    from scipy.optimize import minimize
    bad = 0
    for p in (toy(36, 5, 2, 1.0, 1), toy(300, 6, 4, 1e-1, 2)):
        size, centre = np.abs(p.solution).max(), lambda W: W - W.mean(0)
        for m in solvers.METHODS:
            its, clock, info = solvers.call(p, {"method": m}, 0)
            g = (p.objective(its[-1]) - p.fref) / (p.f0 - p.fref)
            e = np.abs(centre(its[-1]) - p.solution).max() / size
            bad += check(g < 1e-9 and e < 1e-3 and all(np.diff(clock) > 0), f"solvers {p.name} {m}: {len(its)} iterations, gap {g:.1e}, distance to the numpy minimizer {e:.1e}")
            if m == "newton":
                e = [np.abs(centre(a) - b).max() / size for a, b in zip(its[:4], p.path)]
                bad += check(max(e) < 1e-4, f"solvers {p.name} newton: its first four iterates are those of the numpy method (largest difference {max(e):.1e}; single precision at the start)")
        f = lambda w: (lambda v, G: (v, G.ravel()))(*p.value_and_grad(w.reshape(p.K, p.d)))
        r = minimize(f, np.zeros(p.K * p.d), jac=True, method="L-BFGS-B", options={"maxcor": 10, "ftol": 0, "gtol": 1e-9, "maxiter": 500})
        k = sum(1 for w in [solvers.call(p, {"method": "lbfgs"}, 0)[0]] for W in w if (p.objective(W) - p.fref) / (p.f0 - p.fref) > 1e-6) + 1
        seen = []
        minimize(f, np.zeros(p.K * p.d), jac=True, method="L-BFGS-B", options={"maxcor": 10, "ftol": 0, "gtol": 1e-9, "maxiter": 500}, callback=lambda w: seen.append((p.objective(w.reshape(p.K, p.d)) - p.fref) / (p.f0 - p.fref)))
        q = next(i for i, v in enumerate(seen) if v <= 1e-6) + 1
        bad += check(abs(r.fun - p.fref) < 1e-10 and abs(k - q) <= 0.25 * q + 2, f"solvers {p.name} lbfgs: {k} iterations to 1e-6, scipy's L-BFGS-B {q}")
    return bad


def test_tune():
    import shutil
    import tempfile
    import rivals
    bad, p, folder = 0, toy(240, 5, 3, 1.0, 6), Path(tempfile.mkdtemp(prefix="rivals_"))
    p.name, p.suite, p.b = "toy", "toys", 32
    names = ["pub_sdca", "pub_point_saga", "pub_point_sagaP"]
    try:
        old = rivals.EFFORT
        rivals.EFFORT = ((1e9, {"level": 0, "keep": 4, "rounds": 2, "confirm": 2}),)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            rivals.cell(p, "main", names, folder, 1)
        lines = lambda d: [json.loads(x) for x in (d / "rivals.jsonl").read_text().splitlines()]
        L = {(x["method"], x["choice"]["target"], x["choice"]["unit"]): x for x in lines(folder)}
        ok = len(L) == len(lines(folder)) == 18 and {k[0] for k in L} == set(names)
        for (m, g, u), x in L.items():
            z = float(x["cfg"]["metric"])
            ok &= [r["seed"] for r in x["runs"]] == list(range(10, 20)) and x["point_columns"][0] == "passes" and x["track"] == "tuned"
            for r in x["runs"]:
                q = r["points"]
                ok &= all(v[5] == z and v[0] + z <= 100 + 1e-9 for v in q) and all(v[2] > g for v in q[:-1]) and all(a[0] < b[0] for a, b in zip(q, q[1:])) and (q[-1][2] <= g) == (r["status"] == f"stopped: reached {g:g}")
            ok &= u == "seconds" or not x["cfg"]["single"]
        bad += check(ok, "tune   18 lines (3 methods x 3 gaps x 2 units), ten seeds, reads with their charge, every run ends at its gap, double precision for the reads")
        ok, text = True, ""
        for m in names[1:]:
            best = {g: np.inf for g in rivals.TARGETS}
            for c in rivals.grid(m, p.n, p.d, p.K):
                h = []
                for seed in range(7):
                    q = rows.curve(p, c, seed, stop=1e-6)
                    h.append([[next((v[0] for v in q if v[2 + o] <= g), np.inf) for o in (0, 1)] for g in rivals.TARGETS])
                h = np.array(h)
                for i, g in enumerate(rivals.TARGETS):
                    best[g] = min([best[g]] + [np.median(h[:, i, o]) for o in (0, 1) if np.isfinite(h[:, i, o]).all()])
            for g in rivals.TARGETS:
                mine = L[(m, g, "passes")]["tuning"]["first_median"]
                ok &= mine <= best[g] + 1e-9
                text += f" {m} {g:g}: {mine:g} against {best[g]:g};"
        bad += check(ok, "tune   reads on the seven tuning seeds, best tuned configuration against an exhaustive search of the grid:" + text)
        again = folder / "again"
        w = rivals.Work(folder / ".x.work")
        import gzip
        runs = next(x["runs"] for x in map(json.loads, gzip.decompress((folder / "rivals.tuning.gz").read_bytes()).decode().splitlines()) if x["method"] == "pub_point_saga")
        every = [(r[0], r[1], r[2]) for x in map(json.loads, gzip.decompress((folder / "rivals.tuning.gz").read_bytes()).decode().splitlines()) for _, q in x["runs"] for r in q.values()]
        ok = all((h[t][o] is not None) == (low[o] <= g) for h, _, low in every for t, g in enumerate(rivals.TARGETS) for o in (0, 1) if abs(low[o] / g - 1) > 1e-2)
        both = sum(h[2][0] is not None and h[2][0] == h[2][1] for h, _, _ in every)
        bad += check(ok and both > 0, f"tune   every arrival is recorded, in {len(every)} tuning runs; {both} of them end when both outputs reach the last gap at the same checkpoint")
        ok = not {int(s) for x in map(json.loads, gzip.decompress((folder / "rivals.tuning.gz").read_bytes()).decode().splitlines()) for _, q in x["runs"] for s in q} & set(rivals.SEEDS)
        for t, g in enumerate(rivals.TARGETS):                                            # Point-SAGA, in reads: the choice against the five first ones, both read again from the runs
            find = lambda q, o, seeds: [q[str(s)][0][t][o] if str(s) in q and q[str(s)][0][t][o] is not None else np.inf for s in seeds]  # noqa: E731
            low = lambda q, o: np.mean([np.log(q[str(s)][2][o]) for s in range(7) if str(s) in q])  # noqa: E731
            seven = sorted((np.median(v), low(q, o), i, o) for i, (c, q) in enumerate(runs) for o in (0, 1) if not c["single"] for v in [find(q, o, range(7))] if max(v) < np.inf)[:rivals.AROUND]
            wide = [find(runs[i][1], o, range(20, 40)) for _, _, i, o in seven]
            best = min([(max(0, sum(np.isinf(v)) - 4), np.median(v)) for v in wide], default=(0, np.inf))
            x = L[("pub_point_saga", g, "passes")]["tuning"]
            ok &= not seven or (x["seeds"] == 20 and (max(0, x["absent"] - 4), x["median"]) <= (best[0], best[1] + 1e-9) and x["first_median"] == seven[0][0])
        bad += check(ok, "tune   the choice is confirmed on twenty other seeds, at least as good there as the five first configurations of the seven seeds; the reporting seeds are never used")
        again.mkdir()
        half = [json.dumps([rivals.key(c), {s: {"hits": r[0], "end": r[1], "low": r[2]} for s, r in q.items()}]) for c, q in runs[:len(runs) // 2]]
        (again / ".pub_point_saga.toy.main.work").write_text("\n".join(half) + "\n[\"cut")
        with contextlib.redirect_stdout(io.StringIO()):
            rivals.cell(p, "main", ["pub_point_saga"], again, 1)
        M = {(x["choice"]["target"], x["choice"]["unit"]): x for x in lines(again)}
        ok = all(abs(M[(g, "passes")]["tuning"]["first_median"] - L[("pub_point_saga", g, "passes")]["tuning"]["first_median"]) < 0.26 for g in rivals.TARGETS) and not list(again.glob(".*.work"))
        bad += check(ok, "tune   a job that was cut goes on with the runs already made and chooses as well")
        with contextlib.redirect_stdout(io.StringIO()):
            rivals.cell(p, "main", ["pub_point_saga", "pub_bs_point_saga"], again, 1)
        M = lines(again)
        q = [r["points"] for x in M if x["method"] == "pub_bs_point_saga" for r in x["runs"]]
        ok = [x["method"] for x in M] == ["pub_point_saga"] * 6 + ["pub_bs_point_saga"] * 6 and max(map(len, q)) <= 4 and all(x["summary"] == rivals.summary(x["runs"], x["choice"]["target"]) for x in M)
        bad += check(ok, "tune   what has its lines is not run again; one file for all the methods; at most four checkpoints kept for the methods outside the main table")
        rivals.TABLE, keep = 100, rivals.TABLE
        with contextlib.redirect_stdout(io.StringIO()):
            rivals.cell(p, "ill", ["pub_point_saga"], again, 1)
        rivals.TABLE = keep
        x = [q for q in lines(again) if q["lam_name"] == "ill"]
        bad += check(len(x) == 6 and all("not applicable" in q["error"] for q in x), "tune   Point-SAGA is not run where its table is too large, and the lines say so")
        rivals.EFFORT = old
        c = rivals.cfg("saga", "passes", 1, 512.0, 1.0, 0)
        e = rivals.beyond(c, [rivals.cfg("saga", "passes", 1, 2.0 ** k, 1.0, 0) for k in range(10)])
        bad += check([q["step"] for q in e] == [1024.0, 2048.0, 4096.0], "tune   the grid goes on beyond its edge")
        big, small = (82800, 1025, 46), (5000, 60, 10)
        out = {m for m in rows.METHODS if rivals.left_out(*big, m)}
        bad += check(out == {"pub_point_saga", "pub_point_sagaP"} | {m for m in rivals.OTHERS if m[-1] == "P"} and not any(rivals.left_out(*small, m) for m in rows.METHODS) and not any(rivals.estimate(*big, m) for m in out),
                     f"tune   what is not run on the largest tasks: {len(out)} names of {len(rows.METHODS)}")
        levels = [rivals.effort(*z)["level"] for z in ((5000, 60, 10), (63000, 785, 10), (82800, 1025, 46))]
        bad += check(levels == [0, 1, 2] and all(len({rivals.key(c) for c in rivals.grid(m, *z)}) == len(rivals.grid(m, *z)) for m in rows.METHODS for z in ((5000, 60, 10), (82800, 1025, 46))), "tune   three levels of effort, no configuration twice")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return bad


def main():
    what, bad, t = sys.argv[1:] or ["rows", "law", "solvers", "tune"], 0, time.time()
    if "rows" in what:
        bad += test_rows()
    if "law" in what:
        bad += test_law()
    if "solvers" in what:
        bad += test_solvers()
    if "tune" in what:
        bad += test_tune()
    print(f"failures: {bad} ({time.time() - t:.0f} s)")
    return bad


if __name__ == "__main__":
    sys.exit(main() > 0)
