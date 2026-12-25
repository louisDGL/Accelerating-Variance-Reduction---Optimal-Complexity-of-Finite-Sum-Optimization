#!/usr/bin/env python3
"""Checks of the compiled ct_adam12 (ct12.c, ct12.py) against the numpy engine (adam/bench/methods/_ct_adam12.py). About a minute.
    python3 adam/recognized/test_ct12.py [cells | laws | all]
cells: with numpy's random stream, 24 problems (K = 2, 3, 7, 26; d = 1 to 300; d > n; n = 100 to 60,000; rows of equal and of very unequal lengths; both ridges): at every
       update the same rows are read, the same number of weights is paid, and the iterates agree up to rounding.
laws:  with the generator in C, medians over ten seeds of the counted passes to 1e-3 and 1e-6 against numpy's.
TWO DIFFERENCES WITH THE ENGINE, neither changes a law. (1) Exact below: `probabilities` gives back the probabilities computed by the last call of `residuals`, not
residual + 1 (a probability of the label below 1e-16 is lost there, and its logarithm becomes log 1e-300). (2) Sorted below: the rows out of date are taken in increasing
order before they are shuffled (the order of argpartition is an accident of numpy)."""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bench"), str(HERE.parent / "bench" / "methods")]
import ct12                # noqa: E402  (first: BLAS settings)
import numpy as np         # noqa: E402
import core                # noqa: E402
import _ct_adam12 as engine  # noqa: E402


class Exact(core.Problem):
    """Same data, same charges; the probabilities behind the last residuals are kept."""

    def residuals(self, W, idx):
        Xb = self._block(idx)
        self.grads += len(idx)
        self._P = core.softmax_rows(Xb @ W.T)
        R = self._P.copy()
        R[np.arange(len(idx)), self._y[idx]] -= 1.0
        return R

    def probabilities(self, Rb, idx=None):
        return self._P.copy()


def sorted_shape(prob, d_cholesky=None):
    base = engine.shape(prob) if d_cholesky is None else (engine.Wide if (prob.K - 1) * prob.d > d_cholesky else engine.Dense)

    class Sorted(base):
        def out_of_date(self, most):
            return np.sort(super().out_of_date(most))

        def rows(self):
            new, other = super().rows()
            self.log.append(np.concatenate([new, other]))
            return new, other
    Sorted.log = []
    return Sorted


class Rec:
    """What the engine needs of a recorder; keeps the iterates."""
    stop = False

    def __init__(self, prob, budget):
        self.prob, self.limit, self.W, self.paid = prob, budget * prob.n, [], []
        prob.grads, prob.matrix = 0, 0.0

    def room(self, c):
        return self.prob.grads + c <= self.limit

    def note_memory(self, x):
        pass

    def after_update(self, W):
        self.W.append(W)
        self.paid.append(self.prob.matrix)


def numpy_trace(prob, seed, budget, config=None):
    rec = Rec(prob, budget)
    table = sorted_shape(prob, (config or {}).get("d_cholesky"))
    table = table(prob, seed, rec, {k: v for k, v in (config or {}).items() if k in engine.DEFAULT})
    table.log.clear()
    first = prob.matrix
    engine.adam(prob, rec, table)
    return {"rows": table.log, "W": np.array(rec.W), "paid": np.round((np.array(rec.paid) - first) * prob.n), "travel": table.travel, "stats": table.report()}


def make(n, d, K, seed=0, lam=1.0, heavy=0.0, sep=1.0, sparse=0.0):
    """Gaussian features (mixed with a common factor), labels of a softmax model; heavy: exponent of random lengths of the rows; sparse: share of zeros."""
    rng = np.random.default_rng(1000 + seed)
    X = rng.standard_normal((n, d)) + 0.5 * rng.standard_normal((n, 1))
    if sparse:
        X[rng.random((n, d)) < sparse] = 0.0
    if heavy:
        X *= np.exp(heavy * rng.standard_normal((n, 1)))
    X = np.ascontiguousarray(X / np.sqrt((X * X).mean(0) + 1e-300))
    Z = X @ (sep * rng.standard_normal((d, K)) / np.sqrt(d)) + rng.gumbel(size=(n, K))
    y = Z.argmax(1)
    y[:K] = np.arange(K)
    return Exact(f"n{n} d{d} K{K}" + (f" heavy {heavy}" if heavy else "") + (f" zeros {sparse}" if sparse else "") + (f" ridge {lam:g}/n" if lam != 1 else ""), X, y, lam / n)


CELLS = [dict(n=100, d=1, K=2), dict(n=100, d=8, K=2), dict(n=100, d=300, K=2), dict(n=600, d=8, K=2, lam=0.01), dict(n=1000, d=50, K=2, heavy=1.0), dict(n=2500, d=300, K=2),
         dict(n=5000, d=8, K=2, sep=8.0), dict(n=20000, d=50, K=2, heavy=0.7, lam=0.01), dict(n=60000, d=8, K=2, sep=3.0), dict(n=60000, d=1, K=2), dict(n=100, d=8, K=3), dict(n=500, d=50, K=3, lam=0.01),
         dict(n=3000, d=8, K=3, heavy=1.0), dict(n=20000, d=8, K=3, sep=5.0), dict(n=400, d=8, K=7), dict(n=2000, d=50, K=7, sparse=0.7), dict(n=10000, d=8, K=7, lam=0.01), dict(n=1500, d=1, K=7),
         dict(n=800, d=8, K=26), dict(n=6000, d=8, K=26, heavy=0.7), dict(n=1200, d=50, K=26), dict(n=300, d=300, K=7), dict(n=1000, d=300, K=7, lam=0.01), dict(n=1500, d=1100, K=2)]


def cells(which=None, passes=6):
    bad = 0
    for i, c in enumerate(CELLS):
        if which is not None and i not in which:
            continue
        p = make(**c)
        bud = passes if p.n * p.d * p.K < 2e7 and p.n < 50000 else 3
        t0 = time.perf_counter()
        A = numpy_trace(p, 5, bud, c.get("config"))
        t1 = time.perf_counter()
        B = ct12.trace(p, None, 5, bud)
        t2 = time.perf_counter()
        m, first = min(len(A["rows"]), len(B["rows"])), None
        for u in range(m):
            if not np.array_equal(np.sort(A["rows"][u]), np.sort(B["rows"][u])) or A["paid"][u] != B["paid"][u]:
                first = u
                break
        q = m if first is None else first
        err = max((np.abs(A["W"][u] - B["W"][u]).max() / max(np.abs(A["W"][u]).max(), 1e-300) for u in range(q)), default=np.nan)
        ok = first is None and len(A["rows"]) == len(B["rows"])
        bad += not ok
        print(f"{i:2d} {p.name:32s} updates {len(A['rows']):5d} {len(B['rows']):5d}  " + ("same rows, same payments" if ok else f"DIFFERS at update {first}") +
              f"  largest relative difference of W {err:.1e}  seconds {t1 - t0:.2f} {t2 - t1:.3f}", flush=True)
    return bad


LAWS = [dict(n=600, d=8, K=2), dict(n=1000, d=50, K=2, heavy=1.0), dict(n=5000, d=8, K=2, sep=8.0), dict(n=2500, d=100, K=2), dict(n=1500, d=8, K=3, heavy=0.7), dict(n=1000, d=8, K=7), dict(n=2000, d=20, K=5, sparse=0.7)]


def passes_to(prob, T, targets=(1e-3, 1e-6)):
    """Counted passes (rows read for a gradient and weights paid; the first sample, the same number for both, is left out) at the first update at or below each target."""
    cost, W, out = (np.cumsum([len(r) for r in T["rows"]]) + T["paid"][:len(T["rows"])]) / prob.n, T["W"], []
    X, y, at = prob._X, prob._y, np.arange(prob.n)

    def gap(w):
        Z = X @ w.T
        m = Z.max(1)
        return ((m + np.log(np.exp(Z - m[:, None]).sum(1)) - Z[at, y]).mean() + 0.5 * prob.lam * (w * w).sum() - prob.fref) / (prob.f0 - prob.fref)
    u = 0
    for g in targets:
        while u < len(W) and not gap(W[u]) <= g:
            u += 1
        out.append(float(cost[u]) if u < len(W) else np.inf)
    return out


def laws(problems_=None, seeds=range(10), budget=11, show=True):
    """Medians over the seeds of the passes to 1e-3 and 1e-6: numpy engine, C with its own generator (single-precision table), and their ratio."""
    import problems
    R = []
    for p in problems_ if problems_ is not None else [make(**c) for c in LAWS]:
        if p.fref is None:
            r = problems.full_newton(p, np.zeros((p.K, p.d)), log=lambda *a: None)
            p.set_reference(r["fref"], r["cert"])
        A = np.median([passes_to(p, numpy_trace(p, s, budget)) for s in seeds], axis=0)
        B = np.median([passes_to(p, ct12.trace(p, None, s, budget, perm="c", exact=False)) for s in seeds], axis=0)
        R.append(B / A)
        if show:
            print(f"{p.name:32s} 1e-3: numpy {A[0]:6.2f} C {B[0]:6.2f} ratio {B[0] / A[0]:.3f}   1e-6: numpy {A[1]:6.2f} C {B[1]:6.2f} ratio {B[1] / A[1]:.3f}", flush=True)
    G = np.exp(np.mean(np.log(R), axis=0))
    print(f"geometric means of the ratios: {G[0]:.3f} {G[1]:.3f}; medians further than 5 % from numpy's: {int((np.abs(np.array(R) - 1) > 0.05).sum())} of {2 * len(R)}")
    return R


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("cells", "all"):
        ids = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None
        print("cells that differ:", cells(ids))
    if what in ("laws", "all"):
        laws()
