"""Made-up problems whose difficulty is chosen, for the checks and for the laws of growth.

    "made:n=2000,d=30,K=4,cond=1e4,seed=0"      also: sparse=1 (one entry in ten), scales=1 (columns of very different sizes), twins=1 (each row twice)

The covariance of the features has eigenvalues that decrease geometrically from 1 to 1/cond in random directions; the labels are drawn from a softmax model;
the ridge is (mean of |x|^2)/2 divided by cond. `cond` is therefore the ratio of the largest curvature of a row to the ridge, up to a constant."""
import functools
import math
import statistics

import numpy as np

import engine

INF = float("inf")
FIELDS = {"n": 1000, "d": 20, "K": 3, "cond": 1e3, "seed": 0, "sparse": 0, "scales": 0, "twins": 0}


def problem(name):
    z = dict(FIELDS)
    for x in name.partition(":")[2].split(","):
        k, _, v = x.partition("=")
        if k not in FIELDS:
            raise ValueError(f"{name}: unknown field {k}; known: {', '.join(FIELDS)}")
        z[k] = type(FIELDS[k])(float(v))
    X, y, lam = _data(tuple(sorted(z.items())))
    p = engine.linear(name, X, y, lam)
    p.set_reference(*_reference(tuple(sorted(z.items())))[:2])
    return p


@functools.lru_cache(None)
def _data(items):
    z = dict(items)
    n, d, K, r = z["n"], z["d"], z["K"], np.random.default_rng(1000 + z["seed"])
    m = n // 2 if z["twins"] else n
    e = z["cond"] ** (-np.arange(d) / max(1, d - 1))
    if z["sparse"]:
        import scipy.sparse as sp
        X = r.standard_normal((m, d)) * (r.random((m, d)) < 0.1) * np.sqrt(10 * e)
        X[X.any(axis=1) == 0, 0] = 1.0
    else:
        X = (r.standard_normal((m, d)) * np.sqrt(e)) @ np.linalg.qr(r.standard_normal((d, d)))[0].T
    if z["scales"]:
        X *= 10.0 ** r.uniform(-2, 1, d)
    W = r.standard_normal((K, d)) / np.sqrt((X * X).mean(axis=0) + 1e-12) / math.sqrt(d) * 2.0
    Z = X @ W.T + r.gumbel(size=(m, K))
    y = Z.argmax(axis=1)
    y[:K] = np.arange(K)                                    # every class has a row
    if z["twins"]:
        X, y = np.concatenate([X, X]), np.concatenate([y, y])
    lam = float((X * X).sum(axis=1).mean() / 2 / z["cond"])
    return (sp.csr_matrix(X) if z["sparse"] else np.ascontiguousarray(X)), y, lam


@functools.lru_cache(None)
def _reference(items):
    X, y, lam = _data(items)
    r = engine.core.reference(engine.linear("made", X, y, lam), max_seconds=60, log=lambda *a: None)
    return r["fref"], r["cert"], r["W"]


# ------------------------------------------------------------------ laws of growth
CONDS, SIZES, GAP = (1e2, 1e3, 1e4, 1e5), (300, 1000, 3000), 1e-6


def slope(x, y):
    """Slope of log y against log x over the points that arrived; None with fewer than two."""
    v = [(math.log(a), math.log(b)) for a, b in zip(x, y) if b < INF]
    if len(v) < 2 or max(a for a, _ in v) == min(a for a, _ in v):
        return None
    mx, my = (statistics.mean(c) for c in zip(*v))
    return sum((a - mx) * (b - my) for a, b in v) / sum((a - mx) ** 2 for a, _ in v)


def laws(method):
    """Passes to 1e-6 when the conditioning grows (n = 1000), and when n grows (cond = 100), far beyond the usual budget: a law needs runs that arrive."""
    budget = 3000.0
    a = [f"made:n=1000,d=20,K=3,cond={c:g},seed={s}" for c in CONDS for s in (0, 1)]
    b = [f"made:n={n},d=20,K=3,cond=1e2,seed={s}" for n in SIZES for s in (0, 1)]
    out = {}
    others = [m for m in ("saga", "lkatyusha", "lbfgs") if m != method.name]
    for m in [method] + [engine.find(x) for x in others]:
        r = engine.evaluate(m, a + b, (0, 1), budget=budget, limit=60.0, pace=False)
        cost = {t: statistics.median([engine.cost(x, GAP, budget=budget) for x in v["runs"]]) for t, v in r.items()}
        out[m.label] = [min(cost[t] for t in a[2 * i:2 * i + 2]) for i in range(len(CONDS))], [min(cost[t] for t in b[2 * i:2 * i + 2]) for i in range(len(SIZES))]
        for e in {x.get("error") for v in r.values() for x in v["runs"] if x["status"] == "error"}:
            print(f"{m.label}: {e}")
    f = lambda x: "never" if x == INF else f"{x:.3g}"                      # noqa: E731
    g = lambda x: "   ?" if x is None else f"{x:+.2f}"                     # noqa: E731
    print(f"Passes to a gap of 1e-6 on made-up problems (d = 20, K = 3, at most {budget:g} passes)\n")
    print(f"{'':24}" + "".join(f"{'cond ' + format(c, 'g'):>12}" for c in CONDS) + f"{'slope':>8}  |" + "".join(f"{'n ' + str(n):>9}" for n in SIZES) + f"{'slope':>8}")
    star = False
    for k, (u, v) in out.items():
        a = slope(CONDS[1:], u[1:])
        low = a is None and slope(CONDS, u) is not None      # too few runs arrive on the hard side: the slope of all the points
        star = star or low
        print(f"{k[:24]:24}" + "".join(f"{f(x):>12}" for x in u) + f"{g(slope(CONDS, u) if low else a) + '*' * low:>8}  |" + "".join(f"{f(x):>9}" for x in v) + f"{g(slope(SIZES, v)):>8}")
    if star:
        print("* from cond 100 on: fewer than two of the harder problems are solved.")
    print("\nThe first slope is the exponent of the conditioning from 1e3 on: 1 for a method without acceleration, 1/2 for an accelerated one, near 0 for one that uses the curvature"
          "\n(theory, worst case, once cond exceeds n). The second is the exponent of n in passes: 0 when a pass over more rows costs as many passes, -1 when the number of rows read does not depend on n.")
