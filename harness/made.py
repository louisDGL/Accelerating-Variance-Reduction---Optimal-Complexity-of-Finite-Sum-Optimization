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
CONDS, SIZES, GAP, MOST = (1e2, 1e3, 1e4, 1e5, 1e6, 1e7), (300, 1000, 3000), 1e-6, 3000.0
PROBLEMS, SEEDS = (0, 1, 2), (0, 1)


def slope(x, y):
    """Slope of log y against log x over the points that arrived; None with fewer than two."""
    v = [(math.log(a), math.log(b)) for a, b in zip(x, y) if b < INF]
    if len(v) < 2 or max(a for a, _ in v) == min(a for a, _ in v):
        return None
    mx, my = (statistics.mean(c) for c in zip(*v))
    return sum((a - mx) * (b - my) for a, b in v) / sum((a - mx) ** 2 for a, _ in v)


def bound(cond, n):
    """Passes that the theorem of the Adam report allows RampSAGA for the gap 1e-6, once its step has grown: (1 + sqrt(1 + kappa))/2 x log(1e6), with kappa = L/(n x ridge) and L = mean |x|^2 / 2,
    that is kappa = cond/n."""
    return 0.5 * (1 + math.sqrt(1 + cond / n)) * math.log(1 / GAP)


def laws(method, as_json=False, tell=None):
    """Passes to 1e-6 when the conditioning grows (n = 1000), and when n grows (cond = 100), far beyond the usual budget: a law needs runs that arrive."""
    import json
    name = lambda n, c, s: f"made:n={n},d=20,K=3,cond={c:g},seed={s}"      # noqa: E731
    cells = [(1000, c) for c in CONDS] + [(n, 1e2) for n in SIZES if n != 1000]
    others = [m for m in ("saga", "lkatyusha", "lbfgs") if m != method.name]
    methods, out = [method] + [engine.find(x) for x in others], {}
    jobs = [(m, name(n, c, s), "main", (seed,)) for m in methods for n, c in cells for s in PROBLEMS for seed in SEEDS]
    got = engine.run_jobs(jobs, budget=MOST, limit=60.0, tell=tell)
    for m in methods:
        out[m.label] = {}
        for n, c in cells:                              # median of the problems of the median over the seeds
            runs = [[r for (rs, _), j in zip(got, jobs) if j[0] is m and j[1] == name(n, c, s) for r in rs] for s in PROBLEMS]
            out[m.label][n, c] = statistics.median(statistics.median(engine.cost(r, GAP, budget=MOST) for r in x) for x in runs)
        for e in sorted({r["error"] for (rs, _), j in zip(got, jobs) if j[0] is m for r in rs if r["status"] == "error"}):
            print(f"{m.label}: {e}")
    if as_json:
        print(json.dumps({"gap": GAP, "at most": MOST, "bound": {f"{c:g}": round(bound(c, 1000), 1) for c in CONDS},
                                 "passes": {k: [{"n": n, "cond": c, "passes": None if x == INF else round(x, 3)} for (n, c), x in v.items()] for k, v in out.items()}}))
    f = lambda x: "never" if x == INF else f"{x:.3g}" if x < 1000 else f"{x:.0f}"      # noqa: E731
    first = out[method.label]
    said = "passes to 1e-6 at cond 1e2 to 1e7 " + ", ".join(f(first[1000, c]) for c in CONDS)
    if as_json:
        return said
    g = lambda x: "?" if x is None else f"{x:+.2f}"                        # noqa: E731
    print(f"Passes to a gap of 1e-6 on made-up problems (d = 20, K = 3; median of {len(PROBLEMS)} problems with {len(SEEDS)} seeds each; never: not within {MOST:g} passes)\n")
    print(f"{'n = 1000, conditioning':24}" + "".join(f"{c:>9.0e}" for c in CONDS) + f"{'slope':>8}  |  {'cond = 100, n':13}" + "".join(f"{n:>7}" for n in SIZES) + f"{'slope':>8}")
    star = False
    for k, v in out.items():
        u, w = [v[1000, c] for c in CONDS], [v[n, 1e2] for n in SIZES]
        hard = [(c, x) for c, x in zip(CONDS, u) if c >= 1e4 and x < INF]          # kappa = cond/n from 10 on: below, the number of rows decides, not the conditioning
        a = slope(*zip(*hard)) if len(hard) > 1 else None
        low = a is None and slope(CONDS, u) is not None
        star = star or low
        print(f"{k[:24]:24}" + "".join(f"{f(x):>9}" for x in u) + f"{g(slope(CONDS, u) if low else a) + '*' * low:>8}  |  {'':13}" + "".join(f"{f(x):>7}" for x in w) + f"{g(slope(SIZES, w)):>8}")
    print(f"{'theorem for RampSAGA':24}" + "".join(f"{f(bound(c, 1000)):>9}" for c in CONDS) + f"{g(slope([c for c in CONDS if c >= 1e4], [bound(c, 1000) for c in CONDS if c >= 1e4])):>8}  |  {'':13}"
          + "".join(f"{f(bound(1e2, n)):>7}" for n in SIZES))
    if star:
        print("* over all the points that arrive: fewer than two of the harder problems are solved.")
    print("\nThe first slope is the exponent of the conditioning from 1e4 on (ten times n): 1 for a method without acceleration, 1/2 for an accelerated one, near 0 for one that uses the curvature."
          "\nThe second is the exponent of n in passes: 0 when a problem with more rows costs as many passes, -1 when the number of rows read does not depend on n.")
    return said
