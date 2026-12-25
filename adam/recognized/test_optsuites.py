#!/usr/bin/env python3
"""Tests of optsuites.py (suites F and G), on opened problems only.

  python3 adam/recognized/test_optsuites.py                       # interface, lock, sizes, formulas (about one minute)
  python3 adam/recognized/test_optsuites.py sklearn NAMES         # suite F: scikit-learn with C = 1/lambda, no intercept, against our reference value
                                                                  # (made and stored by problems.py when it is missing)
  python3 adam/recognized/test_optsuites.py accuracy [NAMES] [--seeds N] [--linear]      # suite G: tuned Adam with the published settings against the
                                                                  # published final training accuracy; workers: all the cores given to the process
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import problems  # noqa: E402  (first: it sets one BLAS thread)

if "optsuites" not in problems.SUITE_MODULES:
    problems.SUITE_MODULES += ("optsuites",)
import numpy as np  # noqa: E402

import core  # noqa: E402
import optsuites as o  # noqa: E402

OPENED = [n for n, t in o.TASKS.items() if t["status"] == "opened"]
GRID = range(-14, 3)                       # steps 2^e of tuned Adam: "a power-of-two grid" (Schedule-Free), limits ours


def refused(f, *a):
    try:
        f(*a)
    except RuntimeError as e:
        return "refused" in str(e)
    return False


def plain_adam(prob, lr, seed, epochs, b):
    """Second writing of train_adam, with the counted primitives of the harness and without the in-place updates."""
    rng, W, m, v, t = np.random.default_rng(seed), np.zeros((prob.K, prob.d)), 0.0, 0.0, 0
    for e in range(epochs):
        p = rng.permutation(prob.n)
        for i in np.split(p, range(b, prob.n, b)):
            g = prob.backproject(prob.residuals(W, i), i) / len(i) + prob.lam * W
            t += 1
            m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
            a = lr / 10 ** ((e >= 0.6 * epochs) + (e >= 0.8 * epochs) + (e >= 0.95 * epochs))
            W = W - a * m / (1 - 0.9 ** t) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W


def interface():
    assert len(o.TASKS) == 21 and len(OPENED) == 12
    for n, t in o.TASKS.items():
        assert problems.meta(n)["suite"] == t["suite"] in ("bopt", "dad")
        if t["status"] == "fresh":
            for f in (o.build, problems.fetch, problems.data, o.checksum):
                assert refused(f, n), "not refused: %s %s" % (f.__name__, n)
            assert t["sha256"] is None and refused(o.raw, t["file"])
    print("lock: %d fresh problems refused by build, raw, checksum, fetch and data" % (len(o.TASKS) - len(OPENED)))
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    for n in OPENED:
        t0, d, e = time.time(), problems.data(n), o.TASKS[n]["expected"]
        X, y = d["X"], d["y"]
        assert (X.shape[0], X.shape[1], y.max() + 1) == (e["n"], e["d"], e["K"]), n
        dense, c = isinstance(X, np.ndarray), np.bincount(y)
        msg = "%-22s n %6d d %7d K %2d, class sizes %d to %d, %s" % (n, *X.shape, len(c), c.min(), c.max(), "dense" if dense else "CSR")
        if n.startswith("bopts_"):
            R = o.build(n.replace("bopts_", "bopt_"))["X"]
            mean = np.asarray(R.mean(axis=0)).ravel()
            sq = np.asarray((R * R if dense else R.multiply(R)).mean(axis=0)).ravel()
            var = np.where(sq > 0, sq - mean ** 2, 0)
            sd = np.where(var > 1e-14 * sq, np.sqrt(np.maximum(var, 0)), 1.0)
            v = rng.normal(size=X.shape[1])
            a, b = X @ v, R @ (v / sd)
            assert np.abs(a - b).max() < 1e-9 * np.abs(a).max(), n
        if n.startswith("bopt"):                    # the binary loss of the source and ours: same value
            w = rng.normal(size=X.shape[1]) * 0.1 / np.sqrt(np.asarray((X * X if dense else X.multiply(X)).sum(axis=1)).max())
            prob = core.Problem(n, X, y, o.TASKS[n]["lams"]["l10"](len(y)))
            theirs = np.logaddexp(0, -(2 * y - 1) * (X @ w)).sum() + 10 / 2 * w @ w
            assert abs(prob.objective(o.binary_to_softmax(w)) - theirs / len(y)) < 1e-12, n
        print(msg + ", %.1f s" % (time.time() - t0), flush=True)
    prob = problems.load("dad_pendigits", "none", need_ref=False)
    assert prob.lam == 0 and prob.b == 16 and prob.fref is None and abs(prob.f0 - np.log(10)) < 1e-12
    assert (prob._X[:, -1] == 1).all()
    for lam in ("none", "main"):
        prob = problems.load("dad_pendigits", lam, need_ref=False)
        A, B = o.train_adam(prob, 2 ** -9, 3, epochs=5), plain_adam(prob, 2 ** -9, 3, 5, 16)
        assert np.abs(A - B).max() < 1e-9 * np.abs(B).max(), "train_adam"
    assert o.accuracy(prob, A) == np.mean([np.argmax(A @ x) == c for x, c in zip(prob._X, prob._y)])
    X = rng.normal(size=(60, 200))                 # made-up data: row_newton against the reference method of the harness
    prob = core.Problem("made up", X, (X[:, 0] + rng.normal(size=60) > 0).astype(int), 1e-3)
    r, h = o.row_newton(prob, np.zeros((2, 200)), log=lambda s: None), core.reference(prob, log=lambda s: None)
    assert abs(r["fref"] - h["fref"]) < 1e-13 and r["cert"] < 1e-20, (r["fref"] - h["fref"], r["cert"])
    print("row_newton: same value as core.reference on made-up data, %d steps" % r["steps"])
    print("lam = 0 accepted by core.Problem and problems.load(need_ref=False); train_adam equals a second writing; accuracy")


def sklearn_check(name):
    from sklearn.linear_model import LogisticRegression
    import warnings
    warnings.filterwarnings("ignore")
    for key, lam in (("l10", 10.0), ("main", 1.0), ("l01", 0.1)):          # the hardest last
        if not problems.ref_file(name, key).exists():
            problems.make_ref(name, key, log=lambda s: None)
        prob = problems.load(name, key)
        scale = prob.f0 - prob.fref
        out = ["%-20s lambda %4g: F_ref %.12g, relative certificate %.1e;" % (name, lam, prob.fref, prob.cert / scale)]
        for solver in ("lbfgs", "newton-cg") + (("newton-cholesky",) if prob.d < 5000 else ()):
            t0 = time.perf_counter()
            m = LogisticRegression(C=1 / lam, fit_intercept=False, solver=solver, tol=1e-12, max_iter=20000).fit(prob._X, prob._y)
            gap = (prob.objective(o.binary_to_softmax(m.coef_)) - prob.fref) / scale
            out.append("%s gap %.1e (%.2f s)" % (solver, gap, time.perf_counter() - t0))
        print(" ".join(out), flush=True)


_P = {}


def one_run(a):
    name, e, seed, linear = a
    if name not in _P:
        _P.clear()
        _P[name] = problems.load(name, "none", need_ref=False)
    kw = {"schedule": "linear", "beta2": 0.95} if linear else {}
    t0 = time.time()
    return a, 100 * o.accuracy(_P[name], o.train_adam(_P[name], 2.0 ** e, seed, **kw)), time.time() - t0


def accuracy_check(names, seeds, linear):
    names = names or list(o.PUBLISHED)
    with Pool(len(os.sched_getaffinity(0))) as pool:
        for n in sorted(names, key=lambda n: -o.TASKS[n]["expected"]["n"]):
            res = pool.map(one_run, [(n, e, s, linear) for e in GRID for s in range(seeds)], chunksize=1)
            acc = np.array([r[1] for r in res]).reshape(len(GRID), seeds)
            k = int(acc.mean(axis=1).argmax())
            print("%-15s tuned Adam %.2f (standard error %.2f, %d seeds, step 2^%d), published %s; by step: %s; %.1f s a run" % (
                n, acc[k].mean(), acc[k].std(ddof=1) / np.sqrt(seeds) if seeds > 1 else np.nan, seeds, GRID[k],
                (o.PUBLISHED_LINEAR if linear else o.PUBLISHED).get(n), " ".join("%.1f" % x for x in acc.mean(axis=1)), np.mean([r[2] for r in res])), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="interface", choices=("interface", "sklearn", "accuracy"))
    ap.add_argument("names", nargs="*")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--linear", action="store_true", help="schedule of Schedule-Free's baseline")
    a = ap.parse_args()
    if a.what == "interface":
        interface()
    elif a.what == "sklearn":
        for _n in a.names or [n for n in OPENED if n.startswith("bopt")]:
            sklearn_check(_n)
    else:
        accuracy_check(a.names, a.seeds, a.linear)
