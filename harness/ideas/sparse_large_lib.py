"""LIBLINEAR's dual coordinate descent for L2-regularized logistic regression (Yu, Huang and Lin 2011, solver type 7 of LIBLINEAR), called through
scikit-learn 1.6.1 (LogisticRegression(solver="liblinear", dual=True)), as an entry of adam/recognized/timing.py (stack "compiled",
entry "harness/ideas/sparse_large_lib.py:liblinear_dual").

Same convention as timing.py's library stack (Benchopt): every point is a fit from zero with a limit m on the outer iterations, tol 1e-15 (LIBLINEAR refuses 0);
limits 1, 2, 3, 4, 6, 9, ... (m -> max(m + 1, int(1.5 m))) until the smallest target, then, for each target, a bisection between the last limit that misses it and
the first that reaches it (in favour of the library). Seconds: the whole fit(), its checks of the input included; the gap is computed outside the clock.
Two classes only: LIBLINEAR has no multinomial loss (one-vs-rest is another objective). Binary logistic with ridge lam/2 on v = w1 - w0: C = 2/(n lam),
W = [-v/2; v/2] (adam/bench/sklearn_ref.py).
Points: [outer iterations, seconds, relative gap]."""
import time
import warnings

import numpy as np

MAX_ITER = 20000


def _fit(problem, m, seed):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    C = 2.0 / (problem.n * problem.lam)
    clf = LogisticRegression(penalty="l2", C=C, fit_intercept=False, solver="liblinear", dual=True, max_iter=int(m), tol=1e-15, random_state=int(seed))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)
        t0 = time.perf_counter()
        clf.fit(problem._X, problem._y)
        s = time.perf_counter() - t0
    v = clf.coef_[0]
    W = np.vstack([-v / 2, v / 2])
    return s, float((problem.objective(W) - problem.fref) / (problem.f0 - problem.fref))


def liblinear_dual(problem, cfg, seed, targets, budget=100, seconds=None):
    if problem.K != 2:
        return []
    goal = min(targets)
    curve, spent, m = {}, 0.0, 1
    limit = seconds or 300.0

    def fit(k):
        nonlocal spent
        if k not in curve:
            curve[k] = _fit(problem, k, seed)
            spent += curve[k][0]
        return curve[k]
    while True:
        s, g = fit(m)
        if g <= goal or not np.isfinite(g) or m >= MAX_ITER or spent > limit or s > limit:
            break
        m = max(m + 1, int(1.5 * m))
    for t in targets:                                   # bisection: first limit that reaches t
        hits = [k for k in curve if curve[k][1] <= t]
        if not hits:
            continue
        hi = min(hits)
        lo = max([k for k in curve if k < hi], default=0)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if fit(mid)[1] <= t:
                hi = mid
            else:
                lo = mid
    return [[float(k), curve[k][0], curve[k][1]] for k in sorted(curve)]


# ------------------------------------------------------------------ the same algorithm compiled (sparse_large_cd.c): rows in single precision, w in double
_SO = {}


def _lib():
    if not _SO:
        import ctypes as C
        import os
        import shutil
        import subprocess
        import tempfile
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sparse_large_cd.c")
        tmp = tempfile.mkdtemp(prefix="cdd_")
        so = os.path.join(tmp, "cdd.so")
        subprocess.run(["gcc", "-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math", "-shared", "-fPIC", src, "-o", so, "-lm"], check=True)
        lib = C.CDLL(so)
        shutil.rmtree(tmp, ignore_errors=True)
        P = C.c_void_p
        lib.cd_dual.argtypes = [C.c_int64, C.c_int64, P, P, P, P, C.c_double, C.c_int64, C.c_int64, C.c_double, P, P]
        lib.cd_dual.restype = C.c_int
        lib.newton_lr.argtypes = [C.c_int64, C.c_int64, P, P, P, P, C.c_double, C.c_int64, C.c_double, P, P, P]
        lib.newton_lr.restype = C.c_int
        _SO["lib"] = lib
    return _SO["lib"]


def _run_c(problem, seed, maxit, tmax, snap, newton=False):
    X, y = problem._X, np.ascontiguousarray(problem._y, dtype=np.int64)
    n, d = X.shape
    if isinstance(X, np.ndarray):
        X = np.ascontiguousarray(X, dtype=np.float64)
        ip = ix = None
        data = X
    else:
        X = X.tocsr()
        ip = np.ascontiguousarray(X.indptr, dtype=np.int64)
        ix = np.ascontiguousarray(X.indices, dtype=np.int32)
        data = np.ascontiguousarray(X.data, dtype=np.float64)
    W = np.zeros((maxit, d)) if snap else None
    clock = np.zeros(maxit)
    C = 2.0 / (n * problem.lam)
    ptr = lambda a: None if a is None else a.ctypes.data
    if newton:
        done = _lib().newton_lr(n, d, ptr(ip), ptr(ix), ptr(data), ptr(y), C, int(maxit), float(tmax), ptr(W), ptr(clock), None)
    else:
        done = _lib().cd_dual(n, d, ptr(ip), ptr(ix), ptr(data), ptr(y), C, int(seed), int(maxit), float(tmax), ptr(W), ptr(clock))
    return done, (W[:done] if snap else None), clock[:done]


def cd_dual_c(problem, cfg, seed, targets, budget=100, seconds=None, newton=False):
    """Entry for timing.py: [outer iterations, seconds, relative gap] after every outer iteration up to the first at or below the smallest target."""
    if problem.K != 2:
        return []
    goal, scale, maxit, tmax = min(targets), problem.f0 - problem.fref, 8, float(seconds or 300.0)
    while True:
        done, W, _ = _run_c(problem, seed, maxit, tmax, True, newton)
        gaps = [float((problem.objective(np.vstack([-w / 2, w / 2])) - problem.fref) / scale) for w in W]
        hit = next((k for k, g in enumerate(gaps) if g <= goal), None)
        if hit is not None or done < maxit or maxit >= 2000 or 4 * maxit * problem.d > 6e7:
            break
        maxit *= 4
    last = hit + 1 if hit is not None else done
    _, _, clock = _run_c(problem, seed, last, tmax, False, newton)
    return [[float(k + 1), float(clock[k]), gaps[k]] for k in range(min(last, len(clock)))]


def newton_c(problem, cfg, seed, targets, budget=100, seconds=None):
    """Entry for timing.py: the compiled truncated Newton (newton_lr); points after every Newton step."""
    return cd_dual_c(problem, cfg, seed, targets, budget, seconds, newton=True)
