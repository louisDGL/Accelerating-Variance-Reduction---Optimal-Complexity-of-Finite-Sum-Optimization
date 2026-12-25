#!/usr/bin/env python3
"""Standard solvers, compiled with the same care as the compiled Adam (loops: solvers.c, compiled at first use with the flags of adam/recognized/cadam.py).
They minimize the objective of the study, F(W) = mean softmax loss + (lam/2)|W|^2, from W = 0, on one core. Read the head of solvers.c for the definitions.

  METHODS    newton      exact Hessian, Cholesky, backtracking on F ((K-1) d unknowns)
             newton_sub  the same, Hessian on a random part of the rows that doubles at every iteration (the only one that uses the seed)
             lbfgs       L-BFGS, memory 10, strong Wolfe line search          lbfgs_d   the same with the diagonal scaling of the columns
             tron        trust-region Newton with conjugate gradients, as in LIBLINEAR
             bohning     Bohning's quadratic bound (one factorization) as start of Newton
  call(prob, cfg, seed, grid=None, snap=True, maxit=None, fstop=-inf) -> (iterates (m, K, d) or None, seconds (m,), info)
        cfg: {"method": name, optional "mem", "sub0", "swd", "maxit"}; grid is ignored (a checkpoint after every iteration);
        info: "reads" (sweeps of the rows at each checkpoint), "fval" (F as the solver sees it), "single" (iterations in single precision), "products", "hessians",
              "bound" (steps of Bohning's bound), "trials" (evaluations of F), "cg", "status", "double" (level of precision at the end: 0 single, 1 mixed, 2 double)
  timing_entry(problem, cfg, seed, targets, budget, seconds) -> [[reads, seconds, relative gap], ...]   one line per iteration
        a first run keeps the iterates, whose gaps are computed here in double (not timed); then the same run is done again `repeats` times
        (cfg, default 3) without keeping anything and only its clock is read (median). The clock starts in C when the raw array of doubles and
        the labels are handed over: the conversion to single precision and every allocation are inside."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")      # as cadam.py: OpenBLAS 0.3.18 falls back to kernels without AVX on newer processors

import ctypes as C         # noqa: E402
import shutil              # noqa: E402
import subprocess          # noqa: E402
import tempfile            # noqa: E402

import numpy as np         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = ["-O3", "-march=native", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math", "-fno-tree-slp-vectorize", "-shared", "-fPIC"]   # cadam.FLAGS
METHODS = {"newton": (0, 0), "newton_sub": (1, 0), "lbfgs": (2, 0), "lbfgs_d": (2, 1), "tron": (3, 0), "bohning": (4, 0)}
MAXIT = {"newton": 80, "newton_sub": 80, "lbfgs": 1500, "lbfgs_d": 1500, "tron": 300, "bohning": 300}
D_MOST = 1500                                              # Newton with a full matrix is not run above this number of unknowns (K-1) d
INFO = ("single", "products", "hessians", "bound", "trials", "cg", "status", "double")


class Args(C.Structure):
    _fields_ = [(k, C.c_int64) for k in ("n", "d", "K", "seed", "method", "maxit", "mem", "scale", "snap", "sub0", "blas")] + [("X", C.c_void_p), ("y", C.c_void_p)] + \
               [(k, C.c_double) for k in ("lam", "fstop", "swd", "tmax")] + [(k, C.c_void_p) for k in ("sgemm", "dgemm", "sgemv", "dgemv", "dpotrf", "dpotrs", "Wout", "clock", "reads", "fval")] + \
               [("info", C.c_double * 8)]


_LIB = {}


def lib():
    if not _LIB:
        if "avx2" not in open("/proc/cpuinfo").read():
            raise RuntimeError("solvers: this processor has no AVX2")
        so, err = None, ""
        for place in (None, "/dev/shm"):
            tmp = tempfile.mkdtemp(prefix="solvers_", dir=place)
            try:
                r = subprocess.run(["gcc", *FLAGS, "-o", os.path.join(tmp, "s.so"), os.path.join(HERE, "solvers.c"), "-lm"], env=dict(os.environ, TMPDIR=tmp), stderr=subprocess.PIPE, text=True)
                err = r.stderr
                if r.returncode == 0:
                    so = C.CDLL(os.path.join(tmp, "s.so"))
                    break
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        if so is None:
            raise RuntimeError("solvers: compilation failed\n" + err)
        so.solve.argtypes, so.solve.restype = [C.c_void_p], C.c_int64
        from scipy.linalg import cython_blas, cython_lapack
        name, ptr = C.pythonapi.PyCapsule_GetName, C.pythonapi.PyCapsule_GetPointer
        name.argtypes, name.restype, ptr.argtypes, ptr.restype = [C.py_object], C.c_char_p, [C.py_object, C.c_char_p], C.c_void_p
        for mod, names in ((cython_blas, ("sgemm", "dgemm", "sgemv", "dgemv")), (cython_lapack, ("dpotrf", "dpotrs"))):
            for g in names:
                cap = mod.__pyx_capi__[g]
                _LIB[g] = ptr(cap, name(cap))
        _LIB["so"] = so
    return _LIB["so"]


def applies(prob, cfg):
    """False when the method is not meant for the problem (sparse data; Newton with a full matrix above D_MOST unknowns)."""
    return isinstance(prob._X, np.ndarray) and not (cfg["method"] in ("newton", "newton_sub", "bohning") and (prob.K - 1) * prob.d > D_MOST)


def call(prob, cfg, seed=0, grid=None, snap=True, maxit=None, fstop=-np.inf, tmax=0.0):
    so = lib()
    X = prob._X
    if not (isinstance(X, np.ndarray) and X.flags.c_contiguous and X.dtype == np.float64):
        raise ValueError("solvers: dense data, a C-ordered float64 array")
    y = prob._y
    if y.dtype != np.int64:
        y = y.astype(np.int64)
    meth, scale = METHODS[cfg["method"]]
    m = int(maxit or cfg.get("maxit") or MAXIT[cfg["method"]])
    ck, rd, fv = np.zeros(m), np.zeros(m), np.zeros(m)
    S = np.zeros((m, prob.K, prob.d)) if snap else None
    a = Args(n=prob.n, d=prob.d, K=prob.K, seed=seed, method=meth, maxit=m, mem=int(cfg.get("mem", 10)), scale=scale, snap=int(bool(snap)), sub0=int(cfg.get("sub0", 0)), blas=int(cfg.get("blas", 0)),
             X=X.ctypes.data, y=y.ctypes.data, lam=prob.lam, fstop=fstop, swd=float(cfg.get("swd", 1e-5)), tmax=float(tmax or 0), Wout=S.ctypes.data if snap else None, clock=ck.ctypes.data,
             reads=rd.ctypes.data, fval=fv.ctypes.data, **{k: _LIB[k] for k in ("sgemm", "dgemm", "sgemv", "dgemv", "dpotrf", "dpotrs")})
    k = so.solve(C.byref(a))
    info = dict(zip(INFO, list(a.info)), reads=rd[:k].copy(), fval=fv[:k].copy())
    return (S[:k] if snap else None), ck[:k].copy(), info


def measure(prob, cfg, seed=0, targets=(1e-2, 1e-3, 1e-6), repeats=3, tmax=0.0):
    """Gaps of every iterate (computed in double here, not timed), then the clock of `repeats` runs that keep nothing: dictionary with "gap", "seconds", "reads"
    per iteration, "first" (index of the first iterate at or below each target, None if never) and the counters of the first run."""
    scale = prob.f0 - prob.fref
    S, ck, info = call(prob, cfg, seed, fstop=prob.fref + 0.5 * min(t for t in targets if t > 0) * scale, tmax=tmax)
    gap = np.array([(prob.objective(W) - prob.fref) / scale for W in S])
    first = [next((i for i in range(len(gap)) if gap[i] <= t), None) for t in targets]
    hit = [i for i in first if i is not None]
    m = (max(hit) + 1) if hit else len(gap)
    clocks = [call(prob, cfg, seed, snap=False, maxit=m)[1] for _ in range(max(1, int(repeats)))] if m else [np.zeros(0)]
    assert all(len(c) == m for c in clocks)
    return {"gap": gap[:m], "seconds": np.median(clocks, axis=0), "reads": info["reads"][:m], "first": first, "iterations": len(gap),
            **{k: info[k] for k in INFO}}


def timing_entry(problem, cfg, seed, targets, budget=100, seconds=None):
    """Entry for timing.py (stack "compiled", "adam/recognized/solvers.py:timing_entry", one entry of the plan per method, cfg = {"method": ...}): [reads, seconds,
    relative gap] after every iteration, up to the first iterate at or below the smallest target. [] when the method does not apply (see `applies`).
    `budget` (passes) is not used: these methods read the data 2 to 5 times per iteration and are cheap per read; `seconds` limits the run on its own clock,
    MAXIT its number of iterations."""
    cfg = {"method": "newton", **(cfg or {})}
    if not applies(problem, cfg):
        return []
    r = measure(problem, cfg, seed, tuple(targets), repeats=cfg.get("repeats", 3), tmax=seconds or 0.0)
    return [[float(a), float(b), float(c)] for a, b, c in zip(r["reads"], r["seconds"], r["gap"])]
