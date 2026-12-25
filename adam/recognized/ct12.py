#!/usr/bin/env python3
"""Compiled ct_adam12 for dense data (loops: ct12.c and ct12_loops.c, compiled at first use), as fast as one core allows. DEFAULT is the REGISTERED RULE of the matrix method (its method file:
ct_adam12c.py). The docstring of the numpy engine adam/bench/methods/_ct_adam12.py defines the method and the names of the constants (classes Dense and Wide); what the registered
rule adds is in _ct_adam12r.py, the numpy engine with the same rule: smaller batches when n < 5,120, curvature paid 3 times per pass instead of 10, and two corrections against
rare failures (options secant and column). ENGINE: the changes that give back the first engine. Conventions and compiler flags of cadam.py, the compiled Adam.

  run(problem, config, seed, budget, targets, timed) -> [[passes, seconds, gap, nan, updates], ...]
  run_full(...)                                      -> {"points", "grads", "matrix", "W", "counters", "setup", "status"}
  timing_entry(problem, cfg, seed, targets, budget)  -> entry for timing.py (stack "compiled")
  drive(problem, config, seed, rec)                  -> the same run through the recorder of the harness (the reads of the final test)

PASSES: (rows read for a gradient + weights paid + rows of the first sample) / n, everything counted. The checkpoints are those of cadam.py, in rows read
for a gradient. CONFIG: the constants of the numpy engine, plus
  d_cholesky  largest D = (K-1) d solved by Cholesky factors (1024, as in numpy); above: conjugate gradients
  grow        first pass: after a payment at update u, wait at least grow u updates (0: the rule of the engine)
  small       smallest batch (64; 128 in the first engine)
  own_chol    largest order factorized by the loops of ct12.c; above: LAPACK
  single      the systems are factorized (or, for D > d_cholesky, solved by conjugate gradients) in single precision when the ridge is at least this times the largest diagonal entry (never in the build -DEXACT)
  column      1: for the rows with a rare coordinate (its square is more than 16 times the mean square of the column): after the first pass the entry is also out of date when the logits
              moved by more than the radius through this coordinate alone (0: the common path only)
  secant      1: a row whose mean curvature between its two last visits exceeds its curvature at both of them is paid with that mean (0: the rule of the engine)
BATCH AND STEP: functions `batch` and `rate`, the only places to change if the rule changes.
RANDOM NUMBERS: perm="c": small generators in C (same laws); perm="numpy": the stream of the numpy engine, drawn in the same order (comparison).
LOG-PROBABILITIES come from the scores. In the numpy engine they are log(p - 1 + 1) for the class of the label, wrong when p < 1e-16 (see test_ct12.Exact).

SECONDS: as in cadam.py: timed=True: a first run evaluates F at the checkpoints, then the same run is done again without any evaluation and only its clock is
read; allocation, set-up and the conversion of the labels are included."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import ctypes as C         # noqa: E402
import shutil              # noqa: E402
import subprocess          # noqa: E402
import sys                 # noqa: E402
import tempfile            # noqa: E402
import time                # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np         # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cadam               # noqa: E402  (compiler flags and checkpoints: the same as for the compiled Adam)

DEFAULT = {"kappa": 1.0, "c": 5.0, "beta1": 0.3, "b": 0, "least": 40, "small": 64, "prior_rows": 2.0, "guard": 30.0, "first": 10.0, "start": 3.0, "again": 0.25, "radius": 1.0,
           "quantile": 0.75, "check": 50, "long": 0.25, "apart": 5.0, "refresh": 3, "wide": 10, "tol": 0.3, "share": 0.25, "pay": 3.0, "mass": 4.0, "secant": 1, "column": 1, "cg_tol": 0.005,
           "cg_loose": 0.1, "cg_most": 100, "d_cholesky": 1024, "grow": 0.0, "own_chol": 800, "single": 1e-5}
ENGINE = {"small": 128, "refresh": 10, "pay": 10.0, "secant": 0, "column": 0}                 # the first engine, adam/bench/methods/_ct_adam12.py
OPTIONS = ("beta1 prior_rows guard first start again radius quantile check long apart refresh tol share pay mass cg_tol cg_loose cg_most d_cholesky grow own_chol secant single column").split()      # order of opt_t
COUNTERS = ("rows paid other multiplications updates ratio travel shortened reread apart balanced payments factorizations checks cg_steps cg_solves cg_worst renewals bytes").split()
SECTIONS = "setup rows check read model pay gram factor solve step".split()
TARGETS = cadam.TARGETS


def batch(n, d, K, o=DEFAULT):
    """Rows per update, from the sizes alone: n / 40, at least `small`, at most the larger of 128 and D / 4."""
    return min(n, int(o["b"] or max(o["small"], min(n // o["least"], max(128, (K - 1) * d // 4)))))


def refresh(n, d, K, o=DEFAULT):
    """Payments of the curvature per pass: `wide` when there are more unknowns than rows."""
    return o["wide"] if (K - 1) * d > n else o["refresh"]


def rate(n, b, o):
    return min(0.5, o["kappa"] * min(0.5, o["c"] * b / n))


class Args(C.Structure):
    _fields_ = [(k, C.c_int64) for k in ("n", "d", "K", "b", "seed")] + [("X", C.c_void_p), ("y", C.c_void_p), ("lam", C.c_double), ("lr", C.c_double), ("o", C.c_double * len(OPTIONS)),
                ("g", C.c_void_p)] + [(k, C.c_int64) for k in ("eval", "maxupd", "ngrid")] + [("grid", C.c_void_p), ("fstop", C.c_double), ("limit", C.c_double)] + \
               [(k, C.c_void_p) for k in ("dpotrf", "Wout", "cnt", "prof", "look")] + [("seconds", C.c_double)]


LOOK = C.CFUNCTYPE(C.c_int, *[C.c_double] * 5)


_LIB = {}


def lib(exact=False, profile=False):
    """The compiled loops. exact: the search of the rows out of date in double precision, as in numpy."""
    key = (bool(exact), bool(profile))
    if key not in _LIB:
        so = None
        for place in (None, "/dev/shm"):
            tmp = Path(tempfile.mkdtemp(prefix="ct12_", dir=place))
            try:
                r = subprocess.run(["gcc", *cadam.FLAGS, *(["-DEXACT"] if exact else []), *(["-DPROFILE"] if profile else []), "-o", str(tmp / "ct12.so"), str(HERE / "ct12.c"), "-lm"],
                                   env=dict(os.environ, TMPDIR=str(tmp)), stderr=subprocess.PIPE, text=True)
                if r.returncode == 0:
                    so = C.CDLL(str(tmp / "ct12.so"))
                    break
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        if so is None:
            raise RuntimeError("ct12: compilation failed\n" + r.stderr)
        so.ct_run.argtypes, so.ct_run.restype = [C.c_void_p] * 3, C.c_int64
        so.ct_trace.argtypes, so.ct_trace.restype = [C.c_void_p, C.c_int64] + [C.c_void_p] * 3, C.c_int64
        _LIB[key] = so
    if "dpotrf" not in _LIB:
        from scipy.linalg import cython_lapack
        name, ptr = C.pythonapi.PyCapsule_GetName, C.pythonapi.PyCapsule_GetPointer
        name.argtypes, name.restype, ptr.argtypes, ptr.restype = [C.py_object], C.c_char_p, [C.py_object, C.c_char_p], C.c_void_p
        cap = cython_lapack.__pyx_capi__["dpotrf"]
        _LIB["dpotrf"] = ptr(cap, name(cap))
    return _LIB[key]


def arguments(prob, config, seed, budget, y, exact=False, profile=False):
    lib(exact, profile)
    if set(config or {}) - set(DEFAULT):
        raise ValueError(f"ct12: unknown options {sorted(set(config) - set(DEFAULT))}")
    o = dict(DEFAULT, **(config or {}))
    n, d, K = prob.n, prob.d, prob.K
    X = prob._X
    if not (isinstance(X, np.ndarray) and X.flags.c_contiguous and X.dtype == np.float64):
        raise ValueError("ct12: dense data, a C-ordered float64 array")
    b, o["refresh"] = batch(n, d, K, o), refresh(n, d, K, o)
    a = Args(n=n, d=d, K=K, b=b, seed=seed, X=X.ctypes.data, y=y.ctypes.data, lam=prob.lam, lr=rate(n, b, o), maxupd=2 ** 62, limit=budget * n, seconds=np.inf, dpotrf=_LIB["dpotrf"])
    a.o[:] = [float(o[k]) for k in OPTIONS]
    return a


def stream(seed):
    """The generator of the numpy engine (keep the object alive during the run) and its C interface."""
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    g = rng.bit_generator.ctypes.bit_generator
    return rng, g.value if hasattr(g, "value") else g


def run_full(prob, config=None, seed=0, budget=100, targets=TARGETS, timed=False, perm="c", grid=None, repeats=1, exact=False, profile=False, seconds=None):
    """As `run`, with more: "grads" and "matrix" (passes of gradients; weights paid and first sample) at each point, "W", "counters", "setup" (seconds of the
    conversion of the labels). repeats: clock-only runs when timed (median of each point). profile: seconds by section, in "sections". seconds: the run stops at the first
    checkpoint after this time on its own clock."""
    so, n = lib(exact, profile), prob.n
    t = time.perf_counter()
    y = prob._y.astype(np.int32)
    setup = time.perf_counter() - t
    a = arguments(prob, config, seed, budget, y, exact, profile)
    g = np.array([x * n - 1e-6 for x in (grid or cadam.fine_grid(budget))])
    scale = (prob.f0 - prob.fref) if prob.fref is not None else np.nan
    tg = [t for t in targets if t > 0]
    W, cnt, prof = np.zeros((prob.K, prob.d)), np.zeros(32), np.zeros(16)
    a.grid, a.ngrid, a.Wout, a.cnt, a.prof = g.ctypes.data, len(g), W.ctypes.data, cnt.ctypes.data, prof.ctypes.data
    a.fstop = prob.fref + min(tg) * scale if tg and prob.fref is not None else -np.inf
    out, status, keep = np.zeros((len(g) + 1, 5)), C.c_int64(0), []

    def once():
        if perm == "numpy":
            keep[:] = stream(seed)
            a.g = keep[1]
        return so.ct_run(C.addressof(a), out.ctypes.data, C.addressof(status))

    a.eval, a.seconds = 1, np.inf if seconds is None else float(seconds)
    m = once()
    pts, code = out[:m].copy(), status.value
    a.seconds = np.inf
    if timed:
        a.eval, a.maxupd, clocks = 0, int(pts[-1, 4]), []
        prof[:] = 0
        for _ in range(max(1, int(repeats))):
            assert once() == m
            clocks.append(out[:m, 1].copy())
        pts[:, 1] = np.median(clocks, axis=0)
        prof /= max(1, int(repeats))
    grads, matrix = pts[:, 0] / n, pts[:, 3] / n
    gap = (pts[:, 2] - prob.fref) / scale if prob.fref is not None else pts[:, 2]
    points = [[float(u + v), float(s + setup), float(f), float("nan"), int(k)] for u, v, s, f, k in zip(grads, matrix, pts[:, 1], gap, pts[:, 4])]
    res = {"points": points, "grads": grads.tolist(), "matrix": matrix.tolist(), "W": W, "counters": dict(zip(COUNTERS, cnt.tolist())), "setup": setup, "b": int(a.b),
           "status": ("complete", "reached", "not finite")[code]}
    if profile:
        res["sections"] = dict(zip(SECTIONS, prof.tolist()))
    return res


def run(problem, config=None, seed=0, budget=100, targets=TARGETS, timed=False, **kw):
    """Points [passes, seconds, gap, nan, updates] at the checkpoints; the run stops when the gap is at or below the smallest target."""
    return run_full(problem, config, seed, budget, targets, timed, **kw)["points"]


def timing_entry(problem, cfg, seed, targets, budget=100, seconds=None):
    return [p[:3] for p in run(problem, cfg, seed, budget, targets, timed=True, seconds=seconds)]


def drive(prob, config, seed, rec, perm="c", exact=False):
    """One run through the recorder of the harness, called at its checkpoints: prob.grads = rows read for a gradient, prob.matrix = weights paid and rows of the first sample, in
    passes, prob.mults (if the problem has it) = all the multiplications. Returns the last iterate and the counters."""
    so, y, W, cnt, failed = lib(exact), prob._y.astype(np.int32), np.zeros((prob.K, prob.d)), np.zeros(32), []
    a = arguments(prob, config, seed, 0, y, exact)
    grid, n, g0, m0 = np.array([x - 1e-6 for x in rec._grid], dtype=np.float64), prob.n, prob.grads, prob.matrix
    out = np.zeros((len(grid) + 1, 5))

    def look(rows, other, mult, updates, size):
        try:
            prob.grads, prob.matrix, rec.updates = g0 + int(rows), m0 + other / n, int(updates) - 1
            if hasattr(prob, "mults"):
                prob.mults = mult
            rec.note_memory(size / 8)
            rec.after_update(W.copy())
            return int(rec.stop)
        except BaseException as e:                                    # an interruption (limit on the time) must not be lost in the compiled code
            failed.append(e)
            return 1

    keep = (stream(seed) if perm == "numpy" else (None, None)), LOOK(look)
    a.g, a.look, a.limit = keep[0][1], C.cast(keep[1], C.c_void_p), rec._limit - g0
    a.grid, a.ngrid, a.Wout, a.cnt = grid.ctypes.data, len(grid), W.ctypes.data, cnt.ctypes.data
    so.ct_run(C.addressof(a), out.ctypes.data, C.addressof(C.c_int64(0)))
    if failed:
        raise failed[0]
    return W, dict(zip(COUNTERS, cnt.tolist()))


def trace(prob, config=None, seed=0, budget=100, updates=10 ** 9, perm="numpy", exact=True):
    """Every update of a run (test): dictionary of rows (array per update), W (update, K, d), paid, travel, ratio, reread, cg (cumulated), one entry per update."""
    so, y = lib(exact), prob._y.astype(np.int32)
    a = arguments(prob, config, seed, budget, y, exact)
    most = int(min(updates, budget * prob.n // max(1, a.b // 2) + 10))
    Ke = 1 if prob.K == 2 else prob.K
    info, read, W = np.zeros((most, 6)), np.zeros(int(budget * prob.n) + 2 * a.b + 64, dtype=np.int32), np.zeros((most, Ke, prob.d))
    keep = stream(seed) if perm == "numpy" else (None, None)
    a.g = keep[1]
    u = so.ct_trace(C.addressof(a), most, info.ctypes.data, read.ctypes.data, W.ctypes.data)
    cut = np.cumsum(info[:u, 0]).astype(int)
    W = W[:u]
    return {"rows": np.split(read[:cut[-1]], cut[:-1]), "W": np.concatenate([-W, W], axis=1) if prob.K == 2 else W, "paid": info[:u, 1], "travel": info[:u, 2],
            "ratio": info[:u, 3], "reread": info[:u, 4], "cg": info[:u, 5]}
