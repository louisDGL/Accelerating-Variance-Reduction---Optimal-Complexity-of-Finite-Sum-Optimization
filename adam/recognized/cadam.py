#!/usr/bin/env python3
"""Compiled Adam: the opponent of the test on recognized benchmarks, as fast as one core allows (loops: cadam.c, compiled at first use).

Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (page 2), on the minibatch gradient of the softmax loss with its exact ridge, and its Nesterov form; design:
paper/adam/notes/v3_recognized_benchmarks.md, Sections 4 and 5. Written on the side of Adam, without reading the code of the new methods.

  run(problem, config, seed, budget, targets, timed) -> [[passes, seconds, gap of the last iterate, gap of the average, updates], ...]
  grid(problem, configs, seeds, budget, workers)     -> one short record per (config, seed)
  ops(n, d, K, b, nnz)                               -> multiplications of one pass

CONFIG: the dictionary of adam_star.config: lr, sched, a, b, avg, lazy, warm, beta1, beta2, eps, tau, grow, nest, metric (missing ones: DEFAULT below). With t the updates
already made, U = ceil(n/b) the updates of a pass and p = t/U, the step of the next update is
    const lr | sqrt lr/sqrt(t+1) | inv lr/(1 + p/a) | exp lr a^p | cos lr (1 + cos(pi p/a))/2 | lin lr (1 - p/a)       a = horizon in passes; the run ends there
times min(1, (t+1)/(warm U)) if warm > 0. Optional keys: dtype ("float64", the default, or "float32"), form, blas, wait (see `plan` and `fastest`). avg = "none" or "ema1": exponential average A += (W - A)/U after every update, divided by
1 - (1 - 1/U)^t (time constant one pass, bias corrected as in Algorithm 1); tau: time constant in passes, 1/(tau U) in place of 1/U. grow = g > 0: the batch
doubles every g passes (at most n); p is still the number of passes made, and U is that of the current batch.
nest = 1: Nesterov form (NAdam of Dozat 2016, ICLR workshop, with beta1 constant): with t counting the update being made, the numerator m_t/(1 - beta1^t) becomes
beta1 m_t/(1 - beta1^(t+1)) + (1 - beta1) g_t/(1 - beta1^t). PyTorch's NAdam has in addition a slow change of beta1 (momentum_decay 0.004): not taken.
metric = 1: the same Adam on the variables V, W = V S', S = D (I - c u u'), in which the fixed metric P = S S' = D (I - a u u') D of the row method is the identity (`metric`):
rows S'x, gradient of the ridge lam V S'S, exact. Its statistics are taken from all the rows and are NOT charged, nor is the change of variables of the rows: the seconds
only hold the conversion of the new rows, as for the plain Adam ("metric_seconds" of `prepare` gives the rest).

CONVENTIONS: W starts at 0; one fresh permutation per pass, cut in blocks of b rows; the last block of a pass is shorter when b does not divide n and its
gradient is the mean over its own rows; b >= n: full gradient. Two classes: only the row of class 1 is kept, the other one is its opposite at every
update (start at 0, opposite residuals), so the iterates are the same.

WHAT MAKES IT FAST (all versions give the same iterates up to rounding, except dtype "float32" and lazy)
  * rows are read where they are, by groups of at most 32 that stay in the first cache: the scores of the group, then its gradient, eight rows at a time (long rows: by pieces of W);
    short rows with several classes (d <= 44) are turned into columns first; data larger than the second cache: the next rows are asked for in advance; 64 classes or more: dgemm;
  * exponentials by vectors; square root and division by Newton steps from cheap approximations (float32); one update costs about eight cycles per vector of coefficients;
  * matrices with many zeros are used in CSR form, and so are dense ones whose columns often take one value (0/1 columns, counts, before or after centring): a row
    is then one dense row, the same for all, plus few numbers; the product of W with the common row is made inside the update;
  * large sparse problems ("wait"): a column that no row of the batch touches follows a recursion of its own (only the ridge moves it), so it is left alone and
    brought up to date, all missed updates in a row, when a batch needs it: same iterates, less traffic with the memory;
  * permutations by a small generator in C (perm="numpy": the stream of core.batches).

SECONDS: timed=False: evaluations between two stretches of the clock (one run). timed=True: a first run evaluates F at the checkpoints, then
the same run is done again without any evaluation and only its clock is read. Included: conversion of the data (float32, CSR), allocation, permutations.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")      # OpenBLAS 0.3.18 falls back to kernels without AVX on newer processors (timing.py)

import ctypes as C         # noqa: E402
import multiprocessing as mp  # noqa: E402
import shutil              # noqa: E402
import subprocess          # noqa: E402
import tempfile            # noqa: E402
import time                # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np         # noqa: E402

FLAGS = ["-O3", "-march=native", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math", "-fno-tree-slp-vectorize", "-shared", "-fPIC"]
DEFAULT = {"lr": 1e-3, "sched": "const", "a": 0, "b": 128, "avg": "none", "lazy": 0, "warm": 0.0, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "tau": 1.0, "grow": 0.0,
           "nest": 0, "metric": 0}
SCHED = {"inv": -1, "const": 0, "sqrt": 1, "exp": 2, "cos": 3, "lin": 4}
TARGETS = (1e-2, 1e-3, 1e-6, 1e-9)
GEMM = C.CFUNCTYPE(None, *([C.c_void_p] * 13))
PERM = C.CFUNCTYPE(None, C.c_void_p)


class Args(C.Structure):
    _fields_ = [(k, C.c_int64) for k in ("n", "d", "K", "b", "seed")] + [("X", C.c_void_p), ("ldx", C.c_int64)] + \
        [(k, C.c_void_p) for k in ("val", "ind", "ptr", "base", "coef", "Xo", "valo", "baseo")] + [("ldxo", C.c_int64)] + \
        [(k, C.c_void_p) for k in ("Xe", "vale", "basee")] + [("ldxe", C.c_int64)] + [(k, C.c_void_p) for k in ("y", "D", "u")] + \
        [(k, C.c_double) for k in ("cs", "lam", "lr", "b1", "b2", "eps", "a", "warm", "upp", "tau", "grow", "limit")] + \
        [(k, C.c_int64) for k in ("sched", "avg", "blas", "wait", "lazy", "unit", "nest", "pad")] + [("reach", C.c_void_p), ("fstop", C.c_double), ("fscreen", C.c_double)] + \
        [(k, C.c_int64) for k in ("eval", "maxupd", "ngrid")] + [("grid", C.c_void_p), ("perm", PERM), ("dgemm", C.c_void_p),
                                                                 ("sgemm", C.c_void_p), ("Wout", C.c_void_p), ("Aout", C.c_void_p), ("trace", C.c_void_p)]


_LIB = {}


def lib():
    """The compiled loops: built once per process in a temporary folder, deleted as soon as they are loaded."""
    if not _LIB:
        if "avx2" not in open("/proc/cpuinfo").read():
            raise RuntimeError("cadam: this processor has no AVX2")
        so = None
        for place in (None, "/dev/shm"):                     # the second one when the disk of the machine is full
            tmp = Path(tempfile.mkdtemp(prefix="cadam_", dir=place))
            try:
                r = subprocess.run(["gcc", *FLAGS, "-o", str(tmp / "cadam.so"), str(Path(__file__).with_name("cadam.c")), "-lm"],
                                   env=dict(os.environ, TMPDIR=str(tmp)), stderr=subprocess.PIPE, text=True)
                if r.returncode == 0:
                    so = C.CDLL(str(tmp / "cadam.so"))
                    break
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        if so is None:
            raise RuntimeError("cadam: compilation failed\n" + r.stderr)
        for f in (so.run_d, so.run_s):
            f.argtypes, f.restype = [C.c_void_p] * 3, C.c_int64
        so.objective.argtypes, so.objective.restype = [C.c_void_p] * 2, C.c_double
        so.to_float.argtypes = [C.c_void_p, C.c_int64, C.c_int64, C.c_void_p, C.c_int64]
        so.majority.argtypes = [C.c_void_p, C.c_int64, C.c_int64, C.c_int64, C.c_void_p]
        for f in (so.to_csr_d, so.to_csr_s):
            f.argtypes, f.restype = [C.c_void_p, C.c_int64, C.c_int64] + [C.c_void_p] * 4, C.c_int64
        from scipy.linalg import cython_blas
        name, ptr = C.pythonapi.PyCapsule_GetName, C.pythonapi.PyCapsule_GetPointer
        name.argtypes, name.restype, ptr.argtypes, ptr.restype = [C.py_object], C.c_char_p, [C.py_object, C.c_char_p], C.c_void_p
        for g in ("dgemm", "sgemm"):
            cap = cython_blas.__pyx_capi__[g]
            _LIB[g] = ptr(cap, name(cap))
        _LIB["so"] = so
    return _LIB["so"]


def fine_grid(budget=100):
    """Design, Section 5: 0.05, 0.1, 0.15, 0.2 pass, every quarter of a pass up to 8, every half pass up to 20, every pass up to 100, then every 1 %."""
    g = [0.05, 0.1, 0.15, 0.2] + [0.25 * i for i in range(1, 33)] + [8 + 0.5 * i for i in range(1, 25)] + list(range(21, 101))
    while g[-1] < budget:
        g.append(g[-1] + g[-1] // 100)
    return [x for x in g if x < budget] + [float(budget)]


# ------------------------------------------------------------------ data and choice of the loops
def _ptr(a):
    return None if a is None else a.ctypes.data


def metric(prob):
    """The fixed metric of the row method (grit_rules.md, Section 2, with m = n), from ALL the rows, not charged: (D, u, c) with S = D (I - c u u'), S S' = P = D (I - a u u') D,
    (1 - c)^2 = 1 - a. D^2 = 1/(second moment of the column + 4 lam); u: direction of the mean of the scaled rows Dx, e: square of its length; rest = mean of |Dx|^2 - e
    + n lam / mean(1/D^2); a = max(0, 1 - rest/(15 e)): the mean direction keeps at most one sixteenth of the energy."""
    X, n = prob._X, prob.n
    dense = isinstance(X, np.ndarray)
    flat = lambda a: np.asarray(a).ravel()  # noqa: E731
    s = np.einsum("ij,ij->j", X, X) / n if dense else flat(X.multiply(X).sum(axis=0)) / n
    M = 1.0 / (s + 4.0 * prob.lam)
    D = np.sqrt(M)
    u = flat(X.mean(axis=0)) * D
    nu = np.linalg.norm(u)
    u = u / nu if nu > 0 else u
    e = float(nu * nu)
    rest = float((s * M).sum()) - e + n * prob.lam / float(np.mean(1.0 / M))      # mean of |Dx|^2 = sum of s M
    a = 1.0 - min(1.0, rest / (15.0 * e)) if e > 0 else 0.0
    return D, u, 1.0 - np.sqrt(1.0 - a)


def aligned(n, dtype):
    """n numbers (not written), aligned, and 16 more that may be read."""
    raw = np.empty(n + 32, dtype=dtype)
    return raw[(-raw.ctypes.data % 64) // raw.itemsize:][:n + 16]


def modes(prob):
    """The value that a column takes most often on 64 rows evenly spaced, when it is in more than half of them."""
    if "_cadam_modes" not in prob.__dict__:
        t0, b = time.perf_counter(), np.zeros(prob.d)
        lib().majority(_ptr(prob._X), prob.n, prob.d, 64, _ptr(b))
        prob._cadam_modes, prob._cadam_modes_seconds = b, time.perf_counter() - t0
    return prob._cadam_modes


def prepare(prob, form, dtype, met=0):
    """The data in the form "dense" or "csr", in "float64" or "float32", in the variables W or (met) V; kept with the problem; the seconds of the conversion are kept too.
    Keys: X, ldx | val, ind, ptr, base, coef of the run; o* and e* the same in the variables of W, in the precision of the run and in double (objective)."""
    cache = prob.__dict__.setdefault("_cadam", {})
    key = (form, dtype, int(bool(met)))
    if key in cache:
        return cache[key]
    so, X, n, d = lib(), prob._X, prob.n, prob.d
    dense, ld = isinstance(X, np.ndarray), (d + 7) // 8 * 8
    if dense and not (X.flags.c_contiguous and X.dtype == np.float64):
        raise ValueError("cadam: dense data must be a C-ordered float64 array")
    if form == "dense" and not dense:
        raise ValueError("cadam: sparse data are never made dense")

    def rows(Z):                                           # float32 copy, lines padded to a multiple of 8
        out = aligned(n * ld, np.float32)
        so.to_float(_ptr(Z), n, d, _ptr(out), ld)
        return out

    if met:
        t0, P, O = time.perf_counter(), metric(prob), prepare(prob, form, dtype)
        D, u, cs = P
        pad = lambda v, t=np.float64: np.concatenate([v, np.zeros(ld - d + 8)]).astype(t)  # noqa: E731
        R = dict(O, D=pad(D), u=pad(u), cs=cs, setup=O["seconds"])
        turn = lambda Z: Z * D - cs * np.outer((Z * D) @ u, u)  # noqa: E731       rows Z -> rows S'x
        if form == "dense":
            Z = aligned(n * ld, np.float64)
            Z[:] = 0.0
            for i in range(0, n, 4096):
                Z[:n * ld].reshape(n, ld)[i:i + 4096, :d] = turn(X[i:i + 4096])
            R.update(X=Z if dtype == "float64" else Z.astype(np.float32), ldx=ld, pad=1)
        else:
            v = O["evale"] * D[O["ind"]]
            co = -cs * np.add.reduceat(np.append(v * u[O["ind"]], 0.0), np.minimum(O["ptr"][:-1], len(v))) * (np.diff(O["ptr"]) > 0)
            R.update(val=v.astype(dtype), coef=co.astype(dtype), base=None if O["ebase"] is None else pad(turn(O["ebase"][None, :d])[0], dtype))
        R["metric_seconds"] = time.perf_counter() - t0
        cache[key] = R
        return R
    for _ in range(2):                                     # the first conversion also pays for pages the system had never given: the second counts
        t0 = time.perf_counter()
        D = {"y": prob._y.astype(np.int32), "base": None, "coef": None, "pad": 0}
        if form == "dense":
            D.update(X=X, ldx=d)
            if dtype == "float32":
                D.update(X=rows(X), ldx=ld, pad=1)
        elif dense:
            prob.__dict__.pop("_cadam_modes", None)
            b = modes(prob)
            b = b if b.any() else None
            val, ind, ptr = np.empty(n * d, dtype=dtype), np.empty(n * d, dtype=np.int32), np.empty(n + 1, dtype=np.int64)
            nz = (so.to_csr_d if dtype == "float64" else so.to_csr_s)(_ptr(X), n, d, _ptr(b), _ptr(val), _ptr(ind), _ptr(ptr))
            D.update(val=val[:nz], ind=ind[:nz], ptr=ptr)  # the places never written take no memory
            if b is not None:
                D["base"] = np.concatenate([b, np.zeros(ld - d + 8)]).astype(dtype)
        else:
            D.update(val=X.data.astype(dtype, copy=False), ind=X.indices.astype(np.int32, copy=False), ptr=X.indptr.astype(np.int64))
        D["seconds"] = time.perf_counter() - t0
    if form == "dense":
        D.update(oX=D["X"], oldx=D["ldx"], eX=X, eldx=d)
    else:                                                  # the objective is always computed in double
        E = D if dtype == "float64" else prepare(prob, form, "float64")
        D.update(oval=D["val"], obase=D["base"], evale=E["val"], ebase=E["base"])
    cache[key] = D
    return D


def density(prob):
    """Share of the numbers that a CSR form keeps: nonzero ones; dense arrays: those that differ from the usual value of their column (`modes`), on at most 1,000 rows, evenly spaced."""
    if "_cadam_density" not in prob.__dict__:
        X = prob._X
        prob._cadam_density = float((X[::max(1, prob.n // 1000)] != modes(prob)).mean()) if isinstance(X, np.ndarray) else X.nnz / (prob.n * prob.d)
    return prob._cadam_density


def touched(prob, b):
    """Mean share of the columns that a batch of b rows touches (sparse data)."""
    if "_cadam_cols" not in prob.__dict__:
        prob._cadam_cols = np.bincount(prob._X.indices, minlength=prob.d) / prob.n
    return float((1.0 - (1.0 - np.minimum(prob._cadam_cols, 1.0)) ** b).mean())


# ns per row, one fast core: (dense rows), (common row + few numbers), fitted on 960 cases measured on invented 0/1 columns, centred and scaled (K 2 to 26, d 40 to 800, n 2,000 to 40,000,
# densities 0.02 to 0.5, batches 32 and 1,024). Taking the form with the smaller fitted cost loses on average 0.4 to 1.0 % (K > 2) or 0.8 to 2.3 % (K = 2) against the faster form, at most a factor 1.7.
FORMS = {("float64", 1): ((2.685, 0.337, 0.433, 0.921), (21.58, 0.353, 0.361, 0.555)), ("float64", 2): ((5.65, 2.278, 0.279, 0.459, 2.731), (23.70, 1.117, 0.059, 0.622, 2.835)),
         ("float32", 1): ((4.458, 0.113, 0.586, 0.304), (22.84, 0.291, 0.289, 0.274)), ("float32", 2): ((3.956, 3.692, 0.238, 0.476, 1.983), (16.18, 2.318, 0.239, 0.563, 2.264))}


def form_costs(n, d, K, b, rho, dtype):
    """Fitted ns per row of both forms (FORMS); rho: `density`. One nonzero number costs as much as a vector of numbers of a dense row; `far`: the rows are not in the second cache."""
    lanes = 4 if dtype == "float64" else 8
    far = float(n * d * 32 / lanes > 1.5e6)
    if K == 2:
        x, z = (1.0, d / lanes, far * d / lanes, d / b), (1.0, d * rho, far * d * rho, d / b)
    else:
        k = (K + 7) // 8 * 8 / lanes
        x, z = (1.0, K / lanes, K * d / lanes, far * d / lanes, K * d / lanes / b), (1.0, k, d * rho, d * rho * k, d * k / b)
    return tuple(float(np.dot(c, v)) for c, v in zip(FORMS[(dtype, 1 if K == 2 else 2)], (x, z)))


def plan(prob, b, dtype="float64", met=0):
    """Which loops: {"form", "blas", "wait"}, from the sizes and the density alone (same choice on every machine); `fastest` measures instead."""
    K, d = (1 if prob.K == 2 else prob.K), prob.d
    if isinstance(prob._X, np.ndarray):
        dense, csr = form_costs(prob.n, d, prob.K, min(b, prob.n), density(prob), dtype)
        return {"form": "csr" if csr < dense else "dense", "blas": int(dense <= csr and K >= 64 and b >= 64 and dtype == "float64"), "wait": 0}
    return {"form": "csr", "blas": 0, "wait": int(not met and K * d * (24 if dtype == "float64" else 12) > 2 ** 21 and touched(prob, b) < 0.3)}


# ------------------------------------------------------------------ one run
def run_full(prob, config=None, seed=0, budget=100, targets=TARGETS, timed=False, dtype=None, perm="c", grid=None, upp=None, unit=48,
             repeats=1, screen=False, seconds=None, trace=False, **force):
    """As `run`; returns {"points", "W", "A", "status", "plan", "setup"}. force: form, blas, wait of `plan`. upp: updates per pass seen by the
    schedule (default ceil(n/b)). repeats: number of clock-only runs when timed (the median of each point is kept). seconds: limit on the run's own clock, looked at at the checkpoints.
    trace: "trace" holds the iterate (the average if cfg asks for it), K x d, at every point.
    screen (tuning, float32): F is computed from scores in single precision while the gap is above 1e-4 (error of F about 1e-8 to 1e-7)."""
    cfg = dict(DEFAULT, **(config or {}))
    so, n, b, met = lib(), prob.n, int(min(cfg["b"], prob.n)), int(bool(cfg["metric"]))
    dtype = dtype or cfg.get("dtype", "float64")
    pl = dict(plan(prob, b, dtype, met), **{k: cfg[k] for k in ("form", "blas", "wait") if k in cfg}, **force)
    if cfg["lazy"]:
        pl.update(form="csr", wait=0, blas=0)
        if met or isinstance(prob._X, np.ndarray) and modes(prob).any():
            raise ValueError("cadam: the lazy update needs sparse data in their own variables")
    if pl["wait"] and (met or isinstance(prob._X, np.ndarray)):
        raise ValueError("cadam: wait needs sparse data in their own variables (a common row, or the metric, moves every column at each update)")
    D = prepare(prob, pl["form"], dtype, met)
    a = Args(n=n, d=prob.d, K=prob.K, b=b, seed=seed, lam=prob.lam, lr=cfg["lr"], b1=cfg["beta1"], b2=cfg["beta2"], eps=cfg["eps"], a=cfg["a"],
             warm=cfg["warm"], tau=cfg["tau"], grow=cfg["grow"], upp=upp or -(-n // b), sched=SCHED[cfg["sched"]], unit=unit, lazy=int(bool(cfg["lazy"])), wait=pl["wait"],
             blas=pl["blas"], nest=int(bool(cfg["nest"])), pad=D["pad"], limit=seconds or 0.0, y=_ptr(D["y"]), dgemm=_LIB["dgemm"], sgemm=_LIB["sgemm"], maxupd=2 ** 62)
    a.avg = 0 if cfg["avg"] == "none" else (2 if timed else 1)       # timed: a configuration that uses the average stops when the average arrives
    if met:
        a.D, a.u, a.cs = _ptr(D["D"]), _ptr(D["u"]), D["cs"]
    if pl["form"] == "dense":
        a.X, a.ldx, a.Xo, a.ldxo, a.Xe, a.ldxe = _ptr(D["X"]), D["ldx"], _ptr(D["oX"]), D["oldx"], _ptr(D["eX"]), D["eldx"]
    else:
        a.val, a.ind, a.ptr, a.base, a.coef = (_ptr(D[k]) for k in ("val", "ind", "ptr", "base", "coef"))
        a.valo, a.baseo, a.vale, a.basee = (_ptr(D[k]) for k in ("oval", "obase", "evale", "ebase"))
        if cfg["lazy"]:
            reach = 1.0 - (1.0 - np.minimum(1.0, np.bincount(D["ind"][:D["ptr"][-1]], minlength=prob.d) / n)) ** b
            a.reach = _ptr(reach)
    g = np.array([x * n - 1e-6 for x in (grid or fine_grid(budget))])
    a.grid, a.ngrid = _ptr(g), len(g)
    scale = (prob.f0 - prob.fref) if prob.fref is not None else np.nan
    tg = [t for t in targets if t > 0]
    a.fstop = prob.fref + min(tg) * scale if tg and prob.fref is not None else -np.inf

    def stream():
        if perm == "c":
            return PERM()
        draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])      # the stream of core.batches, order "rr"
        return PERM(lambda p: C.memmove(p, draw.permutation(n).astype(np.int32).tobytes(), 4 * n) and None)

    out, status, fn = np.zeros((len(g) + 1, 5)), C.c_int64(0), so.run_d if dtype == "float64" else so.run_s
    W, A = np.zeros((prob.K, prob.d)), np.zeros((prob.K, prob.d))
    a.Wout, a.Aout, a.eval, a.perm = _ptr(W), _ptr(A), 2 if screen else 1, stream()
    path = np.full((len(g) + 1, prob.K, prob.d), np.nan) if trace else None
    a.trace = _ptr(path)
    a.fscreen = prob.fref + 1e-4 * scale if screen else 0.0
    m = fn(C.addressof(a), _ptr(out), C.addressof(status))
    pts = out[:m].copy()
    if timed:
        a.eval, a.maxupd, a.limit, clocks = 0, int(pts[-1, 4]), 0.0, []
        for _ in range(max(1, int(repeats))):
            a.perm = stream()
            m2 = fn(C.addressof(a), _ptr(out), C.addressof(C.c_int64(0)))
            assert m2 == m
            clocks.append(out[:m, 1].copy())
        pts[:, 1] = np.median(clocks, axis=0)
    pts[:, 0] /= n
    pts[:, 1] += D["seconds"]
    if prob.fref is not None:
        pts[:, 2:4] = (pts[:, 2:4] - prob.fref) / scale
    return {"points": [[float(x) for x in q[:4]] + [int(q[4])] for q in pts], "W": W, "A": A if a.avg else None, "setup": D["seconds"],
            "status": ("complete", "reached", "not finite", "seconds used up")[status.value], "plan": pl, "trace": path[:m] if trace else None}


def run(problem, config=None, seed=0, budget=100, targets=TARGETS, timed=False, **kw):
    """Points [passes, seconds, gap of the last iterate, gap of the average (nan if not asked), updates] at the checkpoints of the design. The run
    stops when the gap is at or below the smallest target (timed: of the iterate that the configuration uses; otherwise: of both)."""
    return run_full(problem, config, seed, budget, targets, timed, **kw)["points"]


def forms(problem, met=0):
    """The versions of the loops that can be the fastest one for some batch: {"form", "blas", "wait"}."""
    if not isinstance(problem._X, np.ndarray):
        return [dict(form="csr", blas=0, wait=0)] + ([] if met else [dict(form="csr", blas=0, wait=1)])
    return [dict(form="dense", blas=0, wait=0)] + ([dict(form="dense", blas=1, wait=0)] if problem.K >= 32 else []) + ([dict(form="csr", blas=0, wait=0)] if density(problem) < 0.6 else [])


def fastest(problem, cfg, seed, targets, budget=100, repeats=3, dtypes=("float64", "float32")):
    """`cfg` with the version of the loops (keys dtype, form, blas, wait) that takes it in the smallest measured time to the smallest target, conversion of
    the data included. To be called alone on a machine, before the timed runs. Returns (config, {version: seconds})."""
    col, res = (2 if dict(DEFAULT, **cfg)["avg"] == "none" else 3), {}
    for t in dtypes:
        for f in forms(problem, dict(DEFAULT, **cfg)["metric"]):
            v = dict(f, dtype=t)
            pts = run_full(problem, dict(cfg, **v), seed, budget, targets, True, repeats=repeats)["points"]
            res[(t,) + tuple(f.values())] = (next((p[1] for p in pts if p[col] <= min(targets)), np.inf), v)
    best = min(res.values(), key=lambda x: x[0])
    return dict(cfg, **best[1]), {k: v[0] for k, v in res.items()}


def timing_entry(problem, cfg, seed, targets, budget=100, seconds=None):
    """Entry for timing.py (stack "compiled", "adam/recognized/cadam.py:timing_entry"): points [passes, seconds, gap] of the iterate that cfg uses.
    seconds: limit on the run's own clock. With the key "metric" the seconds hold neither the column statistics nor the change of variables (docstring)."""
    col = 2 if dict(DEFAULT, **(cfg or {}))["avg"] == "none" else 3
    return [[p[0], p[1], p[col]] for p in run(problem, cfg, seed, budget, targets, timed=True, seconds=seconds)]


def objective(prob, W, form=None, blas=0):
    """F(W) by the compiled loops (check)."""
    D = prepare(prob, form or plan(prob, 128)["form"], "float64")
    a = Args(n=prob.n, d=prob.d, K=prob.K, lam=prob.lam, y=_ptr(D["y"]), blas=blas, dgemm=lib() and _LIB["dgemm"])
    if "X" in D:
        a.Xe, a.ldxe = _ptr(D["X"]), prob.d
    else:
        a.vale, a.ind, a.ptr, a.basee = _ptr(D["val"]), _ptr(D["ind"]), _ptr(D["ptr"]), _ptr(D["base"])
    W = np.ascontiguousarray(W, dtype=np.float64)
    return lib().objective(C.addressof(a), _ptr(W))


def ops(n, d, K, b, nnz=None, avg=False, nest=0, metric=0, updates=None):
    """Multiplications of one pass (divisions, square roots and exponentials count as one each): for a row, 2 Ke per nonzero number (scores, gradient)
    and 2 Ke for the softmax (2 for two classes); for an update, Ke d times 7: ridge, m, v (2), square root, division, step (the constants 1/b, 1 - beta1, 1 - beta2 go
    into the residuals and the step), 1 for the average, 1 for the Nesterov form, 4 for the ridge in the metric. Ke = 1 for two classes, K otherwise; nnz: nonzero numbers of the data (default n d); updates: of one pass (default ceil(n/b))."""
    Ke, nnz = (1 if K == 2 else K), (n * d if nnz is None else nnz)
    return 2.0 * Ke * nnz + 2.0 * n * Ke + (updates or -(-n // min(b, n))) * Ke * d * (7.0 + bool(avg) + bool(nest) + 4 * bool(metric))


# ------------------------------------------------------------------ tuning
SCHEDULES = (("const", 0), ("sqrt", 0)) + tuple(("exp", q) for q in (0.5, 0.75, 0.9, 0.95, 0.98)) + tuple((k, T) for k in ("cos", "lin") for T in (3, 10, 30, 60, 100))
STEPS = tuple(float(f"{x:.4g}") for x in np.geomspace(1e-4, 3.0, 13))


def stage1(n, b=128):
    """The 884 configurations of stage 1 (1,105 when n < 5000): 13 steps, 17 schedules, batches 32, b, 512, 2048 (and 8), at most n (design, Section 4)."""
    bs = sorted({min(x, n) for x in ((8,) if n < 5000 else ()) + (32, b, 512, 2048)})
    return [dict(lr=lr, sched=k, a=a, b=x, avg="ema1") for x in bs for k, a in SCHEDULES for lr in STEPS]


def measure(problem, batches, dtype="float64", seconds=0.02):
    """Seconds per pass at each batch size, first pass and preparation excluded: median of three runs. To be called alone on a machine."""
    out = {}
    for b in batches:
        def one(s, m):
            q = run_full(problem, dict(b=b), s, m, (), grid=[1, m], dtype=dtype, timed=True)["points"]
            return (q[-1][1] - q[0][1]) / (m - 1)
        m = int(min(500, max(3, seconds / one(0, 3))))
        out[b] = float(np.median([one(s, m) for s in range(3)]))
    return out


_G = {}


def _work(job):
    """Every seed of one configuration, in order. scores[c, i, u, g]: mean cost over the first two seeds of candidate (configuration c, iterate i = last
    or average), in unit u (passes, seconds), to gap g; inf when a seed does not arrive."""
    c, prob, cfg, G = job, _G["prob"], _G["configs"][job], _G
    tg, T, lines = G["targets"], len(G["targets"]), []
    sc = np.frombuffer(G["scores"]).reshape(len(G["configs"]), 2, 2, T)
    sp = G["pass_seconds"].get(cfg["b"], 0.0)
    prev = []                                              # arrivals of the seeds already run: arrays (2, T)
    for s in G["seeds"]:
        budget, want = float(G["budget"]), np.ones((2, T), dtype=bool)
        if G["keep"]:
            if prev:                                       # a candidate that missed a gap once has an infinite median of two
                want &= np.isfinite(prev[0]) if len(prev) == 1 else True
            lim = np.zeros((2, T))                         # passes beyond which the candidate is out of the best `keep`, in both units
            for u, unit in enumerate((1.0, sp)):
                if unit > 0:
                    k = np.partition(sc[:, :, u].reshape(-1, T), G["keep"] - 1, axis=0)[G["keep"] - 1]
                    lim = np.maximum(lim, 2 * k / unit - (np.where(np.isfinite(prev[0]), prev[0], 0.0) if prev else 0.0))
            want &= lim > 0
            budget = min(budget, float(np.max(np.where(want, lim, 0.0))) * (1 + 1e-9)) if len(prev) < 2 else budget
        if not want.any() or budget < 0.05:
            lines.append({"c": c, "seed": s, "skipped": True})
            prev.append(np.full((2, T), np.inf))
            continue
        gaps = [g for j, g in enumerate(tg) if want[:, j].any()]
        g = [x for x in fine_grid(G["budget"]) if x <= budget] or [0.05]
        t0 = time.process_time()
        r = run_full(prob, cfg, s, G["budget"], gaps, dtype=G["dtype"], grid=g, screen=G["dtype"] == "float32")
        P = np.array([p[:4] for p in r["points"]])
        first = np.full((2, T), np.inf)
        for i in range(2):
            for j, x in enumerate(tg):
                hit = np.flatnonzero(P[:, 2 + i] <= x)
                if len(hit):
                    first[i, j] = P[hit[0], 0]
        prev.append(first)
        lines.append({"c": c, "seed": s, "last": first[0].tolist(), "avg": first[1].tolist(), "passes": P[-1, 0], "gap": P[-1, 2], "gap_avg": P[-1, 3],
                      "cut": bool(g[-1] < min(G["budget"], cfg["a"] if cfg["sched"] in ("cos", "lin") else np.inf) and r["status"] == "complete"),
                      "status": r["status"], "cpu": time.process_time() - t0})
        if len(prev) == 2:
            m = (prev[0] + prev[1]) / 2
            sc[c, :, 0], sc[c, :, 1] = m, m * sp if sp else np.inf
    return lines


def grid(problem, configs, seeds=(0, 1), budget=100, workers=8, targets=TARGETS, keep=0, pass_seconds=None, dtype="float32"):
    """Tuning runs, one process per core, the data shared (made before the processes are created). One record per (configuration, seed): {"c", "seed",
    "last", "avg": passes at the first checkpoint at or below each target, for the last iterate and for the average (inf: not reached), "passes", "gap",
    "gap_avg", "cut", "status", "cpu"}.
    keep = m > 0: runs that cannot matter are shortened, without any loss for the m best candidates (configuration, iterate) of each target, in passes and,
    with pass_seconds = {batch: seconds per pass}, in seconds: the score is the mean of the first two seeds, so a candidate is out as soon as the passes
    made exceed twice the m-th best score so far (minus the first seed's passes), or when its first seed missed the target. Shortened runs have "cut" or "skipped"."""
    configs = [dict(DEFAULT, avg="ema1") if c is None else dict(DEFAULT, **c) for c in configs]
    for form, met in {(plan(problem, min(c["b"], problem.n), dtype, c["metric"])["form"], c["metric"]) for c in configs} | ({("csr", 0)} if any(c["lazy"] for c in configs) else set()):
        prepare(problem, form, dtype, met)
    _G.update(prob=problem, configs=configs, seeds=tuple(seeds), budget=budget, targets=tuple(targets), keep=keep, dtype=dtype,
              pass_seconds=pass_seconds or {}, scores=mp.RawArray("d", [np.inf] * (len(configs) * 4 * len(targets))))
    order = np.random.default_rng(0).permutation(len(configs)).tolist()
    if workers <= 1:
        return [x for c in order for x in _work(c)]
    with mp.get_context("fork").Pool(workers) as pool:
        return [x for r in pool.imap_unordered(_work, order, chunksize=1) for x in r]


def best(configs, records, target_index, keep=20, pass_seconds=None):
    """The `keep` best candidates [(score, configuration number, "last" or "avg"), ...]: median over the seeds of the passes (or seconds)."""
    by = {}
    for r in records:
        for k in ("last", "avg"):
            by.setdefault((r["c"], k), []).append(r[k][target_index] if k in r else np.inf)
    out = []
    for (c, k), v in by.items():
        m = np.median(v) if np.isfinite(np.sort(v)[len(v) // 2]) else np.inf
        if np.isfinite(m):
            out.append((float(m * (pass_seconds[configs[c]["b"]] if pass_seconds else 1.0)), c, k))
    return sorted(out)[:keep]
