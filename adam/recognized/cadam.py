#!/usr/bin/env python3
"""Compiled Adam: the opponent of the test on recognized benchmarks, as fast as one core allows (loops: cadam.c, compiled at first use).

Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (page 2), on the minibatch gradient of the softmax loss with its exact ridge; design:
paper/adam/notes/v3_recognized_benchmarks.md, Sections 4 and 5. Written on the side of Adam, without reading the new method.

  run(problem, config, seed, budget, targets, timed) -> [[passes, seconds, gap of the last iterate, gap of the average, updates], ...]
  grid(problem, configs, seeds, budget, workers)     -> one short record per (config, seed)
  ops(n, d, K, b, nnz)                               -> multiplications of one pass

CONFIG: the dictionary of adam_star.config: lr, sched, a, b, avg, lazy, warm, beta1, beta2, eps, tau, grow (missing ones: DEFAULT below). With t the updates
already made, U = ceil(n/b) the updates of a pass and p = t/U, the step of the next update is
    const lr | sqrt lr/sqrt(t+1) | inv lr/(1 + p/a) | exp lr a^p | cos lr (1 + cos(pi p/a))/2 | lin lr (1 - p/a)       a = horizon in passes; the run ends there
times min(1, (t+1)/(warm U)) if warm > 0. Optional keys: dtype ("float64", the default, or "float32"), form, blas, wait (see `plan` and `fastest`). avg = "none" or "ema1": exponential average A += (W - A)/U after every update, divided by
1 - (1 - 1/U)^t (time constant one pass, bias corrected as in Algorithm 1); tau: time constant in passes, 1/(tau U) in place of 1/U. grow = g > 0: the batch
doubles every g passes (at most n); p is still the number of passes made, and U is that of the current batch.

CONVENTIONS: W starts at 0; one fresh permutation per pass, cut in blocks of b rows; the last block of a pass is shorter when b does not divide n and its
gradient is the mean over its own rows; b >= n: full gradient. Two classes: only the row of class 1 is kept, the other one is its opposite at every
update (start at 0, opposite residuals), so the iterates are the same.

WHAT MAKES IT FAST (all versions give the same iterates up to rounding, except dtype "float32" and lazy)
  * rows are read where they are, eight at a time, scores and gradient while the rows are in the first cache, the next rows are asked for in advance;
    many classes: rows copied by blocks and dgemm of scipy's OpenBLAS;  * square root and division by Newton steps from single precision;
  * matrices with many zeros are used in CSR form;  * large sparse problems ("wait"): a column that no row of the batch touches follows a recursion
    of its own (only the ridge moves it), so it is left alone and brought up to date, all missed updates in a row, when a batch needs it: same
    iterates, less traffic with the memory;  * permutations by a small generator in C (perm="numpy": the stream of core.batches).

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
DEFAULT = {"lr": 1e-3, "sched": "const", "a": 0, "b": 128, "avg": "none", "lazy": 0, "warm": 0.0, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "tau": 1.0, "grow": 0.0}
SCHED = {"inv": -1, "const": 0, "sqrt": 1, "exp": 2, "cos": 3, "lin": 4}
TARGETS = (1e-2, 1e-3, 1e-6, 1e-9)
GEMM = C.CFUNCTYPE(None, *([C.c_void_p] * 13))
PERM = C.CFUNCTYPE(None, C.c_void_p)


class Args(C.Structure):
    _fields_ = [(k, C.c_int64) for k in ("n", "d", "K", "b", "seed")] + [("X", C.c_void_p), ("ldx", C.c_int64)] + \
        [(k, C.c_void_p) for k in ("val", "ind", "ptr", "Xe", "vale")] + [("ldxe", C.c_int64), ("y", C.c_void_p)] + \
        [(k, C.c_double) for k in ("lam", "lr", "b1", "b2", "eps", "a", "warm", "upp", "tau", "grow")] + \
        [(k, C.c_int64) for k in ("sched", "avg", "blas", "wait", "lazy", "unit")] + [("reach", C.c_void_p), ("fstop", C.c_double), ("fscreen", C.c_double)] + \
        [(k, C.c_int64) for k in ("eval", "maxupd", "ngrid")] + [("grid", C.c_void_p), ("perm", PERM), ("dgemm", C.c_void_p),
                                                                 ("sgemm", C.c_void_p), ("Wout", C.c_void_p), ("Aout", C.c_void_p)]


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
        for f in (so.to_csr_d, so.to_csr_s):
            f.argtypes, f.restype = [C.c_void_p, C.c_int64, C.c_int64] + [C.c_void_p] * 3, C.c_int64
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


def prepare(prob, form, dtype):
    """The data in the form "dense" or "csr", in "float64" or "float32"; kept with the problem; the seconds of the conversion are kept too."""
    cache = prob.__dict__.setdefault("_cadam", {})
    key = (form, dtype)
    if key in cache:
        return cache[key]
    so, X, n, d = lib(), prob._X, prob.n, prob.d
    dense = isinstance(X, np.ndarray)
    if dense and not (X.flags.c_contiguous and X.dtype == np.float64):
        raise ValueError("cadam: dense data must be a C-ordered float64 array")
    for _ in range(2):                                     # the first conversion also pays for pages the system had never given: the second counts
        t0 = time.perf_counter()
        D = {"y": prob._y.astype(np.int32)}
        if form == "dense":
            if not dense:
                raise ValueError("cadam: sparse data are never made dense")
            D.update(X=X, ldx=d)
            if dtype == "float32":
                ld = (d + 7) // 8 * 8
                raw = np.empty(n * ld + 16, dtype=np.float32)
                D["X"] = raw[(-raw.ctypes.data % 64) // 4:][:n * ld]
                so.to_float(_ptr(X), n, d, _ptr(D["X"]), ld)
                D["ldx"] = ld
        elif dense:
            val, ind, ptr = np.empty(n * d, dtype=dtype), np.empty(n * d, dtype=np.int32), np.empty(n + 1, dtype=np.int64)
            nz = (so.to_csr_d if dtype == "float64" else so.to_csr_s)(_ptr(X), n, d, _ptr(val), _ptr(ind), _ptr(ptr))
            D.update(val=val[:nz], ind=ind[:nz], ptr=ptr)  # the places never written take no memory
        else:
            D.update(val=X.data.astype(dtype, copy=False), ind=X.indices.astype(np.int32, copy=False), ptr=X.indptr.astype(np.int64))
        D["seconds"] = time.perf_counter() - t0
    if form == "csr":                                      # the objective is always computed in double
        D["vale"] = D["val"] if dtype == "float64" else (prepare(prob, form, "float64")["val"] if dense else X.data)
    cache[key] = D
    return D


def density(prob):
    """Share of nonzero numbers; dense arrays: on at most 1,000 rows, evenly spaced."""
    if "_cadam_density" not in prob.__dict__:
        X = prob._X
        prob._cadam_density = float((X[::max(1, prob.n // 1000)] != 0).mean()) if isinstance(X, np.ndarray) else X.nnz / (prob.n * prob.d)
    return prob._cadam_density


def touched(prob, b):
    """Mean share of the columns that a batch of b rows touches (sparse data)."""
    if "_cadam_cols" not in prob.__dict__:
        prob._cadam_cols = np.bincount(prob._X.indices, minlength=prob.d) / prob.n
    return float((1.0 - (1.0 - np.minimum(prob._cadam_cols, 1.0)) ** b).mean())


def plan(prob, b, dtype="float64"):
    """Which loops: {"form", "blas", "wait"}. Rule fixed on measured seconds (test_cadam.py plans); `fastest` measures instead."""
    K, d, sp = (1 if prob.K == 2 else prob.K), prob.d, not isinstance(prob._X, np.ndarray)
    lanes = 4 if dtype == "float64" else 8                 # numbers per vector; cost of a nonzero number in CSR, of a number in a row, in vectors
    csr = density(prob) * (1.25 if K == 1 else (K + 7) // 8 * 8 / lanes + 1.0)
    if not sp and csr > 0.9 * K / lanes:
        return {"form": "dense", "blas": int(K >= 64 and b >= 64 and lanes == 4), "wait": 0}
    return {"form": "csr", "blas": 0, "wait": int(sp and K * d * 96 // lanes > 2 ** 21 and touched(prob, b) < 0.3)}


# ------------------------------------------------------------------ one run
def run_full(prob, config=None, seed=0, budget=100, targets=TARGETS, timed=False, dtype=None, perm="c", grid=None, upp=None, unit=48,
             repeats=1, screen=False, **force):
    """As `run`; returns {"points", "W", "A", "status", "plan", "setup"}. force: form, blas, wait of `plan`. upp: updates per pass seen by the
    schedule (default ceil(n/b)). repeats: number of clock-only runs when timed (the median of each point is kept).
    screen (tuning, float32): F is computed from scores in single precision while the gap is above 1e-4 (error of F about 1e-8 to 1e-7)."""
    cfg = dict(DEFAULT, **(config or {}))
    so, n, b = lib(), prob.n, int(min(cfg["b"], prob.n))
    dtype = dtype or cfg.get("dtype", "float64")
    pl = dict(plan(prob, b, dtype), **{k: cfg[k] for k in ("form", "blas", "wait") if k in cfg}, **force)
    if cfg["lazy"]:
        pl.update(form="csr", wait=0, blas=0)
    D = prepare(prob, pl["form"], dtype)
    a = Args(n=n, d=prob.d, K=prob.K, b=b, seed=seed, lam=prob.lam, lr=cfg["lr"], b1=cfg["beta1"], b2=cfg["beta2"], eps=cfg["eps"], a=cfg["a"],
             warm=cfg["warm"], tau=cfg["tau"], grow=cfg["grow"], upp=upp or -(-n // b), sched=SCHED[cfg["sched"]], unit=unit, lazy=int(bool(cfg["lazy"])), wait=pl["wait"],
             blas=pl["blas"], y=_ptr(D["y"]), dgemm=_LIB["dgemm"], sgemm=_LIB["sgemm"], maxupd=2 ** 62)
    a.avg = 0 if cfg["avg"] == "none" else (2 if timed else 1)       # timed: a configuration that uses the average stops when the average arrives
    if pl["form"] == "dense":
        a.X, a.ldx, a.Xe, a.ldxe = _ptr(D["X"]), D["ldx"], _ptr(prob._X), prob.d
    else:
        a.val, a.ind, a.ptr, a.vale = (_ptr(D[k]) for k in ("val", "ind", "ptr", "vale"))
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
    a.fscreen = prob.fref + 1e-4 * scale if screen else 0.0
    m = fn(C.addressof(a), _ptr(out), C.addressof(status))
    pts = out[:m].copy()
    if timed:
        a.eval, a.maxupd, clocks = 0, int(pts[-1, 4]), []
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
            "status": ("complete", "reached", "not finite")[status.value], "plan": pl}


def run(problem, config=None, seed=0, budget=100, targets=TARGETS, timed=False, **kw):
    """Points [passes, seconds, gap of the last iterate, gap of the average (nan if not asked), updates] at the checkpoints of the design. The run
    stops when the gap is at or below the smallest target (timed: of the iterate that the configuration uses; otherwise: of both)."""
    return run_full(problem, config, seed, budget, targets, timed, **kw)["points"]


def fastest(problem, cfg, seed, targets, budget=100, repeats=3, dtypes=("float64", "float32")):
    """`cfg` with the version of the loops (keys dtype, form, blas, wait) that takes it in the smallest measured time to the smallest target, conversion of
    the data included. To be called alone on a machine, before the timed runs. Returns (config, {version: seconds})."""
    col, res = (2 if dict(DEFAULT, **cfg)["avg"] == "none" else 3), {}
    forms = [("csr", 0, 0), ("csr", 0, 1)] if not isinstance(problem._X, np.ndarray) else [("dense", 0, 0), ("dense", 1, 0)] + \
        ([("csr", 0, 0)] if density(problem) < 0.6 else [])
    for t in dtypes:
        for f in forms:
            v = dict(zip(("form", "blas", "wait"), f), dtype=t)
            pts = run_full(problem, dict(cfg, **v), seed, budget, targets, True, repeats=repeats)["points"]
            res[(t,) + f] = (next((p[1] for p in pts if p[col] <= min(targets)), np.inf), v)
    best = min(res.values(), key=lambda x: x[0])
    return dict(cfg, **best[1]), {k: v[0] for k, v in res.items()}


def timing_entry(problem, cfg, seed, targets, budget=100):
    """Entry for timing.py (stack "compiled", "adam/recognized/cadam.py:timing_entry"): points [passes, seconds, gap] of the iterate that cfg uses."""
    col = 2 if dict(DEFAULT, **(cfg or {}))["avg"] == "none" else 3
    return [[p[0], p[1], p[col]] for p in run(problem, cfg, seed, budget, targets, timed=True)]


def objective(prob, W, form=None, blas=0):
    """F(W) by the compiled loops (check)."""
    D = prepare(prob, form or plan(prob, 128)["form"], "float64")
    a = Args(n=prob.n, d=prob.d, K=prob.K, lam=prob.lam, y=_ptr(D["y"]), blas=blas, dgemm=lib() and _LIB["dgemm"])
    if "X" in D:
        a.Xe, a.ldxe = _ptr(D["X"]), prob.d
    else:
        a.vale, a.ind, a.ptr = _ptr(D["val"]), _ptr(D["ind"]), _ptr(D["ptr"])
    W = np.ascontiguousarray(W, dtype=np.float64)
    return lib().objective(C.addressof(a), _ptr(W))


def ops(n, d, K, b, nnz=None, avg=False):
    """Multiplications of one pass (divisions, square roots and exponentials count as one each): for a row, 2 Ke per nonzero number (scores, gradient)
    and 2 Ke for the softmax (2 for two classes); for an update, Ke d times 11: mean, ridge, m (2), v (3), square root, division, step (1), and 1 for
    the average. Ke = 1 for two classes, K otherwise; nnz: nonzero numbers of the data (default n d)."""
    Ke, nnz = (1 if K == 2 else K), (n * d if nnz is None else nnz)
    return 2.0 * Ke * nnz + 2.0 * n * Ke + -(-n // min(b, n)) * Ke * d * (10.0 + bool(avg))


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
    for form in {plan(problem, min(c["b"], problem.n), dtype)["form"] for c in configs} | ({"csr"} if any(c["lazy"] for c in configs) else set()):
        prepare(problem, form, dtype)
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
