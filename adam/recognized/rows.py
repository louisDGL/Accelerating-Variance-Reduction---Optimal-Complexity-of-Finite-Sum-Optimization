#!/usr/bin/env python3
"""Published stochastic methods for softmax regression that visit ONE ROW AT A TIME (the explicit ones also eight), compiled (loops: rows.c, built at first use): the rivals of the row method, grit.
rivals.py tunes them, timing.py times them. Dense data (sparse data are written out in full first: right reads, no fair seconds; timing_entry refuses them above DENSE numbers).

  Run(prob, cfg, seed)                                    one run: .go(marks) reads rows up to the marks, .last(), .average() give the iterates
  curve(prob, cfg, seed, grid, stop)                   -> [[reads, seconds, gap of the last iterate, gap of the average], ...]: one run for both
  run(prob, cfg, seed, rec)                               method file of the harness
  timing_entry(problem, cfg, seed, targets, budget, seconds) -> [[reads, seconds, gap], ...]: entry for timing.py (stack "compiled", "adam/recognized/rows.py:timing_entry")
  METHODS, STEPS, SECOND                                  the names of the final test (pub_*), grids of the two constants (rivals.py searches them);   ops, memory: multiplications of a pass, bytes beyond the data

cfg: alg (below); order "draws" (independent draws: the law of the papers) or "passes" (one fresh permutation per pass: not in the papers, often better); b = 1 or 8 rows per step (saga, sag, svrg, katyusha: all the rows
of a step at the same point, published step of one row times b); step (multiplier of the published step, 1 = published); c2 (second constant); metric (0: the data as given; 1: columns scaled and mean direction damped, the
metric P of the row method, computed from all the rows and charged one read); out (0 last iterate, 1 running average, weight max(3/(t+3), 1/(0.3 n))); single (1: everything in single precision, as grit;
rivals.py uses it for the seconds when the method still arrives).
Problem in the kept coordinates: phi_i(w) = loss of row i, gradient r_i x_i' (r = p - e_y; two classes: one row w, p = 1/(1 + exp(-2 w.x))); curvature bound L_i = |x_i|^2 / 2; ridge lam, mu = lam.
READS: gradients of rows / n; the full gradients of the loopless methods are counted; row norms needed before the first draw (saga_half, spdhg_opt) and the metric: one read, charged once.
 alg            method, published constants, source (* read on the rendered pages by the agent who wrote pub_rows; + transcription of a method file of this repository, read on rendered pages earlier)
 saga           Defazio, Bach, Lacoste-Julien 2014, eq. (1), Section 2 (+): g = 1/(3 Lmax); table at zero (no first pass)
 saga_half      Schmidt et al. 2015 (arXiv 1504.04406), Section 5, Prop. 1 (+): draws half uniform, half ~ L_i, difference divided by n p_j; no step is printed for SAGA with this law: centre (1/6)(1/Lmax + 1/Lbar)
 sag_ls         SAG with line search: Schmidt, Le Roux, Bach 2017 (arXiv 1309.2388), Algorithm 2, Sections 4.5-4.6 (+): step 1/(L + lam), L from the line search (one row per step)
 sag            the same without line search: 1/(Lmax + lam) (the rule of scikit-learn's solver "sag", from memory)
 svrg           loopless SVRG: Kovalev, Horvath, Richtarik 2020 (arXiv 1901.08689), Algorithm 1, Thm 3.5 (+): eta = 1/(6L), new reference with probability c2 b/n (published: c2 = 1). Residuals of the reference kept
 katyusha       loopless Katyusha: same paper, Algorithm 2, Thm 4.6 (+): theta1 = min(sqrt(2 sigma/(3 p)), 1/2), theta2 = 1/2, p = b/n; step divides L, c2 multiplies theta1
 point_saga     Defazio 2016 (arXiv 1602.02442), Algorithm 1, ridge inside every term, step sqrt((n-1)^2 + 4 n L/mu)/(2 L n) - (1 - 1/n)/(2L) (*); table at zero (*); it keeps a point per row: n K d numbers
 bs_point_saga  Zhou, So, Cheng 2020 (arXiv 2005.12061), Algorithm 3 (*), step 1/alpha, alpha/mu the positive root of the cubic of Theorem 3 (*); for a linear model no table of points is needed; table at zero
 spdhg          Chambolle, Ehrhardt, Richtarik, Schonlieb 2018 (arXiv 1706.04957), Algorithm 1, Thm 6.1, Example 3 (*), uniform sampling. step multiplies tau at constant tau sigma, c2 multiplies tau sigma
 spdhg_opt      the same with the optimal sampling of Example 5 (*)
 da_spdhg       Algorithm 3, Thm 5.1, Remark 6 (*): tau_0 = step / Lmax (the paper gives no value), sigma~_0 the largest value of Remark 6; c2 = m: curvature bound divided by m
 sdca           dual coordinate ascent: Shalev-Shwartz, Zhang 2013; softmax: Yu, Huang, Lin 2011 (+). Exact maximisation over the block of the row; no constant; does not depend on the metric
 isgd           implicit stochastic gradient, no table: step a/(1 + t/b), a = step * 4 / Lbar, b = c2 n (no published value: both tuned)
In the metric P the constants use |x|_P^2, mu = lam min_c M_c (as in the row method) and the ridge is treated by its exact proximal step.

SPEED: written with the same care as the row method (grit): whole vectors of 32 bytes (columns and classes filled up to a multiple of eight), one fused sweep over the iterate per visit, vector exponentials in the
precision of the tables, the row equations solved until the error that their last step can leave is below 1e-6 (single) or 1e-12. What the published methods do by definition stays: one visit after the other, the
mean gradient and the ridge applied at every visit, a point per row in Point-SAGA.
SECONDS: as in cadam.py: a first run evaluates F at the checkpoints, then the same run is done again without any evaluation and only its clock is read. In the clock: conversion of the data (single precision, metric),
norms, metric, constants, sampling tables, orders, loops. Not in the clock: compilation, memory (allocated, touched and set to zero before: the zeros of the tables are free, a choice in favour of these methods), and
the building of the call by python (Run.setup leaves it out; the clock of grit counts its C code only)."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import ctypes as C         # noqa: E402
import functools           # noqa: E402
import shutil              # noqa: E402
import subprocess          # noqa: E402
import tempfile            # noqa: E402
import time                # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np         # noqa: E402

HERE = Path(__file__).resolve().parent
FLAGS = ["-O3", "-march=native", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math", "-fopenmp-simd", "-shared", "-fPIC"]
CODE = {"saga": 1, "saga_half": 1, "sag_ls": 3, "sag": 3, "svrg": 1, "katyusha": 4, "point_saga": 5, "bs_point_saga": 2, "spdhg": 6, "spdhg_opt": 6, "da_spdhg": 6, "sdca": 7, "isgd": 8}
OWN_LAW = ("saga_half", "spdhg_opt")                       # draws that are not uniform: order "draws" only, row norms read in advance
BY_EIGHT = ("saga", "saga_half", "sag", "svrg", "katyusha")
DEF = {"alg": "saga", "order": "draws", "b": 1, "step": 1.0, "c2": 1.0, "metric": 0, "out": 0, "avg": 0.3, "single": 0}
SPEC = {"name": "rows", "hypers": {}, "fixed": {}, "default": lambda prob: dict(DEF), "source": "see the docstring", "needs_dense": True, "role": "published"}
SOURCES = ("rows.c", "rows.py")
INTS, POINTERS, REALS = "alg n d K B plain kind left pos grads chunk".split(), "X Xp x2 y M u W J tab A aux big rowp rows seen perm order keep other save".split(), "lam a T wa snap tol".split()


class Args(C.Structure):
    _fields_ = [(k, C.c_int64) for k in INTS] + [(k, C.c_void_p) for k in POINTERS] + [(k, C.c_double) for k in REALS] + [("par", C.c_double * 8), ("s", C.c_uint64 * 4), ("coin", C.c_uint64 * 4)]


_LIB = {}


def folder():
    """a temporary folder; /dev/shm when the usual place is full (it happens on the network)"""
    for place in (None, "/dev/shm"):
        try:
            t = tempfile.mkdtemp(prefix="rows_", dir=place)
            (Path(t) / "probe").write_bytes(b"0" * 200000)
            return t
        except OSError:
            continue
    raise RuntimeError("no place for the compiled loops: /tmp and /dev/shm are full")


def lib(single=False):
    """The compiled loops: built once per process, deleted as soon as they are loaded."""
    single = bool(single)
    if single not in _LIB:
        t = folder()
        try:
            r = subprocess.run(["gcc", *FLAGS, *(["-DSINGLE"] if single else []), "-o", t + "/rows.so", str(HERE / "rows.c"), "-lm"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if r.returncode:
                raise RuntimeError(r.stdout)
            so = C.CDLL(t + "/rows.so")
        finally:
            shutil.rmtree(t, ignore_errors=True)
        for f in ("go", "start", "draw", "alias", "row_step", "losses", "copy_rows", "moments", "scale_rows"):
            getattr(so, f).restype = None
        so.go.argtypes, so.start.argtypes, so.draw.argtypes, so.alias.argtypes = [C.c_void_p, C.c_void_p, C.c_int64, C.c_void_p], [C.c_void_p], [C.c_void_p, C.c_int64], [C.c_int64] + [C.c_void_p] * 4
        so.losses.argtypes, so.copy_rows.argtypes, so.moments.argtypes = [C.c_int64] * 2 + [C.c_void_p] * 3, [C.c_int64] * 3 + [C.c_void_p] * 3, [C.c_int64] * 2 + [C.c_void_p] * 3
        so.scale_rows.argtypes = [C.c_int64] * 3 + [C.c_void_p] * 3 + [C.c_double] + [C.c_void_p] * 3
        so.row_step.argtypes, so.softmax_of.argtypes, so.softmax_of.restype = [C.c_int64, C.c_void_p, C.c_double, C.c_int, C.c_void_p, C.c_double], [C.c_int64, C.c_void_p, C.c_void_p], C.c_double
        _LIB[single] = so
    return _LIB[single]


# ------------------------------------------------------------------ the data in the coordinates of the method
def dense(prob):
    X = prob._X
    return np.ascontiguousarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float64)


def wide(d):
    """The columns are filled up with zeros to a multiple of eight: the loops run on whole vectors, as those of the row method."""
    return -(-d // 8) * 8


def zeros(shape, R):
    """An array at zero that begins at a multiple of 64 bytes."""
    room = np.zeros(int(np.prod(shape)) * np.dtype(R).itemsize + 64, np.uint8)
    k = -room.ctypes.data % 64
    return room[k:len(room) - 64 + k].view(R).reshape(shape)


def filled(v, w, R, rest=0.0):
    out = np.full(w, rest, R)
    out[:len(v)] = v
    return out


def view(prob, metric=0, single=0, room=None):
    """(M, D, X, u, a, Xp, x2): the columns multiplied by D = sqrt(M), M = 1/(second moment + 4 lam), and P = I - a u u' (u: mean direction of the scaled rows, kept at 1/16 of the trace at most): METRIC(n) of the row method
    (grit_rules.md, Section 2), the statistics of ALL the rows; metric = 0: the data as given. M, X, u, Xp have wide(d) columns. room: (two arrays n x wide(d)) memory for the copies."""
    R = np.float32 if single else np.float64
    X0, so, p = dense(prob), lib(single), lambda x: x.ctypes.data
    n, d = X0.shape
    w, x2 = wide(d), np.empty(n)
    if not metric:
        copy = bool(single or w > d)
        X = (zeros((n, w), R) if room is None else room[0]) if copy else X0
        so.copy_rows(n, d, w, p(X0), p(X) if copy else None, p(x2))
        return np.ones(w, R), np.ones(d), X, np.zeros(w, R), 0.0, X, x2
    X, Xp = [zeros((n, w), R) for _ in range(2)] if room is None else room
    mean, second = np.empty(d), np.empty(d)
    so.moments(n, d, p(X0), p(mean), p(second))
    mean, second = mean / n, second / n
    M = 1 / (second + 4 * prob.lam)
    D = np.sqrt(M)
    u = mean * D
    nu = np.linalg.norm(u)
    u = u / nu if nu > 0 else u
    e = float(nu) ** 2                                              # energy of the mean row
    rest = second @ M - e + n * prob.lam / np.mean(1 / M)           # trace outside u, and the ridge in units of a row
    a = 1 - min(1.0, rest / (15 * e)) if e > 0 else 0.0
    M, u = filled(M, w, R, 1.0), filled(u, w, R)
    so.scale_rows(n, d, w, p(X0), p(D), p(u), a, p(X), p(Xp), p(x2))
    return M, D, X, u, a, Xp if a else X, x2                        # a = 0, centred columns: a diagonal metric, no second copy of the rows


def settings(prob, cfg):
    o = {**DEF, **(cfg or {})}
    if o["alg"] not in CODE:
        raise ValueError(f"unknown method {o['alg']}")
    if o["alg"] == "sdca":
        o["metric"] = 0
    if o["order"] not in ("draws", "passes") or (o["order"] == "passes" and o["alg"] in OWN_LAW):
        raise ValueError(f"{o['alg']}: order {o['order']}")
    if int(o["b"]) != 1 and o["alg"] not in BY_EIGHT:
        raise ValueError(f"{o['alg']} takes one row per step")
    return o


@functools.lru_cache(maxsize=1000)
def states(seed):
    """States of the two generators (order of the rows, coins), from the seed; kept, so that the timed run does not pay for them."""
    return tuple(tuple(map(int, s.generate_state(4, np.uint64))) for s in np.random.SeedSequence(seed).spawn(3)[1:])


class Memory:
    """The arrays of a run, touched and at zero (outside the clock)."""

    def __init__(self, prob, o, copies=False):
        n, d, Ke = prob.n, wide(prob.d), 1 if prob.K == 2 else prob.K
        R = np.float32 if o["single"] else np.float64
        big = (n * Ke * d) if o["alg"] == "point_saga" else 1
        self.arrays = dict(W=zeros((Ke, d), R), J=zeros((Ke, d), R), A=zeros((Ke, d), R), save=zeros((Ke, d), R), tab=zeros((n, 1 if Ke == 1 else wide(Ke)), R), aux=zeros(2 * Ke * d + Ke, R), big=zeros(big, R),
                           seen=np.empty(n, np.int32), perm=np.empty(n, np.int64), order=np.empty(max(8, min(n, 65536) // 8 * 8), np.int64), keep=np.empty(n), other=np.empty(n, np.int64), work=np.empty(n, np.int64))
        self.ones = np.ones(n)                                      # read only
        self.room = [zeros((n, d), R) for _ in range(2 if o["metric"] else 1)] if copies and (o["single"] or o["metric"] or d > prob.d) else None
        self.clear()

    def clear(self):
        for v in self.arrays.values():
            v.fill(0)
        for v in self.room or ():
            v.fill(0)


class Run:
    """One run: everything that the method computes from the data is done here (set-up), then go(marks)."""

    def __init__(self, prob, cfg, seed, average=True, memory=None, seen=None, init=None):
        o = self.cfg = settings(prob, cfg)
        n, d, K, lam, alg, w = prob.n, prob.d, prob.K, prob.lam, o["alg"], wide(prob.d)
        Ke = 1 if K == 2 else K
        self.prob, self.K, self.lib, b = prob, K, lib(o["single"]), int(o["b"])
        self.mem = memory or Memory(prob, o)
        v, (order, coin) = self.mem.arrays, states(seed)
        t = time.perf_counter()                                     # from here to `setup`: all that is computed from the data
        self.view = M, self.D, X, u, a, Xp, x2 = seen or view(prob, o["metric"], o["single"], self.mem.room)
        step, c2, Li = float(o["step"]), float(o["c2"]), 0.5 * x2
        Lmax, Lbar, Mc = Li.max(), Li.mean(), M[:d].astype(np.float64)
        lamL, mu = lam * Mc.max(), lam * Mc.min()
        par, p, rowp, rows, snap, charge = np.zeros(8), None, None, None, 0.0, float(bool(o["metric"]))
        par[7], par[4] = 1, -1
        if alg == "saga":
            par[0] = step * b / (3 * Lmax)
        elif alg == "saga_half":
            p, par[0] = 0.5 / n + 0.5 * Li / Li.sum(), step * b * (1 / Lmax + 1 / Lbar) / 6
        elif alg == "sag_ls":
            par[0], par[1], par[3] = step, -1.0, lamL
        elif alg == "sag":
            par[0] = step * b / (Lmax + lamL)
        elif alg == "svrg":
            par[0], par[7], snap = step * b / (6 * (Lmax + lamL)), 0, min(1.0, c2 * b / n)
        elif alg == "katyusha":
            L, snap = (Lmax + lamL) / (step * b), min(1.0, b / n)
            par[:4] = L, min(0.5, c2 * np.sqrt(2 * mu / L / (3 * snap))), 0.5, mu / L
        elif alg == "point_saga":
            L = Lmax + lamL
            par[0] = step * (np.sqrt((n - 1) ** 2 + 4 * n * L / mu) / (2 * L * n) - (1 - 1 / n) / (2 * L))
        elif alg == "bs_point_saga":
            kk = (Lmax + lamL) / mu
            z = 4.0 * n + 4 * np.sqrt(n * kk) + 10                 # Newton from above on the cubic: monotone down to its unique positive root
            for _ in range(200):
                f, df = ((2 * z - (4 * n - 6)) * z - (2 * n * kk + 4 * n - 6)) * z - (n * kk + n - 2), (6 * z - 2 * (4 * n - 6)) * z - (2 * n * kk + 4 * n - 6)
                new = z - f / df
                if not new < z:
                    break
                z = new
            par[0] = step / (mu * z)
        elif alg in ("spdhg", "spdhg_opt"):
            kt = np.sqrt(1 + Li / (n * mu) / 0.99)                 # sqrt(k~_i), rho^2 = 0.99
            if alg == "spdhg":
                S, s0 = n * kt.max(), np.full(n, 2 * (kt.max() - 1))
            else:
                S, s0 = kt.sum(), 2 * (kt - 1)
                p = (1 + kt) / (n + S)
            par[0], par[1], rows = step / (mu * (n - 2 + S)), 1 - 2 / (n + S), s0 * (step / c2)          # s_i = 1/(n sigma_i), mu_i = 2 n
        elif alg == "da_spdhg":
            par[0], par[3] = step / Lmax, 2 * c2
            par[2] = (2 * c2 / n) / (par[0] * x2.max() + 4 * c2 * (1 - 1 / n))
        elif alg == "isgd":
            par[0], par[1] = step * 4 / Lbar, c2 * n
        charge, ptr = max(charge, float(p is not None)), lambda x: x.ctypes.data
        if p is not None:
            p = p / p.sum()
            rowp = 1 / (n * p)
            self.lib.alias(n, ptr(p), ptr(v["keep"]), ptr(v["other"]), ptr(v["work"]))
        else:
            rowp = self.mem.ones
        rows = self.mem.ones if rows is None else rows
        v["perm"][:] = np.arange(n)
        y = prob._y.astype(np.int32)
        self.setup = time.perf_counter() - t
        self.keep = (X, Xp, x2, y, M, u, rowp, rows)                # kept alive as long as the C side reads them
        self.a = Args(alg=CODE[alg], n=n, d=w, K=Ke, B=b, plain=int(not o["metric"]), kind=1 if o["order"] == "passes" else 2 if p is not None else 0, left=0, pos=n, grads=0, chunk=len(v["order"]) // b * b,
                      X=ptr(X), Xp=ptr(Xp), x2=ptr(x2), y=ptr(y), M=ptr(M), u=ptr(u), rowp=ptr(rowp), rows=ptr(rows), **{k: ptr(v[k]) for k in "W J tab A aux big seen perm order keep other save".split()},
                      lam=lam, a=a, T=0.0, wa=1 / (o["avg"] * n) if average else -1.0, snap=snap, tol=1e-6 if o["single"] else 1e-12, par=(C.c_double * 8)(*par),
                      s=(C.c_uint64 * 4)(*order), coin=(C.c_uint64 * 4)(*coin))
        self.charge, self.raw = charge, None if hasattr(prob._X, "toarray") else dense(prob)
        if init is not None:                                        # start at a given point with an exact table (tests of the fixed point)
            v["W"][:, :d] = init[1] / self.D if K == 2 else init / self.D
            self.lib.start(C.byref(self.a))
            v["seen"].fill(1)
            if alg in ("sag", "sag_ls"):
                self.a.par[2] = n
            if alg == "point_saga":
                v["big"].reshape(n, -1)[:] = v["W"].ravel()
                v["aux"][:Ke * w] = v["W"].ravel()
        elif snap:                                                  # reference point = first point: one full gradient
            t = time.perf_counter()
            self.lib.start(C.byref(self.a))
            self.a.grads, self.setup = n, self.setup + time.perf_counter() - t

    def go(self, marks):
        """Reads rows until marks[0], marks[1], ... gradients are computed; the clock (time.perf_counter) at these moments."""
        m = np.asarray(marks, dtype=np.int64).reshape(-1)
        clock = np.zeros(len(m))
        self.lib.go(C.byref(self.a), m.ctypes.data, len(m), clock.ctypes.data)
        return clock

    def full(self, W):
        W = W[:, :self.prob.d] * self.D
        return np.concatenate([-W, W]) if self.K == 2 else W

    def last(self):
        return self.full(self.mem.arrays["W"])

    def average(self):
        return self.full(self.mem.arrays["A"])

    def gaps(self):
        """Relative gaps of the last iterate and of the average, in double, on the data as given: one matrix product for both, losses compiled (test_rivals.py compares them with the objective of the harness)."""
        q, v, S = self.prob, self.mem.arrays, np.zeros(2)
        self.raw = dense(q) if self.raw is None else self.raw
        W = np.concatenate([v["W"], v["A"]])[:, :q.d].astype(np.float64) * self.D
        Z = self.raw @ W.T
        lib().losses(q.n, len(W) // 2, Z.ctypes.data, self.keep[3].ctypes.data, S.ctypes.data)
        F = S / q.n + 0.5 * q.lam * (1 + (q.K == 2)) * np.einsum("ij,ij->i", W, W).reshape(2, -1).sum(1)
        return [float(x) for x in (F - q.fref) / (q.f0 - q.fref)]

    @property
    def reads(self):
        return self.a.grads / self.prob.n + self.charge


# ------------------------------------------------------------------ runs
GRID = [0.05, 0.1, 0.15, 0.2] + [0.25 * k for k in range(1, 33)] + [8 + 0.5 * k for k in range(1, 25)] + list(range(21, 101))          # checkpoints of the test, in gradients / n


def curve(prob, cfg, seed, grid=None, stop=1e-9, limit=100.0, view=None, memory=None, worst=(10.0, 2.0), seconds=None, give_up=None):
    """[[reads, seconds, gap of the last iterate, gap of the average, gradients], ...] at the checkpoints (gradients / n) until both gaps are at most stop, the reads pass `limit`, the gap is not finite, or it is above worst[0]
    after worst[1] reads. seconds: those of the loops and of the set-up (evaluations left out); a limit on them can be given. give_up(points), called at every checkpoint: True ends the run (tuning)."""
    clock = time.perf_counter
    with np.errstate(all="ignore"):
        r, out = Run(prob, cfg, seed, memory=memory, seen=view), []
        spent = r.setup
        for g in GRID if grid is None else grid:
            mark = int(np.ceil(g * prob.n - 1e-9))
            if mark <= r.a.grads:
                continue
            if mark / prob.n + r.charge > limit + 1e-9:
                break
            t = clock()
            spent += r.go([mark])[0] - t
            one, two = r.gaps()
            out.append([r.reads, spent, one, two, int(r.a.grads)])
            enough = give_up is not None and give_up(out)            # first: it must see every checkpoint, the last one too
            if enough or not np.isfinite(one) or max(one, two) <= stop or (r.reads >= worst[1] and one > worst[0]) or (seconds and spent > seconds):
                break
    return out


def run(prob, cfg, seed, rec):
    o, r = settings(prob, cfg), Run(prob, cfg, seed)
    prob.grads += int(r.a.grads)
    prob.matrix += r.charge
    W = r.last()
    for mark in list(rec._grid) + [rec._limit]:
        before = r.a.grads
        if mark <= before:
            continue
        r.go([int(np.ceil(mark))])
        prob.grads += int(r.a.grads - before)
        W = r.average() if o["out"] else r.last()
        rec.after_update(W)
        if rec.stop:
            break
    return W


DENSE = 5e8                                                         # numbers of sparse data written out in full: 4 GB


def timing_entry(problem, cfg, seed, targets, budget=100, seconds=None):
    """[[reads, seconds, gap], ...] of the output that cfg uses, up to the first checkpoint at or below the smallest target. seconds: limit of the run on its own clock. Two runs: see SECONDS above."""
    if problem.sparse and problem.n * problem.d > DENSE:            # the method does not apply
        return []
    o = settings(problem, cfg)
    memory, col = Memory(problem, o, copies=True), 3 if o["out"] else 2
    points = curve(problem, o, seed, stop=0.0, limit=budget, memory=memory, seconds=seconds, give_up=lambda q: q[-1][col] <= min(targets))
    memory.clear()
    problem.objective(np.zeros((problem.K, problem.d)))             # the caches as an evaluation leaves them, for every method the same
    r = Run(problem, o, seed, average=bool(o["out"]), memory=memory)
    t = time.perf_counter() - r.setup
    clock = r.go([p[4] for p in points])
    if int(r.a.grads) != points[-1][4]:
        raise RuntimeError("the timed run is not the run that was evaluated")
    return [[p[0], float(c - t), p[col]] for p, c in zip(points, clock)]


# ------------------------------------------------------------------ the names of the final test and their grids
# multipliers 2^k of the published step (k from .. to; ridge 1e-2/n: the grid of the methods whose published step grows like 1/sqrt(ridge) starts 3 lower) and second constants
STEPS = {"saga": (0, 9), "saga_half": (-1, 6), "sag_ls": (-3, 5), "sag": (-2, 7), "svrg": (1, 10), "katyusha": (0, 9), "point_saga": (-4, 6), "bs_point_saga": (-5, 6), "spdhg": (-5, 4), "spdhg_opt": (-5, 4),
         "da_spdhg": (-2, 9), "sdca": (0, 0), "isgd": (-4, 6)}
SECOND = {"svrg": (1 / 16, 1 / 4, 1, 4), "katyusha": (0.5, 1, 2, 4, 8, 16), "spdhg": (1, 2, 4, 8, 16), "spdhg_opt": (0.5, 1, 2, 4), "da_spdhg": (0.5, 1, 2, 4), "isgd": (1 / 64, 1 / 16, 1 / 4, 1)}
FAMILY = {"pub_point_saga": ("point_saga",), "pub_sdca": ("sdca",), "pub_saga": ("saga", "saga_half"), "pub_bs_point_saga": ("bs_point_saga",), "pub_sag_ls": ("sag_ls",), "pub_sag": ("sag",), "pub_svrg": ("svrg",),
          "pub_katyusha": ("katyusha",), "pub_spdhg": ("spdhg", "spdhg_opt"), "pub_da_spdhg": ("da_spdhg",), "pub_isgd": ("isgd",)}
METHODS = {name + ("P" if m else ""): {"algs": algs, "metric": m} for name, algs in FAMILY.items() for m in (0, 1) if not (m and algs == ("sdca",))}


def ops(n, d, K, cfg=None):
    """Multiplications of one pass (n gradients), counted on the loops of rows.c: numbers per visit and per entry of W, plus the scalar work of a row (softmax 2 Ke; a row equation: about 4 Newton steps of 8 Ke)."""
    o, Ke = {**DEF, **(cfg or {})}, 1 if K == 2 else K
    alg, m = o["alg"], bool(o["metric"])
    coordinate = {"saga": (5, 8), "saga_half": (5, 8), "sag_ls": (4, 7), "sag": (4, 7), "svrg": (4, 7), "katyusha": (10, 12), "point_saga": (8, 12), "bs_point_saga": (5, 8), "spdhg": (5, 8), "spdhg_opt": (5, 8),
                  "da_spdhg": (5, 8), "sdca": (2, 2), "isgd": (3, 7)}[alg][m]
    if int(o["b"]) > 1:                                             # the ridge, the drift and the mean once per block
        rows = {"saga": 3, "saga_half": 3, "sag": 2, "svrg": 2, "katyusha": 2}[alg]
        coordinate = rows + (coordinate - rows) / int(o["b"])
    solver = 32 if alg in ("point_saga", "bs_point_saga", "spdhg", "spdhg_opt", "da_spdhg", "sdca", "isgd") else 2
    own = 6 * d if m and alg in ("point_saga", "bs_point_saga", "isgd") else 0
    return n * (Ke * d * (coordinate + bool(o["out"])) + solver * Ke + own)


def memory(n, d, K, cfg=None):
    """Bytes beyond the data: tables, iterates, order, copies of the rows."""
    o, Ke, d, same = {**DEF, **(cfg or {})}, 1 if K == 2 else K, wide(d), wide(d) == d
    s = 4 if o["single"] else 8
    copies = 2 if o["metric"] else int(bool(o["single"]) or not same)
    return s * (n * (1 if Ke == 1 else wide(Ke)) + 7 * Ke * d + copies * n * d + (n * Ke * d if o["alg"] == "point_saga" else 0)) + 60.0 * n
