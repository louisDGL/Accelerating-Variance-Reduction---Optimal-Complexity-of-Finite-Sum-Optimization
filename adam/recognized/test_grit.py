#!/usr/bin/env python3
"""Checks of Ramp ("grit" in the programs: grit.py and its C files) against its rules (grit_rules.md) and its two references, form by form: RampSAGA ("ramp", grit_ref.py), RampNewton ("quad", grit_ref_quad.py). Synthetic data only,
made here; no file is read, none is written outside a temporary folder.

  python3 adam/recognized/test_grit.py [--workers 8] [--only name,name] [--forms ramp,quad] [--quick]       exit code 0: every check passes; about six minutes on 8 cores

  same       double precision build = reference, same random numbers, at every checkpoint: all shapes of K, d, n below, both ridges; single precision build = double, same random numbers, by the final objective
  sparse     the same for the rows given in sparse form
  single     single against double precision: reads to 1e-2, 1e-3, 1e-6
  points     the run does not depend on the checkpoints, nor on being watched; the data are not modified; same seed, same run
  unseen     rows not visited yet are never used: replaced by NaN, the run up to there does not change
  converge   relative gap 1e-9 on six problems (single precision, own random numbers); the minimum comes from Newton's method, written here
  odd        constant, empty, repeated columns; repeated rows; a class with one row, a class without row; a row ten thousand times longer; only zeros; one row
  counts     reads, multiplications and memory: grit.work and grit.memory against the counters of the C code and of the reference
  clock      timing_entry: form, order, limits of time and of reads; a run that diverges is stopped and reported
  fit        the function for users: arrays of any type, sparse matrices
  switch     which form runs: the same answer from the program and from the reference on a grid of sizes; a run without any setting is a run of that form, in run, timing_entry, fit and the reference
  laplace    Laplace propagation (a published rival, in gritl.c) against its definition, written here
  memory     address and undefined-behaviour sanitizers on a few shapes (build of its own, separate process)"""
import argparse
import os
import sys
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import concurrent.futures         # noqa: E402
import multiprocessing as mp      # noqa: E402
import subprocess                 # noqa: E402
import time                       # noqa: E402
import numpy as np                # noqa: E402
import grit                       # noqa: E402
import grit_ref                   # noqa: E402
import grit_ref_quad              # noqa: E402

KS, DS, NS = (2, 3, 7, 8, 9, 26, 100), (1, 3, 8, 9, 20, 30, 40, 60, 100, 800), (1, 7, 63, 64, 65, 450, 5000)
RIDGES = (1.0, 0.01)                                  # in units of 1/n
ONLY_K = []                                           # --classes: only these numbers of classes, in the checks on dense rows
FORM = ["ramp"]                                       # the form of the method that is checked, an engine of grit.py; `main` sets it before each round of checks
REF = {"ramp": grit_ref, "quad": grit_ref_quad}                              # its reference program: RULES, COUNT, stream(seed), steps(X, y, K, lam, rng, own) -> visits, point returned
ONLY = {"sparse": "ramp", "fit": "ramp", "switch": "ramp", "laplace": "ramp", "memory": "ramp"}      # these checks are done once (memory goes through all the forms by itself)
FEW = 400                                             # largest number of unknowns (K - 1) d in the checks of a form for few unknowns
CLOSE = 1e-7                                          # largest relative difference allowed between two double precision runs (rounding grows along a run, most with one column)


class Prob:
    """A problem as the harness gives it: _X, _y, n, d, K, lam, objective; here with the minimum on demand."""
    def __init__(self, X, y, K, lam):
        self._X, self._y, self.K, self.lam, (self.n, self.d) = X, np.asarray(y, np.int64), int(K), float(lam), X.shape
        self.f0, self.fref, self.grads, self.matrix = float(np.log(K)), None, 0, 0.0

    def objective(self, W):
        S = np.asarray(self._X @ W.T); m = S.max(1)
        return float(np.mean(m + np.log(np.exp(S - m[:, None]).sum(1)) - S[np.arange(self.n), self._y]) + 0.5 * self.lam * (W * W).sum())

    def minimum(self):
        """Newton's method with the full second derivative (K d unknowns), halved steps; sets fref."""
        X = self._X if isinstance(self._X, np.ndarray) else self._X.toarray(); n, d, K = self.n, self.d, self.K; W = np.zeros((K, d)); Y = np.eye(K)[self._y]
        for _ in range(100):
            S = X @ W.T; p = np.exp(S - S.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); g = (p - Y).T @ X / n + self.lam * W; H = np.zeros((K * d, K * d))
            for a in range(K):
                for b in range(a, K):
                    H[a * d:a * d + d, b * d:b * d + d] = (X * ((p[:, a] * ((a == b) - p[:, b])) / n)[:, None]).T @ X; H[b * d:b * d + d, a * d:a * d + d] = H[a * d:a * d + d, b * d:b * d + d].T
            H[np.arange(K * d), np.arange(K * d)] += self.lam; step = np.linalg.solve(H, g.ravel()).reshape(K, d); dec = float((g * step).sum()); f = self.objective(W); s = 1.0
            while s > 1e-6 and self.objective(W - s * step) > f - 0.25 * s * dec + 1e-15: s *= 0.5
            W = W - s * step
            if dec < 1e-20: break
        self.fref = self.objective(W); return self


class Rec:
    """The part of the harness's recorder that a method uses."""
    def __init__(self, prob, budget, points=20):
        self.p, self.stop, self.updates, self.gaps, self.budget = prob, False, 0, [], budget; self._grid = [g * prob.n / points for g in range(1, int(budget * points) + 1)]; self.k = 0; prob.grads, prob.matrix = 0, 0.0

    def after_update(self, W):
        while self.k < len(self._grid) and self.p.grads >= self._grid[self.k]:
            if self.k + 1 == len(self._grid) or self._grid[self.k + 1] > self.p.grads: self.gaps.append((self.p.grads / self.p.n + self.p.matrix, (self.p.objective(W) - self.p.fref) / (self.p.f0 - self.p.fref)))
            self.k += 1
        self.stop = self.k >= len(self._grid)

    def reads(self, gap):
        return next((r for r, g in self.gaps if g <= gap), np.inf)


def call(p, cfg, *a, **k): return grit.call(p, {"engine": FORM[0], **(cfg or {})}, *a, **k)
def run(p, cfg, *a): return grit.run(p, {"engine": FORM[0], **cfg}, *a)
def entry(p, cfg, *a, **k): return grit.timing_entry(p, {"engine": FORM[0], **cfg}, *a, **k)
def ahead(n, d=None): return grit.ENGINES[FORM[0]]["ahead"](n, d, None)
def reference(): return REF[FORM[0]]


def data(n, d, K, seed=0, zeros=0.4):
    """Columns of unequal size and mean, half of them with zeros; labels drawn from a softmax model; every class present when n allows it."""
    g = np.random.default_rng([n, d, K, seed]); X = g.standard_normal((n, d)) * np.exp(g.normal(0, 1, d)) + 2 * g.normal(0, 1, d); X[:, d // 2:] *= g.random((n, d - d // 2)) < zeros
    W = g.standard_normal((K, d)) / np.sqrt(d) / (np.abs(X).mean(0) + 1e-3); y = (X @ W.T + g.gumbel(size=(n, K))).argmax(1)
    if n >= K: y[:K] = np.arange(K)
    return np.ascontiguousarray(X), y


class Replay:
    """The order of the rows of a compiled run on rows in sparse form, handed to the reference in place of its random numbers. bad: rows whose number of visits in a pass is not one of the two whole numbers around v_i."""
    def __init__(self, order, sizes, visits): self.order, self.cut, self.visits, self.bad = order, np.r_[0, np.cumsum(sizes)], visits, 0
    def permutation(self, n): return self.order[:n].astype(np.int64)
    def random(self, n): return np.zeros(n)

    def rows(self, T, v):
        a, b = self.cut[T - 1], self.cut[T]; r = np.zeros(b - a, np.int64); k = self.order[a:min(b, self.visits)]; r[:len(k)] = k
        if b <= self.visits: c = np.bincount(r, minlength=len(v)); self.bad += int(((c < np.floor(v - 1e-9)) | (c > np.ceil(v + 1e-9))).sum())
        return r


def wanted(K, d=1):
    return (not ONLY_K or K in ONLY_K) and (FORM[0] == "ramp" or (K == 2 or (K - 1) * d <= FEW) and grit.quad_refused(d, K) is None)


def movement(X, p, own, rng, points, goal):
    """How much the reference itself moves, at these checkpoints, when every number of the data changes by one rounding: the best agreement that can be asked of two programs."""
    g = np.random.default_rng(0); runs = []
    for k in range(4):
        import copy
        Z, at = X * (1 + 2.2e-16 * g.choice([-1, 1], X.shape) * (k > 0)), {}
        for t, A in reference().steps(Z, p._y, p.K, p.lam, copy.deepcopy(rng), own):
            if t in points: at[t] = A.copy()
            if t >= goal: break
        runs.append(at)
    return max(float(np.abs(r[t] - runs[0][t]).max() / max(np.abs(runs[0][t]).max(), 1e-300)) if t in r else np.inf for r in runs[1:] for t in runs[0])


def against_reference(p, passes, seed=3, cfg=None):
    """Largest relative difference of the returned point over the checkpoints; whether it is as small as it should be; checkpoints compared; checkpoints that the reference does not know (and rows with a
    wrong number of visits)."""
    got, own = {}, {k: v for k, v in (cfg or {}).items() if k in reference().RULES}; grid = np.unique(np.ceil(np.arange(1, 20 * passes + 1) / 20 * p.n).astype(np.int64)); X, rng = p._X, reference().stream(seed)
    at, _ = call(p, {**(cfg or {}), "double": 1, "exact": 1}, seed, grid, lambda t, s, A: got.__setitem__(t, A))
    if not isinstance(X, np.ndarray): X = X.toarray(); own = {**grit_ref.SPARSE, **own}; rng = Replay(grit.LAST["order"], grit.LAST["sizes"], int(at[-1]))
    import copy; start = copy.deepcopy(rng); worst, same, left = 0.0, 0, set(got)
    with np.errstate(all="ignore"):
        for t, A in reference().steps(X, p._y, p.K, p.lam, rng, own):
            if t in left: worst = max(worst, float(np.abs(got[t] - A).max() / max(np.abs(A).max(), 1e-300)) if np.isfinite(got[t]).all() else np.inf); left.discard(t); same += 1
            if t >= at[-1]: break
        fine = worst <= CLOSE or worst < 1e-2 and worst <= 100 * movement(X, p, own, start, set(got), at[-1])      # rounding alone moves the reference by a hundredth of the difference or more: accepted, and counted by `summary`
    return worst, fine, same, len(left) + getattr(rng, "bad", 0)


def builds(p, passes, seed=3):
    """Single against double precision with the same random numbers, in units of what the double precision run gains: how much worse the best of its points is (a quarter of a pass apart), and the difference at the end."""
    f = []
    for double in (1, 0):
        r = []; call(p, {"exact": 1, "double": double}, seed, np.unique(np.ceil(np.arange(1, 4 * passes + 1) / 4 * p.n).astype(np.int64)), lambda t, s, A: r.append(p.objective(A) if np.isfinite(A).all() else np.inf)); f.append(r)
    gain = max(p.f0 - min(f[0]), 1e-12); return (min(f[1]) - min(f[0])) / gain, abs(f[1][-1] - f[0][-1]) / gain


# ---------------------------------------------------------------- the checks: each gives a list of (what, passed, figures)
def job_same(a):
    """The two builds at the small ridge: some tables are far from settled after so few passes, and one rounding that moves one visit moves the last point, so there only the best point of each run is compared,
    and not at all for tables of seven rows, where one visit is a seventh of a pass, nor of one row: after the mean direction, which is the row itself, less than a millionth of its squared length is left, below single precision; with three classes and more that build then stays at zero."""
    n, d, K, ridge = a; X, y = data(n, d, K); passes = 4 if n >= 450 else 10 if n > 7 else 40; p = Prob(X, y, K, ridge / n); w, fine, k, left = against_reference(p, passes); best, end = builds(p, passes) if n > 7 or ridge == 1 else (0.0, 0.0)
    return f"n {n} d {d} K {K} ridge {ridge:g}/n", fine and left == 0 and k >= 10 and best < 0.05 and (ridge < 1 or end < 0.02), w, k, max(best, end if ridge == 1 else 0.0)


def summary(out):
    """One line for many comparisons with the reference; every failure in full, and the largest differences that pass."""
    bad = [o for o in out if not o[1]]; high = sorted((o for o in out if o[1]), key=lambda o: -o[2])[:3]; far = max(out, key=lambda o: o[4]) if len(out[0]) > 4 else None
    return [(f"{len(out)} shapes, {sum(o[3] for o in out)} checkpoints", not bad, f"largest differences {', '.join(f'{o[2]:.1e} ({o[0]})' for o in high)}; above 1e-10 in {sum(o[2] > 1e-10 for o in out)}, above {CLOSE:g} but less than 100 times the effect of one rounding of the data on the reference in {sum(o[2] > CLOSE for o in out if o[1])}" + (f"; single against double precision, change of the final objective: at most {far[4]:.1e} of the gain ({far[0]})" if far else "")
             + "".join(f"\n      FAILS {o[0]}: {o[2]:.1e} over {o[3]} checkpoints{f', single precision {o[4]:.1e}' if far else ''}" for o in bad[:20]))]


def check_same(pool, quick):
    cells = [(n, d, K, r) for n in NS for d in DS for K in KS if wanted(K, d) for r in RIDGES if not quick or (n < 5000 and d < 800 and K < 100)]
    cells.sort(key=lambda c: -c[0] * (c[1] * c[2] + 300)); return summary(pool.map(job_same, cells, chunksize=1))


def words(n, d, K, seed=0, units=0):
    """Rows of counts: columns of very different frequencies, rows of very different lengths, columns in units spread over 2 x `units` orders of magnitude."""
    import scipy.sparse as sp
    g = np.random.default_rng([K, n, d, seed]); f = 1 / np.arange(2, d + 2); X = np.stack([g.multinomial(m, f / f.sum()) for m in np.maximum(1, (12 * np.exp(g.standard_normal(n))).astype(int))]).astype(float)
    y = (X @ g.standard_normal((d, K)) * 0.7 + g.gumbel(size=(n, K))).argmax(1); return sp.csr_matrix(X * 0.9 * 10.0 ** g.uniform(-units, units, d)), y      # 0.9: with whole numbers a scale may fall exactly between two of the 16 values


def job_sparse(a):
    n, d, K, ridge, units = a; X, y = words(n, d, K, 0, units); w, fine, k, left = against_reference(Prob(X, y, K, ridge / n), 8 if n > 7 else 40); return f"n {n} d {d} K {K} ridge {ridge:g}/n units 10^+-{units}", fine and left == 0 and k >= 10, w, k


def check_sparse(pool, quick):
    cells = [(n, d, K, r, u) for n, d in ((1, 20), (7, 20), (63, 40), (300, 60), (450, 700)) for K in (2, 3, 4, 7, 9, 20, 32) for r in RIDGES for u in (0, 3)]; return summary(pool.map(job_sparse, cells, chunksize=1))


def job_reads(a):
    n, d, K, ridge, seed, double = a; X, y = data(n, d, K, 1); p = Prob(X, y, K, ridge / n).minimum(); r = Rec(p, 60); run(p, {"double": double}, seed, r)
    return [r.reads(g) for g in (1e-2, 1e-3, 1e-6)]


def check_single(pool, quick):
    cells = [(n, d, K, r) for n, d, K in ((500, 8, 2), (3000, 40, 2), (500, 8, 3), (3000, 20, 10), (1000, 60, 3)) if wanted(K, d) for r in RIDGES]; seeds = range(10, 15 if quick else 20)
    out = np.array(pool.map(job_reads, [(*c, s, dbl) for c in cells for s in seeds for dbl in (0, 1)], chunksize=1)).reshape(len(cells), len(seeds), 2, 3); med = np.median(out, 1); q = np.exp(np.log(med[:, 0] / med[:, 1]).mean(0))
    return [(f"{len(cells)} problems, {len(seeds)} seeds", bool((np.abs(q - 1) < 0.05).all() and (np.isfinite(out[:, :, 0]).sum() == np.isfinite(out[:, :, 1]).sum())),
             f"reads, single / double, geometric mean of the medians at 1e-2, 1e-3, 1e-6: {q.round(3).tolist()}; runs that arrive {int(np.isfinite(out[:, :, 0, 2]).sum())} and {int(np.isfinite(out[:, :, 1, 2]).sum())} of {len(cells) * len(seeds)}")]


def last_point(p, cfg, seed, grid, watch=True):
    got = []; at, _ = call(p, cfg, seed, np.asarray(grid, np.int64), (lambda t, s, A: got.append(A)) if watch else None); return int(at[-1]), got[-1] if got else None


def check_points(pool, quick):
    out = []
    for n, d, K in [c for c in ((450, 9, 2), (450, 9, 3), (1000, 60, 2), (1000, 33, 12)) if wanted(c[2], c[1])]:
        X, y = data(n, d, K); p = Prob(X, y, K, 1 / n); X0, y0 = X.copy(), p._y.copy()
        t, A = last_point(p, {}, 1, [5 * n]); u, B = last_point(p, {}, 1, np.unique(np.r_[np.arange(1, 5 * n, 7), 5 * n])); _, D = last_point(p, {}, 1, [5 * n]); _, E = last_point(p, {}, 2, [5 * n])
        out.append((f"n {n} d {d} K {K}", t == u and A.tobytes() == B.tobytes() == D.tobytes() and E.tobytes() != A.tobytes() and X.tobytes() == X0.tobytes() and p._y.tobytes() == y0.tobytes(),
                    f"one checkpoint or {5 * n // 7}: same bits {A.tobytes() == B.tobytes()}, same seed again {A.tobytes() == D.tobytes()}, other seed differs {E.tobytes() != A.tobytes()}, data unchanged {X.tobytes() == X0.tobytes()}"))
    return out


def first_order(n): s = reference().stream(3); return s.permutation(n) if FORM[0] == "ramp" else grit_ref_quad.permutation(n, s[0])


def check_unseen(pool, quick):
    out = []
    for n, d, K in [c for c in ((450, 9, 2), (450, 9, 3), (1000, 60, 2), (1000, 33, 12)) if wanted(c[2], c[1])]:
        X, y = data(n, d, K); first = first_order(n); same = []
        for m in (64, 128, 200, 320, 448):
            clean, dirty = [], []; at, _ = call(Prob(X, y, K, 1 / n), {"exact": 1}, 3, np.array([m]), lambda t, s, A: clean.append((t, A))); Z = X.copy(); Z[first[max(ahead(n, X.shape[1]), int(at[-1])):]] = np.nan
            call(Prob(Z, y, K, 1 / n), {"exact": 1}, 3, np.array([m]), lambda t, s, A: dirty.append((t, A))); same.append(clean[0][0] == dirty[0][0] and np.isfinite(dirty[0][1]).all() and clean[0][1].tobytes() == dirty[0][1].tobytes())
        out.append((f"n {n} d {d} K {K}", all(same), f"same bits with the rows not visited replaced by NaN after 64, 128, 200, 320, 448 visits: {same}"))
    for K in filter(wanted, (2, 5) if FORM[0] == "ramp" else ()):                               # sparse rows
        n = 700; X, y = words(n, 90, K); p, same = Prob(X, y, K, 1 / n), []; call(p, {"exact": 1}, 3, np.array([n])); order, row = grit.LAST["order"][:n].copy(), np.repeat(np.arange(n), np.diff(X.indptr))
        for m in (1, 64, 200, 500):
            clean, dirty = [], []; Z = X.copy(); Z.data[~np.isin(row, order[:max(m, 64)])] = np.nan
            for q, to in ((p, clean), (Prob(Z, y, K, 1 / n), dirty)): call(q, {"exact": 1}, 3, np.array([m]), lambda t, s, A: to.append((t, A)))
            same.append(clean[0][0] == dirty[0][0] == m and np.isfinite(dirty[0][1]).all() and clean[0][1].tobytes() == dirty[0][1].tobytes())
        out.append((f"sparse n {n} d 90 K {K}", all(same), f"same bits with the rows not visited replaced by NaN after 1, 64, 200, 500 visits: {same}"))
    return out


def job_converge(a):
    n, d, K, ridge, seed = a; X, y = data(n, d, K, 2); p = Prob(X, y, K, ridge / n).minimum(); r = Rec(p, 150, 4); run(p, {}, seed, r); return r.reads(1e-9), min(g for _, g in r.gaps), len(r.gaps)


def check_converge(pool, quick):
    cells = [c for c in ((300, 5, 2, 1.0), (2000, 30, 2, 1.0), (1500, 12, 2, 0.01), (400, 6, 3, 1.0), (2000, 20, 10, 1.0), (1500, 8, 5, 0.01)) if wanted(c[2], c[1])]; seeds = (10, 11, 12); out = pool.map(job_converge, [(*c, s) for c in cells for s in seeds], chunksize=1); lines = []
    for i, c in enumerate(cells):
        o = out[i * len(seeds):(i + 1) * len(seeds)]; lines.append((f"n {c[0]} d {c[1]} K {c[2]} ridge {c[3]:g}/n", all(np.isfinite(x[0]) for x in o), f"reads to 1e-9, three seeds: {[round(x[0], 1) for x in o]}; smallest gap in 150 passes {max(x[1] for x in o):.1e}"))
    return lines


def odd_problems():
    X, y = data(400, 12, 2); X3, y3 = data(400, 12, 4); g = np.random.default_rng(5)
    for K, X, y in [c for c in ((2, X, y), (4, X3, y3)) if wanted(c[0])]:
        n = len(X)
        def new(f): Z = X.copy(); f(Z); return Z
        yield f"constant column, K {K}", new(lambda Z: Z.__setitem__((slice(None), 3), 1.0)), y, K
        yield f"empty columns, K {K}", new(lambda Z: Z.__setitem__((slice(None), slice(2, 7)), 0.0)), y, K
        yield f"repeated column, K {K}", new(lambda Z: Z.__setitem__((slice(None), 5), Z[:, 4])), y, K
        yield f"repeated rows, K {K}", X[g.integers(0, 20, n)], y[:n], K
        yield f"a class with one row, K {K}", X, np.r_[1, np.zeros(n - 1, int)] if K == 2 else np.r_[3, y[1:] % 3], K
        yield f"a class without row, K {K}", X, np.zeros(n, int) if K == 2 else y % 3, K
        yield f"one row 10,000 times longer, K {K}", new(lambda Z: Z.__setitem__(17, 1e4 * Z[17])), y, K
        yield f"columns of 1e-6 and 1e6, K {K}", X * np.r_[1e-6, 1e6, np.ones(10)], y, K
        yield f"only zeros, K {K}", np.zeros((n, 12)), y, K
        yield f"zeros but one row, K {K}", np.r_[X[:1], np.zeros((n - 1, 12))], y, K
        yield f"one row, K {K}", X[:1].copy(), y[:1], K
        yield f"one column of ones, K {K}", np.ones((n, 1)), y, K


def job_odd(i):
    name, X, y, K = list(odd_problems())[i]; X = np.ascontiguousarray(X, float); p = Prob(X, y, K, 1 / len(X)); w, fine, k, left = against_reference(p, 6 if p.n > 1 else 40)
    p.minimum(); flat = p.f0 - p.fref < 1e-12
    if flat: at = []; call(p, {}, 10, np.array([40 * p.n]), lambda t, s, A: at.append(A)); gap = float(np.abs(at[-1]).max())
    else: r = Rec(p, 300, 1); run(p, {}, 10, r); gap = min(v for _, v in r.gaps)
    return name, fine and left == 0 and gap < (0.1 if "longer" in name and FORM[0] == "ramp" else 1e-6), f"double against reference {w:.1e}; smallest gap in 300 passes, single precision, {gap:.1e}"


def check_odd(pool, quick):
    return pool.map(job_odd, range(len(list(odd_problems()))), chunksize=1)


def check_counts(pool, quick):
    out = [("one place for the constants", all(grit.QUAD[k] == v for k, v in grit_ref_quad.RULES.items() if k != "flat") and len(grit.QUAD) == len(grit_ref_quad.RULES) - 1, f"{len(grit.QUAD)} names; flat is written in the C files")] if FORM[0] == "quad" else \
          [("one place for the constants", all(grit.RULES[k] == grit_ref.RULES[k] for k in grit.RULES if k in grit_ref.RULES) and set(grit_ref.RULES) - set(grit.RULES) <= {"chunk", "start", "powers"}, f"{len(grit.RULES)} names; chunk, start and powers are written in the C files")]
    for n, d, K in [c for c in ((450, 9, 2), (5000, 60, 2), (450, 9, 3), (5000, 60, 7), (5000, 33, 26)) if wanted(c[2], c[1])]:
        X, y = data(n, d, K); p = Prob(X, y, K, 1 / n); at, _ = call(p, {}, 1, np.array([10 * n])); reads = (at[-1] + ahead(n, d)) / n; c = grit.LAST; w, m = grit.work(n, d, K, reads, None, FORM[0]) / c["multiplications"], grit.memory(n, d, K, None, FORM[0]) / c["bytes"]
        for t, _ in reference().steps(X, y, K, 1 / n, reference().stream(1)):
            if t >= 10 * n: break
        if FORM[0] == "quad":                                                                  # the rows that change the matrix and the factorizations depend on the data: the plan is right within a factor of two
            r = grit_ref_quad.COUNT; out.append((f"n {n} d {d} K {K}, ten passes", 0.5 < w < 2 and abs(m - 1) < 0.01, f"multiplications: formula / counter of the C code {w:.2f}, per visit and column {c['multiplications'] / at[-1] / d:.1f}; changes of the matrix per row {c['changed']:.2f} (reference, other arithmetic: {r['changed'] / n:.2f}), "
                        f"factorizations {c['factors']:.0f} ({r['factors']}); bytes: formula / counter {m:.3f}")); continue
        half = 0.5 if K == 2 else 1.0; ref = sum(v for k, v in grit_ref.COUNT.items() if k != "equation") * 1.0
        out.append((f"n {n} d {d} K {K}, ten passes", abs(w - 1) < 0.05 and abs(m - 1) < 0.05, f"multiplications: formula / counter of the C code {w:.3f}, per visit and K d {c['multiplications'] / at[-1] / (K * d * half):.2f} (reference without the row equation {ref / at[-1] / (K * d):.2f}); bytes: formula / counter {m:.3f}"))
    for n, d, K in [c for c in ((5000, 300, 2), (3000, 2000, 5)) if FORM[0] == "ramp" and wanted(c[2], c[1])]:
        X, y = words(n, d, K); p = Prob(X, y, K, 1 / n); at, _ = call(p, {}, 1, np.array([10 * n])); c = grit.LAST; w = grit.work(n, d, K, (at[-1] + 64) / n, X.nnz) / c["multiplications"]
        out.append((f"sparse n {n} d {d} K {K}, ten passes", abs(w - 1) < 0.25, f"multiplications: formula / counter of the C code {w:.3f}, per visit, entry and class {c['multiplications'] / at[-1] / (X.nnz / n) / (1 if K == 2 else K):.2f}"))
    return out


def check_clock(pool, quick):
    out = []
    for n, d, K in [c for c in ((2000, 30, 2), (2000, 12, 6)) if wanted(c[2], c[1])]:
        X, y = data(n, d, K); p = Prob(X, y, K, 1 / n).minimum(); r = np.array(entry(p, {}, 4, (1e-2, 1e-3, 1e-6))); q = np.array(entry(p, {}, 4, (1e-12,), budget=3)); s = entry(p, {}, 4, (1e-15,), budget=3000, seconds=2e-3)
        ok = r.shape[1] == 3 and (np.diff(r[:, 0]) > 0).all() and (np.diff(r[:, 1]) > 0).all() and r[0, 1] > 0 and r[-1, 2] <= 1e-6 < r[:-1, 2].min() and 3 <= q[-1, 0] < 3.2 and s[-1][1] < 0.02
        out.append((f"n {n} d {d} K {K}", bool(ok), f"{len(r)} points to 1e-6 ({r[-1, 0]:.2f} reads, {1e3 * r[-1, 1]:.2f} ms); budget of 3 reads: ends at {q[-1, 0]:.2f}; limit of 2 ms: ends at {1e3 * s[-1][1]:.2f} ms"))
    X, y = data(500, 10, 2); X[100, 3] = np.inf; p = Prob(X, y, 2, 1 / 500); p.fref = 0.0
    with np.errstate(all="ignore"): e = entry(p, {}, 1, (1e-3,)); call(p, {}, 1, np.arange(1, 81) * 125, lambda t, s, A: not np.isfinite(A).all()); info = dict(grit.LAST)
    out.append(("a number that is not finite in the data", info["status"] == "diverged" and info["visits"] < 1000 and not (len(e) and e[-1][2] < 1), f"status {info['status']}, visits {info['visits']}"))
    import scipy.sparse as sp
    ends = []
    for K in filter(lambda k: wanted(k, 10), (2, 5)):                                  # without a checkpoint that could stop it: the run must still end (a number of visits that is not a number gave passes without visits, for ever)
        X, y = data(500, 10, K); X[100, 3] = np.nan
        for Z in (X, sp.csr_matrix(X)) if FORM[0] == "ramp" else (X,):
            for double in (0, 1): ends.append(int(call(Prob(Z, y, K, 1 / 500), {"double": double}, 1, np.array([500 * 20]))[0][-1]))
    out.append(("the same, no checkpoint before the end", min(ends) >= 500 * 20, f"{len(ends)} runs end, after {min(ends)} to {max(ends)} visits"))
    return out


def check_switch(pool, quick):
    ds = (1, 2, 5, 21, 30, 37, 99, 100, 101, 174); ns = sorted({max(1, d * d + e) for d in ds for e in (-1, 0, 1)} | {500, 5000, 10 ** 6}); cells = [(n, d, K, s) for n in ns for d in (*ds, 1080, 3000) for K in (1, 2, 3, 10) for s in (False, True)]
    form = [grit.engine(*c) for c in cells]; q = [c for c, f in zip(cells, form) if f == "quad"]
    out = [("sizes", form == [grit_ref.engine(*c) for c in cells] and 0 < len(q) < len(cells) and all(c[2] == 2 and not c[3] and grit.quad_refused(c[1], 2) is None for c in q), f"{len(cells)} sizes: the same form in the program and in the reference; RampNewton on {len(q)} of them")]
    for n, d, K, form in ((900, 12, 2, "quad"), (144, 12, 2, "quad"), (143, 12, 2, "ramp"), (400, 6, 3, "ramp")):
        X, y = data(n, d, K); p = Prob(X, y, K, 1 / n).minimum(); seen = []; r = Rec(p, 6, 4); A = grit.run(p, {"double": 1, "exact": 1}, 3, r); seen.append(grit.LAST["engine"]); s = Rec(p, 6, 4); B = grit_ref.run(p, {}, 3, s); w = np.abs(A - B).max() / np.abs(B).max()
        t = grit.timing_entry(p, {}, 3, (1e-2,)); seen.append(grit.LAST["engine"]); seen.append(grit.fit(X, y, passes=3)[1]["engine"]); same = r.gaps[-1][0] == s.gaps[-1][0]
        out.append((f"n {n} d {d} K {K}", seen == [form] * 3 and w < CLOSE and same and t[-1][2] <= 1e-2, f"form in run, timing_entry, fit: {' '.join(seen)}; run without setting against the reference program without setting, after six reads: relative difference {w:.1e}, same number of visits {same}"))
    return out


def laplace_points(X, y, K, lam, order, visits):
    """Laplace propagation from its definition (Algorithm 2 with one row per factor): the product of the approximations of all the factors but one and of the true factor of this row is replaced by the normal law with the same maximum and
    the same second derivative there. U_a = W_a - W_K; everything kept as full matrices of (K - 1) d unknowns."""
    n, d = X.shape; k = K - 1; prior = n * lam * np.kron(np.eye(k) - 1 / K, np.eye(d)); A, b = np.zeros((n, k, k)), np.zeros((n, k)); U = np.zeros((k, d)); out = []          # factor i: exp(-(1/2) z'A_i z + b_i'z), z = U x_i
    for t in range(visits):
        i = order[t % n]; x, e = X[i], (np.arange(k) == y[i]) * 1.0; P = prior + sum(np.kron(A[j], np.outer(X[j], X[j])) for j in range(n) if j != i); B = sum((np.kron(b[j], X[j]) for j in range(n) if j != i), np.zeros(k * d)); u = np.linalg.solve(P, B)
        value = lambda v: 0.5 * v @ P @ v - B @ v + np.logaddexp.reduce(np.r_[v.reshape(k, d) @ x, 0.0]) - (v.reshape(k, d) @ x) @ e
        for _ in range(200):
            z = u.reshape(k, d) @ x; p = np.exp(z - np.logaddexp.reduce(np.r_[z, 0.0])); g = P @ u - B + np.kron(p - e, x); H = P + np.kron(np.diag(p) - np.outer(p, p), np.outer(x, x)); s = np.linalg.solve(H, g); f, now = 1.0, value(u)
            while f > 1e-9 and value(u - f * s) > now - 1e-4 * f * (g @ s) + 1e-13 * (1 + abs(now)): f *= 0.5
            u = u - f * s
            if g @ s < 1e-26: break
        z = u.reshape(k, d) @ x; p = np.exp(z - np.logaddexp.reduce(np.r_[z, 0.0])); A[i] = np.diag(p) - np.outer(p, p); b[i] = A[i] @ z - (p - e); U = u.reshape(k, d); m = U.sum(0) / K; out.append(np.r_[U - m, -m[None]])
    return out


def check_laplace(pool, quick):
    out = []
    for n, d, K, ridge in ((1, 3, 2, 1), (30, 4, 2, 1), (30, 4, 2, 0.01), (25, 3, 3, 1), (20, 2, 6, 0.01)):
        X, y = data(n, d, K); lam = ridge / n; p = Prob(X, y, K, lam); got = []; at, _ = grit.call(p, {"engine": "laplace"}, 3, np.arange(1, 3 * n + 1), lambda t, s, A: got.append(A)); Q = laplace_points(X, y, K, lam, grit_ref_quad.permutation(n, grit_ref_quad.stream(3)[0]), 3 * n)
        w = max(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300) for a, b in zip(got, Q)); out.append((f"n {n} d {d} K {K} ridge {ridge:g}/n", len(got) == 3 * n and w < 1e-6, f"largest relative difference to the definition over three passes, after every visit: {w:.1e}"))
    X, y = data(600, 8, 3); p = Prob(X, y, 3, 1 / 600).minimum(); r = grit.timing_entry(p, {"engine": "laplace"}, 4, (1e-2, 1e-3, 1e-6)); c = grit.LAST; w = grit.work(600, 8, 3, r[-1][0], None, "laplace") / c["multiplications"]; m = grit.memory(600, 8, 3, None, "laplace") / c["bytes"]
    out.append(("n 600 d 8 K 3", r[-1][2] <= 1e-6 and abs(w - 1) < 0.2 and abs(m - 1) < 0.01, f"{r[-1][0]:.2f} reads and {1e3 * r[-1][1]:.2f} ms to 1e-6; formula / counter: multiplications {w:.3f}, bytes {m:.3f}")); return out


def check_fit(pool, quick):
    import scipy.sparse as sp
    out = []
    for K in (2, 5):
        X, y = data(1200, 15, K); p = Prob(X, y, K, 1 / 1200).minimum(); gap = lambda W: (p.objective(W) - p.fref) / (p.f0 - p.fref); a = [gap(grit.fit(Z, l, passes=25)[0]) for Z, l in ((X, y), (X.astype(np.float32), y.astype(np.int32)), (np.asfortranarray(X), y.astype(np.uint8)), (sp.csr_matrix(X), y), (sp.csc_matrix(X), y))]
        out.append((f"K {K}", max(a) < 1e-4, "relative gap after 25 passes: double, single, by columns, CSR, CSC " + " ".join(f"{v:.1e}" for v in a)))
        said = 0
        for l in (y - 1, y[:-1]):
            try: grit.fit(X, l)
            except ValueError: said += 1
        out.append((f"K {K}", said == 2, f"labels below zero, a label missing: refused {said} of 2"))
    return out


SHAPES = [(n, d, K) for n in (1, 7, 65, 450) for d in (1, 9, 60) for K in (2, 3, 8, 26)] + [(n, d, K) for n in (64, 130, 451) for d in (8, 20, 30, 40) for K in (2, 5)]


def shapes():
    """In the separate process of check_memory: runs of both builds on a few shapes, dense and sparse."""
    import scipy.sparse as sp
    for FORM[0] in [f for f in grit.ENGINES if f in REF]:
        for n, d, K in SHAPES:
            X, y = data(n, d, K)
            for Z in ((X, sp.csr_matrix(X)) if FORM[0] == "ramp" else (X,) if wanted(K, d) else ()):
                for double in (0, 1): call(Prob(Z, y, K, 1 / n), {"double": double}, 1, np.r_[np.arange(1, 6 * n + 1), n * np.arange(7, 41)], lambda t, s, A: 0)
        for name, X, y, K in odd_problems(): call(Prob(np.ascontiguousarray(X, float), y, K, 1 / len(X)), {}, 10, len(X) * np.arange(1, 151), lambda t, s, A: 0)
    for n, d, K in [s for s in SHAPES if (s[2] - 1) * s[1] <= 60]: X, y = data(n, d, K); grit.call(Prob(X, y, K, 1 / n), {"engine": "laplace"}, 1, np.arange(1, 3 * n + 1), lambda t, s, A: 0)
    print("done", len(SHAPES), "shapes")


def check_memory(pool, quick):
    import re
    lib = []
    for k in ("asan", "ubsan"):                       # the library itself, or the file of the compiler that names it
        q = subprocess.run(["gcc", f"-print-file-name=lib{k}.so"], stdout=subprocess.PIPE, text=True).stdout.strip(); text = open(q, "rb").read(300) if os.path.isabs(q) and os.path.exists(q) else b""; name = re.search(rb"(/\S+lib%s\S+)" % k.encode(), text)
        lib.append(name.group(1).decode() if name else q)
    if not all(os.path.isabs(x) and os.path.exists(x) for x in lib): return [("sanitizers", False, "not installed on this machine")]
    env = dict(os.environ, GRIT_CHECK="1", GRIT_FLAGS="-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all", LD_PRELOAD=" ".join(lib), ASAN_OPTIONS="detect_leaks=0:verify_asan_link_order=0", UBSAN_OPTIONS="print_stacktrace=1")
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--shapes"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); return [(f"{len(SHAPES)} shapes, dense and sparse, single and double", r.returncode == 0 and "done" in r.stdout, r.stdout.strip()[-1500:])]


CHECKS = {k[6:]: f for k, f in list(globals().items()) if k.startswith("check_")}


class Workers:
    """New processes for every map: a crash of the compiled code in one of them is an error here (a multiprocessing.Pool would wait for ever)."""
    def __init__(self, k): self.k = k
    def map(self, f, cells, chunksize=1):
        with concurrent.futures.ProcessPoolExecutor(self.k, mp_context=mp.get_context("fork")) as e: return list(e.map(f, cells, chunksize=chunksize))


def main():
    a = argparse.ArgumentParser(); a.add_argument("--workers", type=int, default=8); a.add_argument("--only", default=""); a.add_argument("--forms", default=""); a.add_argument("--quick", action="store_true"); a.add_argument("--classes", default=""); a.add_argument("--shapes", action="store_true"); a = a.parse_args()
    if a.shapes: return shapes()
    ONLY_K[:] = [int(k) for k in a.classes.split(",") if k]; names = a.only.split(",") if a.only else list(CHECKS); t0 = time.time(); grit.lib(False), grit.lib(True); print(f"two builds {time.time() - t0:.1f} s", flush=True); failed = 0; seen = 0
    for form in a.forms.split(",") if a.forms else [f for f in grit.ENGINES if f in REF]:
        pool = Workers(min(a.workers, len(os.sched_getaffinity(0)))); FORM[0] = form
        for k in names:
            if ONLY.get(k, form) != form: continue
            t = time.time()
            try: out = CHECKS[k](pool, a.quick)
            except Exception as e: out = [("error", False, f"{type(e).__name__}: {e}")]
            for what, ok, text in out: seen += 1; failed += not ok; print(f"{'pass' if ok else 'FAIL'}  {form} {k:9s} {what}: {text}", flush=True)
            print(f"      {form} {k}: {time.time() - t:.1f} s", flush=True)
    print(f"{seen} checks, {failed} fail, {time.time() - t0:.0f} s"); return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
