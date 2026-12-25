#!/usr/bin/env python3
"""Tuned Adam, the opponent of the test on recognized benchmarks (design: paper/adam/notes/v3_recognized_benchmarks.md, draft 2, Section 4; interface:
adam/recognized/README.md; earlier study: adam/dev2/recognized/adam_fair.md). Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (page 2), on the minibatch
gradient of F, ridge included.

  python3 adam/recognized/adam_star.py run NAMES [--lam main] [--methods adam_star,adam_default] [--part k/m] [--workers N] [--out DIR] [--ours FILE]
        NAMES: problems, or suite:S, or the development datasets of the harness (mushrooms, ..., mnist). --ours: JSON file {"problem": seconds of our
        method (numpy) to 1e-6}, needed for the longer runs. Restart-safe: finished cells are skipped; inside a cell the finished groups of runs are kept.
  python3 adam/recognized/adam_star.py table [NAMES] [--out DIR] [--lam main]      the choices, their figures, the edges of the grid they touch
  python3 adam/recognized/adam_star.py cost NAMES                                  estimate of the time of `run`, from public sizes only

WHAT ADAM GETS
  order      one fresh permutation per pass; the last batch of a pass is shorter (core.batches, "rr")
  stage 1    STEPS x SCHEDULES x BATCHES and DRAWS random configurations, seeds TUNE. With p = passes made = t / ceil(n/b), t = updates made, the step is
             const lr | sqrt lr / sqrt(t+1) (Adam's paper, Section 6.1) | exp lr q^p | cos lr (1 + cos(pi p/T))/2 | lin lr (1 - p/T); the last two end
             at T passes. (`inv` lr / (1 + p/t0) is only there for the check against adam.py.) Random: step, beta1, beta2 follow the laws of
             "Descending through a Crowded Valley" (arXiv:2007.01547, Table 4: LU(1e-4,1), LU(0.5,0.999), LU(0.8,0.999); 75 is its large budget,
             Section 2.3); ours: eps LU(1e-10,1e-2), schedule uniform, q and T log-uniform in the range of the grid, batch uniform
  averages   every run is looked at through its last iterate and through ema1, the exponential average of its iterates with a time constant of one
             pass and the bias correction of Algorithm 1, sampled SAMPLES times per pass (its cost is negligible). A candidate = configuration + iterate
  stage 2    for each gap and unit of cost: the BEST candidates, and around the first AROUND of them the step times and over FACTOR and a warm-up of WARM
             pass; seeds MORE added. If the best step is at an edge of the grid, EDGE_VALUES more values beyond, at most EDGE_TIMES times
  choice     the smallest median over the seven tuning seeds among the candidates that arrive with six of them (`score_of`). Seconds = passes x
             seconds per pass of the single run at that batch, measured before the pool starts
  report     seeds 10 to 19 through the plain loop; "best_of_five": smallest median, on these reporting seeds, of the AROUND best (favours Adam)
  longer     for the seconds only: `Tuner.longer`
  sparse     two versions. "dense" is exact Adam: the ridge moves every coordinate at each update (no closed form for a coordinate that the batch does not
             touch), so an update costs K d whatever the batch. "lazy": only the columns present in the batch are updated (rule of
             torch.optim.SparseAdam), their ridge divided by the probability that the column is in a batch; other iterates, tried in addition

WHY STOPPING A TUNING RUN EARLY COSTS ADAM NOTHING. The seeds of a configuration run side by side. A run stops when, for every gap, its candidates have
arrived, or are out: (a) BEST others (AROUND in stage 2) already have a smaller score than the passes already made, in passes AND in seconds; or (b) no
later iterate can reach the gap: by convexity F(W') >= F(W) - sum|dF/dW| max|W' - W|, and update t moves a coordinate by at most C lr_t,
C = (1 - beta1) / sqrt((1 - beta2)(1 - beta1^2/beta2)) / (1 - beta1^t) (Cauchy-Schwarz between m and v). It also stops at its horizon (step zero). A gap
above 10 stops nothing: large first steps recover. test_adamstar.py checks that the first candidates are the same without any stop.

ENGINE. `adam` runs M configurations of one batch size at once on the same batches (one matrix product for all). M = 1 is the plain fast loop of the
reported and timed runs (`run`, interface of the harness). exact=True: the arithmetic of adam/bench/methods/adam.py, bit for bit; otherwise the bias
corrections go into two scalars (end of Section 2 of Adam's paper). half: with two classes the rows of W are opposite, only one is kept (tuning only;
reported runs keep both, like the other methods in numpy).

OUTPUT (README, Section 4; read by stats.py): <out>/<suite>/<method>[__partK].jsonl, one line per (problem, lam, choice {"target", "unit"}); the runs of a
line stop at its gap. Tuning runs in short form: <method>[__partK].tuning.gz and, for the random draws alone, <method>_random[__partK].tuning.gz."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")       # as timing.py: numpy's OpenBLAS uses slow kernels on newer processors

import argparse            # noqa: E402
import gzip                # noqa: E402
import json                # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys                 # noqa: E402
import time                # noqa: E402
import zlib                # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np         # noqa: E402
from scipy.sparse import _sparsetools as spt  # noqa: E402  (the loops behind scipy's CSR products, without the checks)

ROOT = Path(__file__).resolve().parents[2]
for _p in ("adam/recognized", "adam/tools", "adam/bench"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))
import core                # noqa: E402
import hostlabel           # noqa: E402

# ------------------------------------------------------------------ constants of the design
VERSION = 1
TARGETS = (1e-2, 1e-3, 1e-6, 1e-9)
UNITS = ("passes", "seconds")
BUDGET = 100
STEPS = tuple(float(f"{x:.4g}") for x in np.geomspace(1e-4, 3.0, 13))
RATES = (0.5, 0.75, 0.9, 0.95, 0.98)
HORIZONS = (3, 10, 30, 60, 100)
SCHEDULES = (("const", 0), ("sqrt", 0)) + tuple(("exp", q) for q in RATES) + tuple((k, T) for k in ("cos", "lin") for T in HORIZONS)
BATCHES = (32, None, 512, 2048)            # None: the batch of the source (128 in suite A); each replaced by n if larger
SMALL_BATCH, SMALL = 8, 5000               # one more batch when n < SMALL
AVGS = ("none", "ema1")
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
DRAWS = 75
TUNE, MORE, SEEDS = (0, 1), (2, 3, 4, 5, 6), tuple(range(10, 20))
BEST, AROUND, FACTOR, WARM = 20, 5, 1.5, 1.0      # stage 2: candidates kept; how many of them get neighbours; step ratio and warm-up (passes) of these
EDGE_VALUES, EDGE_TIMES = 3, 2             # more steps beyond an edge of the grid, and how many times
HOPELESS = 10.0                            # no stage 2 for a gap when the smallest gap of all the runs of stage 1 is more than HOPELESS times larger
LONG_MAX, LONG_TIMES = 3000, 5.0           # longer runs for the seconds: passes at most, and times the time of our method
LONG_HORIZONS, LONG_STEPS = (300, 1000, 3000), (-2, -1, 0, 1, 2)      # their horizons; their steps: the best step times FACTOR^k
SAMPLES = 16                               # samples of the averages per pass
CHUNK = 50000                               # numbers in the iterates of one group of configurations (stays in the cache)
GROUP_BYTES = 262144                        # rows copied at once
OPENED = ("mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4", "sensorless", "rcv1",
          "realsim", "mnist", "digits")     # development datasets of stage A, through core.load_problem
OUT = ROOT / "adam" / "results" / "recognized"
INF = float("inf")


def fine_grid(budget=BUDGET):
    """Design, Section 5: 0.05, 0.1, 0.15, 0.2, every quarter of a pass up to 8, every half pass up to 20, then every pass; beyond 100 passes every 1 %."""
    g = [0.05, 0.1, 0.15, 0.2] + [0.25 * i for i in range(1, 33)] + [8 + 0.5 * i for i in range(1, 25)] + list(range(21, min(int(budget), 100) + 1))
    while g[-1] < budget:
        g.append(min(int(budget), g[-1] + max(1, g[-1] // 100)))
    return g


def targets_of(prob):
    """Relative gaps, decreasing: TARGETS and the absolute gap asked by the source of the problem, if any; only those that the certificate of the
    reference value allows (core.Problem.set_reference)."""
    scale = prob.f0 - prob.fref
    more = [prob.abs_target / scale] if getattr(prob, "abs_target", None) else []
    return sorted((t for t in set(TARGETS) | set(more) if core.CERT_FACTOR * prob.cert <= t * scale), reverse=True)


def config(lr, sched, a=0, b=128, avg="none", lazy=0, warm=0.0, beta1=BETA1, beta2=BETA2, eps=EPS):
    return {"lr": lr, "sched": sched, "a": a, "b": b, "avg": avg, "lazy": lazy, "warm": warm, "beta1": beta1, "beta2": beta2, "eps": eps}


# ------------------------------------------------------------------ engine
def steps_of(cfgs, t, upp):
    """(len(t), M) array of the steps at the updates t (updates already made)."""
    out = np.zeros((len(t), len(cfgs)))
    p = t / upp
    for j, c in enumerate(cfgs):
        lr, k, a = c["lr"], c["sched"], c["a"]
        if k == "const":
            s = np.full(len(t), lr)
        elif k == "sqrt":
            s = lr / np.sqrt(t + 1.0)
        elif k == "exp":
            s = lr * a ** p
        elif k == "cos":
            s = np.where(p < a, lr * 0.5 * (1.0 + np.cos(np.pi * p / a)), 0.0)
        elif k == "lin":
            s = lr * np.maximum(0.0, 1.0 - p / a)
        elif k == "inv":
            s = lr / (1.0 + t / (a * upp))
        else:
            raise ValueError(k)
        out[:, j] = s * np.minimum(1.0, (p + 1.0 / upp) / c["warm"]) if c["warm"] else s
    return out


def _scalars(cfgs, key, K):
    """The values of `key`, one per row of W (as a column); a plain number when they are all equal."""
    v = [float(c[key]) for c in cfgs]
    return v[0] if len(set(v)) == 1 else np.tile(v, K)[:, None]


def blocks(X, y, idx, b):
    """The batches of one pass, (rows, labels): rows gathered a few batches at a time (dense), or CSR parts of the permuted matrix."""
    y = y[idx]
    if isinstance(X, np.ndarray):
        g = b * max(1, int(GROUP_BYTES // (8 * b * X.shape[1])))
        for s in range(0, len(idx), g):
            buf = X.take(idx[s:s + g], axis=0)
            for r in range(0, len(buf), b):
                yield buf[r:r + b], y[s + r:s + r + b]
    else:
        P = X[idx]
        for s in range(0, len(idx), b):
            ip = P.indptr[s:s + b + 1]
            yield (ip - ip[0], P.indices[ip[0]:ip[-1]], P.data[ip[0]:ip[-1]]), y[s:s + b]


def times(W, X, Q):
    """Q = W X^T, W of S rows. Up to three rows on large blocks one matrix-vector product per row is faster than the BLAS matrix product."""
    if len(W) <= 3 and X.size > 15000:
        for w, q in zip(W, Q):
            np.dot(X, w, out=q)
    else:
        np.matmul(W, X.T, out=Q)


def back(Q, X, G):
    """G = Q X."""
    if len(Q) <= 3 and X.size > 15000:
        for q, g in zip(Q, G):
            np.dot(q, X, out=g)
    else:
        np.matmul(Q, X, out=G)


def adam(prob, cfgs, seed, b, grid, avgs=("none",), half=False, exact=False, order="rr"):
    """Generator. Runs the configurations `cfgs` (same batch size b, same "lazy") on the same batches; at the first update with at least
    grid[k] rows read it yields (rows, updates, W, averages): W is (K M) x d, row k M + m = class k of configuration m (half: K = 1, class 1),
    averages is a list, one per name of avgs (W itself for "none"). `send(keep)`, at the end of a pass, keeps the configurations of an index array."""
    n, d, lam, X, y = prob.n, prob.d, prob.lam, prob._X, prob._y
    K, M, lazy = (1 if half else prob.K), len(cfgs), bool(cfgs[0]["lazy"])
    dense = isinstance(X, np.ndarray)
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])       # the stream of core.batches
    upp = n / b if order == "iid" else float(-(-n // b))                         # updates per pass
    every = max(1, int(round(upp / SAMPLES)))
    onehot = np.eye(prob.K)
    W, m, v = (np.zeros((K * M, d)) for _ in range(3))
    A = [W if a == "none" else np.zeros_like(W) for a in avgs]
    if lazy:                                      # reach: probability that a column is present in a batch
        reach = 1.0 - (1.0 - np.bincount(X.indices, minlength=d) / n) ** b
        flag, pos, count = np.zeros(d, dtype=bool), np.zeros(d, dtype=X.indices.dtype), np.arange(d, dtype=X.indices.dtype)
    G, T = np.zeros_like(W), np.zeros_like(W)
    b1, b2, eps = (_scalars(cfgs, key, K) for key in ("beta1", "beta2", "eps"))
    Q, t, rows, k, samples = np.zeros((K * M, b)), 0, 0, 0, 0
    while True:
        idx = draw.choice(n, b, replace=False, shuffle=False) if order == "iid" else draw.permutation(n)
        ts = np.arange(t, t + -(-len(idx) // b))
        lrs = np.tile(steps_of(cfgs, ts, upp), (1, K))[:, :, None]
        c1, c2 = (np.array([1.0 - x ** (int(s) + 1) for s in ts])[:, None, None] if isinstance(x, float)
                  else 1.0 - np.power(x[None], ts[:, None, None] + 1.0) for x in (b1, b2))
        if exact:
            ep = np.full((len(ts), 1, 1), eps)
        else:
            lrs, ep = lrs * np.sqrt(c2) / c1, eps * np.sqrt(c2)
        par = (lrs, c1, c2, ep) if M > 1 else [a[:, 0, 0].tolist() for a in (lrs, c1, c2, ep)]
        keep = None
        for (Xb, yb), lr, q1, q2, e in zip(blocks(X, y, idx, b), *par):
            nb = len(yb)
            if len(Q[0]) != nb:
                Q = np.zeros((K * M, nb))
            W1, m1, v1, G1, T1 = W, m, v, G, T
            if dense and not exact:
                times(W, Xb, Q)
            elif not dense:
                ip, ind, dat = Xb
                if lazy:                                                         # only the columns of the batch
                    flag[ind] = True
                    cols = np.flatnonzero(flag)
                    flag[cols] = False
                    pos[cols] = count[:len(cols)]
                    ind = pos[ind]
                    flat = (np.arange(K * M)[:, None] * d + cols).ravel()        # one flat index array: twice as fast as [:, cols]
                    W1, m1, v1 = (a.ravel().take(flat).reshape(K * M, -1) for a in (W, m, v))
                    G1, T1 = np.empty_like(W1), np.empty_like(W1)
                Q.fill(0.0)
                for w, q in zip(W1, Q):
                    spt.csr_matvec(nb, len(w), ip, ind, dat, w, q)
            if half:                                                             # residuals: 1/(1 + exp(-2 z)) - y
                Q *= -2.0
                np.exp(Q, out=Q)
                Q += 1.0
                np.reciprocal(Q, out=Q)
                Q -= yb
            elif exact:                                                          # the expressions of the harness, same rounding
                Q[...] = core.residual_rows(Xb @ W.T if dense else Q.T.copy(), yb).T
            else:                                                                # residuals: softmax - onehot
                S = Q.reshape(K, M, nb)
                S -= S.max(axis=0)
                np.exp(S, out=S)
                S /= S.sum(axis=0)
                if M == 1:
                    Q[yb, np.arange(nb)] -= 1.0
                else:
                    S -= onehot[:, yb][:, None]
            if not dense:
                G1.fill(0.0)
                for q, g in zip(Q, G1):
                    spt.csc_matvec(len(g), nb, ip, ind, dat, q, g)
            elif exact:
                G1[...] = Q.T.copy().T @ Xb
            else:
                back(Q, Xb, G1)
            G1 /= nb
            np.multiply(W1, lam, out=T1)
            if lazy:
                T1 /= reach[cols]
            G1 += T1
            m1 *= b1                                                             # moments
            np.multiply(G1, 1 - b1, out=T1)
            m1 += T1
            v1 *= b2
            np.multiply(G1, 1 - b2, out=T1)
            T1 *= G1
            v1 += T1
            if exact:
                np.divide(v1, q2, out=G1)
                np.sqrt(G1, out=G1)
                G1 += e
                np.divide(m1, q1, out=T1)
                T1 *= lr
                T1 /= G1
            else:
                np.sqrt(v1, out=T1)
                T1 += e
                np.divide(m1, T1, out=T1)
                T1 *= lr
            W1 -= T1
            if lazy:
                for a, a1 in ((W, W1), (m, m1), (v, v1)):
                    a.ravel()[flat] = a1.ravel()
            t += 1
            rows += nb
            if t % every == 0 and avgs != ("none",):
                samples += 1
                for a, name in zip(A, avgs):
                    if name != "none":
                        w = every / upp                                          # time constant of one pass; bias correction as for m and v
                        np.subtract(W, a, out=T)
                        T *= w / (1.0 - (1.0 - w) ** samples)
                        a += T
            if rows >= grid[k]:
                keep = yield rows, t, W, A
                while k < len(grid) and rows >= grid[k]:
                    k += 1
                if k == len(grid):
                    return
        if keep is not None:
            at = (np.arange(K)[:, None] * M + np.asarray(keep)).ravel()
            A = [None if a is W else a[at] for a in A]
            W, m, v = W[at], m[at], v[at]
            A = [W if a is None else a for a in A]
            cfgs, M = [cfgs[x] for x in keep], len(keep)
            G, T, Q = np.zeros_like(W), np.zeros_like(W), np.zeros((K * M, b))
            b1, b2, eps = (_scalars(cfgs, key, K) for key in ("beta1", "beta2", "eps"))


# ------------------------------------------------------------------ the single run: interface of the harness (run.execute, timing.py)
SPEC = {"name": "adam_star", "hypers": {}, "fixed": {}, "default": lambda prob: config(1e-3, "const", b=prob.b), "needs_dense": False,
        "targets": list(TARGETS), "source": "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1; adam/recognized/adam_star.py"}


def run(prob, cfg, seed, rec, exact=False, order="rr"):
    """One configuration (the dictionary of `config`; b: the one of cfg, else prob.b). The gap of the averaged iterate is recorded when cfg["avg"]
    asks for it. A gap above 10 does not stop the run (core.Recorder says "diverged"): Adam's steps are bounded and it can recover."""
    cfg = dict(config(1e-3, "const", b=prob.b), **cfg)
    last = rec._limit // cfg["b"] * cfg["b"] if order == "iid" else rec._limit                # never beyond the budget
    grid = [g for g in rec._grid if g < last] + [last]
    end = cfg["a"] * prob.n if cfg["sched"] in ("cos", "lin") else INF
    rec.note_memory((2 if cfg["avg"] == "none" else 3) * prob.K * prob.d)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for rows, t, W, A in adam(prob, [cfg], seed, cfg["b"], grid, (cfg["avg"],), False, exact, order):
            prob.grads, rec.updates = rows, t - 1
            rec.after_update(A[0])
            if rec.status == "diverged" and np.isfinite(rec.points[-1][2]):
                rec.status, rec.stop = "complete", False
            if rec.stop or rows >= end:
                break
    return A[0]


# ------------------------------------------------------------------ gaps of many iterates at once
def gaps(prob, W, half, gradient=False):
    """Relative gaps of the M iterates stacked in W (as in `adam`); gradient=True adds the sum of |dF/dW| of each and the scale F(0) - F_ref."""
    X, y, n, K = prob._X, prob._y, prob.n, (1 if half else prob.K)
    M = len(W) // K
    size = max(64, 300000 // len(W))
    loss, G = np.zeros(M), np.zeros_like(W) if gradient else None
    for s in range(0, n, size):
        Xs, ys = X[s:s + size], y[s:s + size]
        Q = W @ Xs.T if isinstance(X, np.ndarray) else np.ascontiguousarray((Xs @ W.T).T)
        if half:                                                                 # log(1 + exp(2z)) - 2 y z
            Q *= 2.0
            loss -= (Q[:, ys == 1]).sum(axis=1)
            pos = np.maximum(Q, 0.0)
            loss += pos.sum(axis=1)
            E = np.exp(-np.abs(Q))
            loss += np.log1p(E, out=pos).sum(axis=1)
            if gradient:
                R = np.where(Q > 0, 1.0, E) / (1.0 + E) - ys
        else:
            S = Q.reshape(K, M, len(ys))
            top = S.max(axis=0)
            S -= top
            loss -= S[ys, :, np.arange(len(ys))].sum(axis=0)
            np.exp(S, out=S)
            tot = S.sum(axis=0)
            loss += np.log(tot).sum(axis=1)
            if gradient:
                S /= tot
                S -= np.eye(K)[:, ys][:, None]
                R = Q
        if gradient:
            G += R @ Xs if isinstance(X, np.ndarray) else (Xs.T @ R.T).T
    two = 2.0 if half else 1.0
    F = loss / n + 0.5 * prob.lam * two * (W * W).sum(axis=1).reshape(K, M).sum(axis=0)
    scale = prob.f0 - prob.fref
    out = (F - prob.fref) / scale
    if not gradient:
        return out
    return out, two * np.abs(G / n + prob.lam * W).sum(axis=1).reshape(K, M).sum(axis=0) / scale


def reach_ahead(cfgs, t, p, upp, budget=BUDGET):
    """Bound of the distance (largest coordinate) that each configuration can still cover after t updates = p passes (whole number)."""
    out = np.full(len(cfgs), INF)
    starts = np.arange(p, budget) * upp                                          # the steps decrease: upp times the step at the start of a pass
    tot = upp * steps_of([dict(c, warm=0.0) for c in cfgs], starts, upp).sum(axis=0)
    for j, c in enumerate(cfgs):
        r = c["beta1"] ** 2 / c["beta2"]
        if r < 1:
            out[j] = tot[j] * (1 - c["beta1"]) / np.sqrt((1 - c["beta2"]) * (1 - r)) / (1 - c["beta1"] ** (t + 1))
    return out


# ------------------------------------------------------------------ tuning
GG = {}                                     # problem, targets, seconds per pass, best scores: shared with the workers by fork


def floats(h):
    """Nested lists of passes with null for "not reached" -> array with infinities."""
    return np.array([[[[INF if x is None else x for x in s] for s in o] for o in c] for c in h], dtype=float)


def score_of(h):
    """Median over the seeds (axis 2) of the passes; infinite if too few arrive: all of 2, 6 of 7 in the tuning (a configuration that arrives with 4
    seeds of 7 often fails the rule of the report), 6 of 10 on the reporting seeds. More arrivals later do not change the median."""
    k = h.shape[2]
    return np.where(np.isfinite(h).sum(axis=2) >= (6 if k == 10 else np.ceil(0.8 * k)), np.median(h, axis=2), INF)


def insert(best, scores):
    """best (units, targets, BEST): the smallest scores so far, increasing. scores (units, targets, any number)."""
    best[:] = np.sort(np.concatenate([best, scores], axis=2), axis=2)[:, :, :best.shape[2]]


def sweep(job):
    """A group of configurations on some seeds, side by side. job: key, cfgs, seeds, prev (passes already known for other seeds, or None), aims (for each
    configuration the numbers of the targets it is run for, or None: all), size (a candidate = configuration and iterate is out when `size`
    others are better), budget. Returns "hits": [config][average][seed][target] (passes or null) and "low": [config][average][seed] smallest gap."""
    prob, tg, cfgs, S, size = GG["prob"], np.array(GG["targets"]), job["cfgs"], len(job["seeds"]), job["size"]
    half, b, n = prob.K == 2, cfgs[0]["b"], prob.n
    upp, budget = float(-(-n // b)), job["budget"]
    M, O, nt = len(cfgs), len(AVGS), len(tg)
    grid = [g * n for g in fine_grid(budget)]
    hits, low = np.full((M, O, S, nt), INF), np.full((M, O, S), INF)
    prev = floats(job["prev"]) if job["prev"] else np.zeros((M, O, 0, nt))
    never = np.zeros((M, O, S, nt), dtype=bool)
    aim = np.array([[job["aims"] is None or t in job["aims"][x] for t in range(nt)] for x in range(M)])[:, None, :]
    cost = np.array([1.0, GG["spp"][f"{b}:{cfgs[0]['lazy']}"]])[:, None, None, None]       # of a pass, in the two units
    end = np.array([c["a"] if c["sched"] in ("cos", "lin") else budget for c in cfgs], dtype=float)
    ends, live, told = set(end), np.arange(M), np.zeros((M, O, nt), dtype=bool)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        runs = [adam(prob, cfgs, s, b, grid, AVGS, half) for s in job["seeds"]]
        keep, p, last = None, 0.0, 0
        while p < budget:
            for s, r in enumerate(runs):
                rows, t, W, A = r.send(keep)
                p = rows / n
                check = rows % n == 0 and int(p) // 5 > last and p >= 10
                if check:
                    ahead = reach_ahead([cfgs[i] for i in live], t, int(p), upp, budget)
                for o, a in enumerate(A):
                    q = gaps(prob, a, half, check)
                    if check:
                        q, slope = q
                        far = ahead + np.abs(a - W).max(axis=1).reshape(-1, len(live)).max(axis=0)
                        never[live, o, s] |= (q - slope * far)[:, None] > tg
                    q = np.where(np.isfinite(q), q, INF)
                    low[live, o, s] = np.minimum(low[live, o, s], q)
                    h = hits[live, o, s]
                    hits[live, o, s] = np.where((q[:, None] <= tg) & np.isinf(h), p, h)
            keep, last = None, int(p) // 5 if check else last
            if rows % n:
                continue
            ahead_p = next((g for g in grid if g > rows), rows) / n                # a seed that has not arrived will not before this
            score = score_of(np.concatenate([prev, hits], axis=2))               # known as soon as enough seeds have arrived
            bound = score_of(np.concatenate([prev, np.where(never, INF, np.minimum(hits, ahead_p))], axis=2))
            done = np.isfinite(score)
            with GG["best"].get_lock():
                B = np.frombuffer(GG["best"].get_obj()).reshape(2, nt, BEST)
                if (done & ~told).any():
                    insert(B, (np.where(done & ~told, score, INF) * cost).transpose(0, 3, 1, 2).reshape(2, nt, -1))
                    told |= done
                B = B[:, :, size - 1].copy()
            out = (bound * cost > B[:, None, None]).all(axis=0) | np.isinf(bound)
            stay = np.flatnonzero(((aim & ~done & ~out).any(axis=(1, 2)) & (end > p))[live])
            if len(stay) == 0:
                break
            if len(stay) <= 0.85 * len(live) or p in ends:
                live, keep = live[stay], stay
        for r in runs:
            r.close()
    return {"key": job["key"], "hits": [[[[float(f"{x:.6g}") if x < INF else None for x in s] for s in o] for o in c] for c in hits],
            "low": [[[float(f"{x:.3g}") for x in o] for o in c] for c in low]}


def groups(prob, cfgs, ids):
    """Cuts the configurations into groups that run together: same batch and version, neighbouring horizons, iterates that stay in the cache."""
    K = 1 if prob.K == 2 else prob.K
    size = int(np.clip(CHUNK // (K * prob.d), 2, 64))
    out, by = [], {}
    for i in sorted(ids, key=lambda i: (cfgs[i]["a"] if cfgs[i]["sched"] in ("cos", "lin") else BUDGET + 1, cfgs[i]["sched"], cfgs[i]["a"])):
        by.setdefault((cfgs[i]["b"], cfgs[i]["lazy"], cfgs[i]["beta1"] == BETA1), []).append(i)
    for v in by.values():
        g = max(size, 8) if cfgs[v[0]]["lazy"] else size
        out += [v[s:s + g] for s in range(0, len(v), g)]
    return sorted(out, key=lambda v: (cfgs[v[0]]["b"], -len(v)))                 # the long groups (small batches) first


def batches_of(prob):
    return sorted({min(b or prob.b, prob.n) for b in BATCHES + ((SMALL_BATCH,) if prob.n < SMALL else ())})


def grid_configs(prob):
    """Stage 1: 13 steps, 17 schedules, the batches; sparse data: both versions of the update."""
    return [config(lr, s, a, b, lazy=z) for b in batches_of(prob) for z in ((0, 1) if prob.sparse else (0,)) for s, a in SCHEDULES for lr in STEPS]


def random_configs(prob):
    """75 draws, a different list for each problem (seed: CRC-32 of its name)."""
    r = np.random.default_rng([20261225, zlib.crc32(prob.name.encode())])
    lu = lambda a, b: float(f"{np.exp(r.uniform(np.log(a), np.log(b))):.6g}")  # noqa: E731
    bs, out = batches_of(prob), []
    for _ in range(DRAWS):
        lr, b1, b2, eps = lu(1e-4, 1.0), lu(0.5, 0.999), lu(0.8, 0.999), lu(1e-10, 1e-2)
        kind = ("const", "sqrt", "exp", "cos", "lin")[r.integers(5)]
        q, T = 1.0 - lu(1.0 - RATES[-1], 1.0 - RATES[0]), int(round(lu(HORIZONS[0], HORIZONS[-1])))
        out.append(config(lr, kind, q if kind == "exp" else T if kind in ("cos", "lin") else 0, bs[r.integers(len(bs))],
                          lazy=int(r.integers(2)) if prob.sparse else 0, beta1=b1, beta2=b2, eps=eps))
    return out


def seconds_per_pass(prob, cfgs):
    """{"batch:lazy": seconds of one pass of the single run (evaluations excluded)}, best of three timings of at least 0.1 s, one process."""
    out = {}
    for b, z in sorted({(c["b"], c["lazy"]) for c in cfgs}):
        c, best = config(1e-3, "const", b=b, lazy=z), INF
        for _ in range(3):
            t0, p = time.perf_counter(), 0
            for p, _ in enumerate(adam(prob, [c], 0, b, [prob.n * i for i in range(1, 101)]), 1):
                if time.perf_counter() - t0 > 0.1:
                    break
            best = min(best, (time.perf_counter() - t0) / p)
        out[f"{b}:{z}"] = best
    return out


class Tuner:
    """The stages of the choice. `cfgs` grows (neighbours, edges, long runs); `rec`[i] = {"hits", "low"} of configuration i, seeds in the order run."""

    def __init__(self, prob, cfgs, targets, spp, pool, work, tag):
        self.prob, self.cfgs, self.targets, self.spp, self.pool, self.work, self.tag = prob, cfgs, targets, spp, pool, work, tag
        self.rec, self.moved = {}, 0
        self.index = {json.dumps(c): i for i, c in enumerate(cfgs)}

    def add(self, c):
        k = json.dumps(c)
        if k not in self.index:
            self.index[k] = len(self.cfgs)
            self.cfgs.append(c)
        return self.index[k]

    def unit(self, i, u):
        c = self.cfgs[i]
        return 1.0 if u == "passes" else self.spp[f"{c['b']}:{c['lazy']}"]

    def run(self, ids, seeds, aims, size, budget=BUDGET, fresh=True, record=None):
        """Runs the configurations `ids` (aims: {i: set of targets} or None) on `seeds`; fresh: the list of the best scores starts empty."""
        record = self.rec if record is None else record
        B = np.frombuffer(GG["best"].get_obj()).reshape(2, len(self.targets), BEST)
        if fresh:
            B[:] = INF
        jobs, old = [], []
        for g in groups(self.prob, self.cfgs, ids):
            j = {"cfgs": [self.cfgs[i] for i in g], "seeds": list(seeds), "size": size, "budget": budget,
                 "prev": [record[i]["hits"] for i in g] if all(i in record for i in g) else None, "aims": aims and [sorted(aims[i]) for i in g]}
            j["key"] = f"{self.tag}/" + "%08x" % zlib.crc32(json.dumps([j, VERSION, self.targets, AVGS]).encode())
            (old if j["key"] in self.work.done else jobs).append((j, g))
        ids_of, res = {j["key"]: g for j, g in jobs + old}, [self.work.done[j["key"]] for j, _ in old]
        for (j, g), r in zip(old, res):                                          # best scores of the groups finished before a restart
            h = floats(r["hits"])
            m = score_of(np.concatenate([floats(j["prev"]), h], axis=2) if j["prev"] else h)
            insert(B, (m * np.array([1.0, self.unit(g[0], "seconds")])[:, None, None, None]).transpose(0, 3, 1, 2).reshape(2, len(self.targets), -1))
        for r in self.pool([j for j, _ in jobs]):
            self.work.add(r)
            res.append(r)
        for r in res:
            for i, h, l in zip(ids_of[r["key"]], r["hits"], r["low"]):
                was = record.get(i, {"hits": [[] for _ in AVGS], "low": [[] for _ in AVGS]})
                record[i] = {"hits": [a + b for a, b in zip(was["hits"], h)], "low": [a + b for a, b in zip(was["low"], l)]}

    def rank(self, t, u, seeds, record=None):
        """[(score (`score_of`) in unit u, -seeds that arrive, mean cost of these, median of the smallest gaps, configuration, average)] from the best, among the
        configurations run on `seeds` seeds or more."""
        out = []
        for i, r in (self.rec if record is None else record).items():
            for o in range(len(AVGS)):
                if len(r["hits"][o]) >= seeds:
                    h = [INF if s[t] is None else s[t] for s in r["hits"][o]]
                    fin = [x for x in h if x < INF]
                    out.append((float(score_of(np.array(h)[None, None])[0, 0]) * self.unit(i, u), -len(fin), float(np.mean(fin)) if fin else INF, float(np.median(r["low"][o])), i, o))
        return sorted(out)

    def tune(self):
        """{(target number, unit): the ranking after stage 2} (design, Section 4, points 1 and 2)."""
        nt, both, final = range(len(self.targets)), len(TUNE) + len(MORE), {}
        self.run(range(len(self.cfgs)), TUNE, None, BEST)
        lowest = min(min(o) for r in self.rec.values() for o in r["low"])
        aims, near, tried = {}, {}, [t for t in nt if lowest <= HOPELESS * self.targets[t]]
        first = {(t, u): self.rank(t, u, 2)[:BEST] for t in nt for u in UNITS}
        for (t, u), L in first.items():
            for x in L if t in tried else ():
                aims.setdefault(x[4], set()).add(t)
            for x in L[:AROUND] if t in tried else ():
                c = self.cfgs[x[4]]
                for k in (dict(c, lr=float(f"{c['lr'] * FACTOR:.4g}")), dict(c, lr=float(f"{c['lr'] / FACTOR:.4g}")), dict(c, warm=WARM)):
                    near.setdefault(self.add(k), set()).add(t)
        near = {i: v for i, v in near.items() if i not in aims}
        self.run(sorted(aims), MORE, aims, AROUND)
        self.run(sorted(near), TUNE + MORE, near, AROUND, fresh=False)
        for _ in range(EDGE_TIMES):
            more = {}
            for t in tried:
                for u in UNITS:
                    c = self.cfgs[self.rank(t, u, both)[0][4]]
                    ratio = STEPS[1] / STEPS[0] if c["lr"] >= STEPS[-1] else STEPS[0] / STEPS[1] if c["lr"] <= STEPS[0] else None
                    for k in range(1, EDGE_VALUES + 1) if ratio else ():
                        i = self.add(dict(c, lr=float(f"{c['lr'] * ratio ** k:.4g}")))
                        if i not in self.rec:
                            more.setdefault(i, set()).add(t)
            if not more:
                break
            self.moved += 1
            self.run(sorted(more), TUNE + MORE, more, AROUND, fresh=False)
        for (t, u), L in first.items():
            final[(t, u)] = self.rank(t, u, both) if t in tried else L
        return final

    def longer(self, final, ours):
        """Point 4, for the seconds: every configuration may use LONG_TIMES times the time `ours` of our method to 1e-6, at least 100 and at most LONG_MAX
        passes. The BEST ones for each gap down to 1e-6 go on, and long horizons are added; two seeds, then the AROUND best get the others.
        Updates `final`; returns {configuration: its limit in passes} and the target numbers whose limit was cut at LONG_MAX without an arrival."""
        limits, undecided, both = {}, [], len(TUNE) + len(MORE)
        wanted = lambda i: LONG_TIMES * ours / self.unit(i, "seconds")  # noqa: E731
        for t, target in enumerate(self.targets):
            L = final[(t, "seconds")]
            c, ids = self.cfgs[L[0][4]], [x[4] for x in L[:BEST]]
            if target < 1e-6 or max(map(wanted, ids)) <= BUDGET:
                continue
            ids += [self.add(dict(c, lr=float(f"{c['lr'] * FACTOR ** k:.4g}"), sched=s, a=T)) for k in LONG_STEPS for s in ("cos", "lin") for T in LONG_HORIZONS]
            limits.update({i: int(np.ceil(min(LONG_MAX, max(BUDGET, wanted(i))))) for i in ids})
            rec = {}
            for seeds in (TUNE, MORE):
                B = np.frombuffer(GG["best"].get_obj()).reshape(2, len(self.targets), BEST)
                B[:] = INF
                B[1, t, :AROUND] = np.sort([x[0] for x in L[:AROUND]] + [INF] * AROUND)[:AROUND]      # what is known within 100 passes
                for P in sorted({limits[i] for i in ids}):
                    v = sorted({i for i in ids if limits[i] == P})
                    self.run(v, seeds, {i: {t} for i in v}, AROUND, P, fresh=False, record=rec)
                ids = [x[4] for x in self.rank(t, "seconds", 2, rec)[:AROUND]]
            final[(t, "seconds")] = sorted(L + self.rank(t, "seconds", both, rec))
            if final[(t, "seconds")][0][0] == INF and max(map(wanted, limits)) > LONG_MAX:
                undecided.append(t)
        return limits, undecided

    def five(self, final):
        """{(target number, unit): the smallest median, on the reporting seeds, of the five best of stage 2} (point 3: a bound that favours Adam)."""
        aims, rec = {}, {}
        for (t, u), L in final.items():
            for x in L[:AROUND] if L[0][0] < INF else ():
                aims.setdefault(x[4], set()).add(t)
        if aims:
            self.run(sorted(aims), SEEDS, aims, AROUND, record=rec)
        out = {}
        for (t, u), L in final.items():
            mine = {(x[4], x[5]) for x in L[:AROUND]}
            v = [x[0] for x in self.rank(t, u, len(SEEDS), rec) if (x[4], x[5]) in mine]
            out[(t, u)] = float(f"{min(v):.5g}") if v and min(v) < INF else None
        return out


# ------------------------------------------------------------------ reporting runs
class FineRecorder(core.Recorder):
    """core.Recorder on the checkpoint grid of the test."""

    def __init__(self, prob, stop_gap, budget):
        super().__init__(prob, budget=budget, stop_gap=stop_gap)
        self._grid = [c * prob.n for c in fine_grid(budget)]


def single(job):
    """One reported run, stopped at its smallest target."""
    cfg, seed, stop, budget = job
    prob = GG["prob"]
    rec = FineRecorder(prob, stop, budget)
    run(prob, cfg, seed, rec)
    rec.finish()
    pts = [[round(p[0], 5), float(f"{p[1]:.4g}"), float(f"{p[2]:.4g}"), 0, int(p[4])] for p in rec.points]
    return {"seed": seed, "status": rec.status, "points": pts}


def cut(r, target):
    """The run up to the first checkpoint at or below the target."""
    pts = r["points"]
    k = next((i for i, p in enumerate(pts) if p[2] <= target), None)
    return r if k is None else {"seed": r["seed"], "status": f"stopped: reached {target:g}", "points": pts[:k + 1]}


def summary(runs, target, spp):
    """Median over the seeds of the passes to the target (null unless at least 6 of 10 arrive), and passes x seconds per pass."""
    h = [next((p[0] for p in r["points"] if p[2] <= target), INF) for r in runs]
    k = sum(x < INF for x in h)
    m = float(np.median(h)) if k >= 0.6 * len(h) else None
    return {"reached": k, "passes": m, "seconds": None if m is None or not np.isfinite(m) else float(f"{m * spp:.4g}"),
            "lowest_gap": float(f"{np.median([min(p[2] for p in r['points']) for r in runs]):.3g}")}


# ------------------------------------------------------------------ files, pool, command `run`
class Work:
    """Finished groups of runs of a part, one JSON line each, so that a job that was cut goes on where it stopped."""

    def __init__(self, path):
        self.path, self.done = Path(path), {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.done[r["key"]] = r
                except ValueError:                                               # a line cut in the middle
                    pass

    def add(self, r):
        self.done[r["key"]] = r
        with open(self.path, "a") as f:
            f.write(json.dumps(r) + "\n")

    def clear(self):
        self.done = {}
        if self.path.exists():
            self.path.unlink()


def get_problem(name, lam):
    """The problem, with its reference value; a fresh one is refused until the method is frozen."""
    if name in OPENED:
        prob = core.load_problem(name, lam)
        prob.suite, prob.abs_target = "stageA", None
        return prob
    import problems
    if problems.meta(name)["status"] != "opened":
        problems.lock(name)
    return problems.load(name, lam)


def expand(names):
    if any(n.startswith("suite:") for n in names):
        import problems
        names = [x for n in names for x in (problems.names(n[6:]) if n.startswith("suite:") else [n])]
    return names


def sizes(name):
    """(n, d, K) from public metadata, without opening the data."""
    if name in OPENED:
        return {"mnist": (60000, 784, 10), "digits": (1797, 64, 10)}.get(name) or __import__("libsvm").SIZES[name]
    e = __import__("problems").meta(name)["expected"]
    return e["n"], e["d"], e["K"]


def parts(names, m):
    """Splits the problems into m parts of similar estimated cost."""
    out, load = [[] for _ in range(m)], [0.0] * m
    for n in sorted(names, key=lambda n: -estimate(n)):
        i = load.index(min(load))
        out[i].append(n)
        load[i] += estimate(n)
    return out


def multiplications(prob, cfg):
    """Multiplications of one pass, counted as in cadam.py (`ops`): 2 K per nonzero number, 2 K per row, 10 K d per update, 11 with an average."""
    K, nnz = (1 if prob.K == 2 else prob.K), (prob._X.nnz if prob.sparse else prob.n * prob.d)
    return float(2 * K * nnz + 2 * prob.n * K + -(-prob.n // cfg["b"]) * K * prob.d * (10 + (cfg["avg"] != "none")))


def line(prob, lam, method, choice, cfg, runs, spp, **more):
    out = {"problem": prob.name, "suite": prob.suite, "lam_name": lam, "lam": prob.lam, "method": method, "track": "tuned", "n": prob.n, "d": prob.d,
           "K": prob.K, "b": cfg["b"], "choice": choice, "cfg": cfg}
    out.update(more)
    out["arithmetic_per_pass"] = multiplications(prob, cfg)
    out.update(seconds_per_pass=float(f"{spp:.5g}"), runs=runs, node=hostlabel.label(), cpu=hostlabel.cpu(), version=VERSION)
    return out


def append(path, lines, zipped=False):
    """One write per cell, so that a cut job leaves whole cells or nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(x) + "\n" for x in lines).encode()
    with open(path, "ab") as f:
        f.write(gzip.compress(data) if zipped else data)


def finished(path, name, lam):
    if not path.exists():
        return False
    return any(r["problem"] == name and r["lam_name"] == lam for r in map(json.loads, path.read_text().splitlines()))


def cell(prob, lam, method, out, workers, ours):
    """One cell: tuning, choice, reporting runs, result lines."""
    work = Work(out.with_name(f".{out.stem}.work"))
    tag = f"{prob.name}/{lam}/{method}"
    grid, draws = ([], []) if method == "adam_default" else (grid_configs(prob), random_configs(prob))
    cfgs = grid + draws or [config(1e-3, "const", b=prob.b)]
    spp = work.done.get(tag + "/spp", {}).get("spp") or seconds_per_pass(prob, cfgs)
    work.add({"key": tag + "/spp", "spp": spp})
    targets, nseeds, t0 = targets_of(prob), len(TUNE) + len(MORE), time.time()
    GG.update(prob=prob, targets=targets, spp=spp, best=mp.Array("d", [INF] * (2 * len(targets) * BEST)))
    with mp.get_context("fork").Pool(workers) as p:
        limits, undecided, five, choice = {}, [], {}, {(None, None): cfgs[0]}
        if grid:
            T = Tuner(prob, cfgs, targets, spp, lambda jobs: p.imap_unordered(sweep, jobs), work, tag)
            final = T.tune()
            five = T.five(final)
            if ours:
                limits, undecided = T.longer(final, ours)
            choice = {k: dict(cfgs[L[0][4]], avg=AVGS[L[0][5]]) for k, L in final.items()}
        t1 = time.time()
        need = {}                                                                # one set of runs for each configuration, down to its smallest target
        for (t, u), c in choice.items():
            P = limits.get(final[(t, u)][0][4], BUDGET) if u == "seconds" else BUDGET
            s, b = need.get(json.dumps(c), (1.0, BUDGET))
            need[json.dumps(c)] = (min(s, targets[-1 if t is None else t]), max(b, P))
        jobs = [(json.loads(c), seed, *v) for c, v in need.items() for seed in SEEDS]
        runs = {}
        for j, r in zip(jobs, p.map(single, jobs, chunksize=1)):
            runs.setdefault(json.dumps(j[0]), []).append(r)
    lines = []
    for (t, u), c in choice.items():
        rs, s = runs[json.dumps(c)], spp[f"{c['b']}:{c['lazy']}"]
        if t is None:
            lines.append(line(prob, lam, method, None, c, rs, s, summary={f"{x:g}": summary(rs, x, s) for x in targets}))
        else:
            lines.append(line(prob, lam, method, {"target": targets[t], "unit": u}, c, [cut(r, targets[t]) for r in rs], s,
                              summary=summary(rs, targets[t], s), best_of_five=five[(t, u)], edge=edges(c),
                              edge_moves=T.moved, **({"undecided": True} if t in undecided and u == "seconds" else {})))
    if grid:                                                                     # every tuning run in short form; the random draws once more, alone
        head = {"problem": prob.name, "lam_name": lam, "spp": spp, "avgs": AVGS, "targets": targets, "seeds": TUNE + MORE}
        full = [[i, r["hits"], r["low"]] for i, r in sorted(T.rec.items())]
        k = len(grid)
        append(out.with_name(out.stem + ".tuning.gz"), [dict(head, arm="all", draws=[k, k + DRAWS], cfgs=cfgs, runs=full)], zipped=True)
        append(out.with_name(out.stem.replace(method, method + "_random") + ".tuning.gz"),
               [dict(head, arm="random", cfgs=draws, runs=[[i - k, h, l] for i, h, l in full if k <= i < k + DRAWS])], zipped=True)
    append(out, lines)
    work.clear()
    print(f"{prob.name} {lam} {method}: {len(cfgs)} configurations, tuning {t1 - t0:.0f} s, reporting {time.time() - t1:.0f} s, {workers} workers", flush=True)
    for x in lines if grid else []:
        print("   ", describe(x), flush=True)


def cmd_run(a):
    k, m = map(int, a.part.split("/"))
    mine, tail = parts(expand(a.names), m)[k - 1], "" if m == 1 else f"__part{k}"
    workers = a.workers or len(os.sched_getaffinity(0))
    ours = json.loads(Path(a.ours).read_text()) if a.ours else {}
    for name in sorted(mine, key=estimate):
        prob = None
        for method in a.methods.split(","):
            suite = "stageA" if name in OPENED else __import__("problems").meta(name)["suite"]
            out = Path(a.out) / suite / f"{method}{tail}.jsonl"
            if finished(out, name, a.lam):
                print(f"{name} {a.lam} {method}: already done", flush=True)
                continue
            prob = prob or get_problem(name, a.lam)
            out.parent.mkdir(parents=True, exist_ok=True)
            cell(prob, a.lam, method, out, workers, ours.get(name))


# ------------------------------------------------------------------ commands `cost` and `table`
def estimate(name):
    """Core-seconds of `run` at one ridge (dense data)."""
    n, d, K = sizes(name)
    k = 1 if K == 2 else K
    bs = sorted({min(b or 128, n) for b in BATCHES + ((SMALL_BATCH,) if n < SMALL else ())})
    share = 2 * len(STEPS) * len(SCHEDULES) * 1.0                                # two seeds; the other stages make up for the runs that stop early
    return share * 100 * (sum(n / b for b in bs) * (3e-6 + 1.2e-8 * k * d) + len(bs) * n * k * (2.5e-8 + 5e-10 * d))


def cmd_cost(a):
    tot = 0.0
    for n in expand(a.names):
        e = estimate(n)
        tot += e
        print(f"{n:20s} n d K = {sizes(n)}  {e:8.0f} core-s, {e / 8 / 60:6.1f} min on 8 cores")
    print(f"total {tot / 3600:.1f} core-hours, {tot / 8 / 3600:.1f} h on 8 cores, per ridge")


def edges(c):
    """The limits of the grid of stage 1 that a configuration touches or has passed (empty for the random draws)."""
    if (c["beta1"], c["beta2"], c["eps"]) != (BETA1, BETA2, EPS):
        return []
    at = {"smallest step": c["lr"] <= STEPS[0], "largest step": c["lr"] >= STEPS[-1], "smallest batch": c["b"] in (32, SMALL_BATCH), "largest batch": c["b"] >= BATCHES[-1]}
    if c["sched"] == "exp":
        at.update({"fastest rate": c["a"] == RATES[0], "slowest rate": c["a"] == RATES[-1]})
    if c["sched"] in ("cos", "lin"):
        at.update({"shortest horizon": c["a"] == HORIZONS[0], "longest horizon": c["a"] >= HORIZONS[-1]})
    return [k for k, v in at.items() if v]


def describe(x):
    c, s = x["cfg"], x["summary"]
    par = {"exp": f" q={c['a']:.3g}", "cos": f" T={c['a']}", "lin": f" T={c['a']}"}.get(c["sched"], "")
    ext = "" if (c["beta1"], c["beta2"], c["eps"]) == (BETA1, BETA2, EPS) else f" beta=({c['beta1']:.2g},{c['beta2']:.3g}) eps={c['eps']:.0e}"
    p, sec = ("-", "-") if s["passes"] is None else (f"{s['passes']:.4g}", f"{s['seconds']:.3g}")
    e = ", ".join(edges(c))
    return (f"{x['choice']['target']:<6g} {x['choice']['unit']:8s} {p:>6s} passes {sec:>8s} s {s['reached']:2d}/10 low {s['lowest_gap']:.1e} | "
            f"{c['sched']}{par} lr={c['lr']:.3g} b={c['b']}{'' if c['avg'] == 'none' else ' ' + c['avg']}{' lazy' if c['lazy'] else ''}"
            f"{' warm' if c['warm'] else ''}{ext}" + (f" | {e}" if e else ""))


def cmd_table(a):
    """The choices, then how often each edge of the grid is chosen."""
    count, total = {}, 0
    for f in sorted(Path(a.out).glob("*/adam_*.jsonl")):
        for x in map(json.loads, f.read_text().splitlines()):
            if x["lam_name"] != a.lam or a.names and x["problem"] not in a.names:
                continue
            if x["choice"] is None:
                print(f"{x['problem']:12s} default step:", ", ".join(f"{t}: {v['passes']}" for t, v in x["summary"].items()))
                continue
            print(f"{x['problem']:12s}", describe(x))
            if x["summary"]["passes"] is not None:
                total += 1
                for e in x["edge"]:
                    k = (x["choice"]["target"], x["choice"]["unit"], e)
                    count[k] = count.get(k, 0) + 1
    print(f"edges among the {total} choices that arrive:", "; ".join(f"{e} for {u} to {t:g}: {k}" for (t, u, e), k in sorted(count.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for w in ("run", "cost", "table"):
        p = sub.add_parser(w)
        p.add_argument("names", nargs="*")
        p.add_argument("--lam", default="main")
        p.add_argument("--out", default=str(OUT))
        p.add_argument("--methods", default="adam_star,adam_default")
        p.add_argument("--ours", default="", help='file {"problem": seconds of our method (numpy) to 1e-6}: longer runs for the seconds (Section 4, point 4)')
        p.add_argument("--part", default="1/1")
        p.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    {"run": cmd_run, "cost": cmd_cost, "table": cmd_table}[a.what](a)


if __name__ == "__main__":
    main()
