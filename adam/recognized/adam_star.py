#!/usr/bin/env python3
"""Adam with every reasonable advantage: the opponent of the test on recognized benchmarks (design:
paper/adam/notes/v3_recognized_benchmarks.md, Section 4; interface: adam/recognized/README.md; earlier study:
adam/dev2/recognized/adam_fair.md). Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (page 2), on the minibatch gradient of F.

  python3 adam/recognized/adam_star.py run NAMES [--lam main] [--arms grid,random,default] [--part k/m] [--workers N] [--out DIR]
        NAMES: problems (or suite:S, or the development datasets of the harness: mushrooms, ..., mnist). Restart-safe: finished cells are
        skipped, and inside a cell the finished groups of runs are kept in a work file.
  python3 adam/recognized/adam_star.py table [--out DIR] [--lam main]     best passes and seconds per target, configuration, edges reached
  python3 adam/recognized/adam_star.py cost NAMES                         estimate of the time of `run`

WHAT ADAM GETS
  order      one fresh permutation per pass, the last batch of a pass is shorter (core.batches, "rr")
  grid       STEPS x SCHEDULES x BATCHES (constants below); p = passes made = t / ceil(n/b), t = updates made:
             const lr | sqrt lr / sqrt(t+1) (Adam's paper, Sections 4 and 6.1) | exp lr q^p | cos lr (1 + cos(pi p/T))/2 | lin lr (1 - p/T); the last two
             end at T passes. `warm`: the step grows linearly over the first passes. `inv` lr / (1 + p/t0) is there for the check against adam.py
  averages   AVGS: every run is looked at through its last iterate and through averages of its iterates, sampled SAMPLES times per pass
             (negligible cost). ema1: exponential average over about one pass; poly3: weights growing like j^3 (Shamir and Zhang 2013)
  random     a second arm (method name adam_star_random): 75 draws per problem; step, beta1, beta2: laws of "Descending through a Crowded Valley"
             (arXiv:2007.01547, Table 4: LU(1e-4,1), LU(0.5,0.999), LU(0.8,0.999); 75 = its large budget, Section 2.3); eps, schedule, batch: ours
  choice     per target and per unit of work. Two seeds (0, 1) for every configuration; the FINALISTS best ones, among those within SLACK of the
             best, get three more seeds (2, 3, 4); the median of the five decides. Seconds = passes x seconds per pass of the single
             run at that batch, measured alone before the pool starts. Then ten other seeds (10 to 19) give the figure
  sparse     two versions. "dense": exact Adam, the ridge moves every coordinate at each update, so the state costs K d per update whatever the
             batch (no closed form exists for m / sqrt(v) of an untouched coordinate while the ridge acts); "lazy": only the
             columns present in the batch are updated (rule of torch.optim.SparseAdam), their ridge divided by the probability that the
             column is in a batch; other iterates, used in addition (key "lazy")

WHY STOPPING A TUNING RUN EARLY COSTS ADAM NOTHING. The two seeds of a configuration run side by side. For a target, a configuration is
out only if (a) its score cannot be lower than SLACK times a score already obtained by another configuration, in passes AND in seconds (the
passes already made are a lower bound), or (b) a proof says that no later iterate can reach it: by convexity
F(W') >= F(W) - ||grad F(W)||_1 max|W' - W|, and Adam moves a coordinate by at most C lr_t at update t, C = (1 - beta1) /
(sqrt(1 - beta2) sqrt(1 - beta1^2/beta2)) / (1 - beta1^t) (Cauchy-Schwarz between m and v). A run stops when it is out for, or has reached, every target, or at
the end of its horizon (step zero). A gap above 10 stops nothing (large first steps recover).

ENGINE. `adam` runs M configurations of one batch size at once on the same batches (one matrix product for all). M = 1 is the plain fast loop, used for
the reported and the timed runs (`run`, the interface of the harness). `exact=True`: the arithmetic of adam/bench/methods/adam.py, bit for bit; otherwise the
bias corrections go into two scalars (end of Section 2 of Adam's paper). `half`: with two classes the rows of W are opposite, only one is kept
(tuning only; reported runs keep both, like the other methods).

OUTPUT (README, Section 4; read by stats.py): <out>/<suite>/<method>[__partK].jsonl, one line per (problem, lam, choice = {"target", "unit"}); the runs of a
line stop at its target. Tuning runs in short form: <method>[__partK].tuning.gz (JSON lines)."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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
RATES = (0.5, 0.7, 0.85, 0.93, 0.97)
HORIZONS = (3, 7, 17, 42, 100)
SCHEDULES = (("const", 0), ("sqrt", 0)) + tuple(("exp", q) for q in RATES) + tuple((k, T) for k in ("cos", "lin") for T in HORIZONS)
BATCHES = (32, 128, 512)
AVGS = ("none", "ema1", "poly3")
WARMS = (0.0,)
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
DRAWS = 75
TUNE, MORE, SEEDS = (0, 1), (2, 3, 4), tuple(range(10, 20))
SLACK, FINALISTS = 1.25, 8
SAMPLES = 16                                # samples of the averages per pass
CHUNK = 25000                               # numbers in the iterates of one group of configurations (stays in the cache)
GROUP_BYTES = 262144                        # rows copied at once
OPENED = ("mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4", "sensorless", "rcv1",
          "realsim", "mnist", "digits")     # development datasets of stage A, through core.load_problem
OUT = ROOT / "adam" / "results" / "recognized"
INF = float("inf")


def fine_grid(budget=BUDGET):
    """README, Section 4: every quarter of a pass up to 8, every half pass up to 20, then every pass."""
    return [0.25 * i for i in range(1, 33)] + [8 + 0.5 * i for i in range(1, 25)] + list(range(21, int(budget) + 1))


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
        flag, pos = np.zeros(d, dtype=bool), np.zeros(d, dtype=X.indices.dtype)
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
                    pos[cols] = np.arange(len(cols), dtype=pos.dtype)
                    ind = pos[ind]
                    W1, m1, v1 = (a.take(cols, axis=1) for a in (W, m, v))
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
                W[:, cols], m[:, cols], v[:, cols] = W1, m1, v1
            t += 1
            rows += nb
            if t % every == 0 and avgs != ("none",):
                samples += 1
                for a, name in zip(A, avgs):
                    if name != "none":
                        w = 4.0 / (samples + 3.0)
                        np.subtract(W, a, out=T)
                        T *= max(w, every / upp) if name == "ema1" else w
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
