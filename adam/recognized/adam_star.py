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
  averages   AVGS: every run is looked at through its last iterate and through ema1, the exponential average of its iterates with a time constant
             of one pass and the bias correction of Algorithm 1, sampled SAMPLES times per pass (negligible cost)
  random     a second arm (method name adam_star_random): 75 draws per problem; step, beta1, beta2: laws of "Descending through a Crowded Valley"
             (arXiv:2007.01547, Table 4: LU(1e-4,1), LU(0.5,0.999), LU(0.8,0.999); 75 = its large budget, Section 2.3); eps, schedule, batch: ours
  choice     per target and per unit of work. Two seeds (0, 1) for every configuration; the FINALISTS best ones, among those within SLACK of the
             best, get eight more seeds (2 to 9); the median of the ten decides. Seconds = passes x seconds per pass of the single
             run at that batch, measured alone before the pool starts. Then ten other seeds (10 to 19) give the figure
  sparse     two versions. "dense": exact Adam, the ridge moves every coordinate at each update, so the state costs K d per update whatever the
             batch (no closed form exists for m / sqrt(v) of an untouched coordinate while the ridge acts); "lazy": only the
             columns present in the batch are updated (rule of torch.optim.SparseAdam), their ridge divided by the probability that the
             column is in a batch; other iterates, used in addition (key "lazy")

WHY STOPPING A TUNING RUN EARLY COSTS ADAM NOTHING. The two seeds of a configuration run side by side. For a target, a configuration is
out only if (a) its score cannot be lower than SLACK times a score already obtained by another configuration, in passes AND in seconds (the
passes already made are a lower bound of the median), or (b) a proof says that no later iterate can reach it: by convexity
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
RATES = (0.5, 0.7, 0.85, 0.93, 0.97)
HORIZONS = (3, 7, 17, 42, 100)
SCHEDULES = (("const", 0), ("sqrt", 0)) + tuple(("exp", q) for q in RATES) + tuple((k, T) for k in ("cos", "lin") for T in HORIZONS)
BATCHES = (8, 32, 128, 512)                # a batch above n/4 is skipped
SMALL = 20000                               # the batch of 8 is tried when n <= SMALL
AVGS = ("none", "ema1")
WARMS = (0.0, 1.0)
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
DRAWS = 75
TUNE, MORE, SEEDS = (0, 1), tuple(range(2, 10)), tuple(range(10, 20))
SLACK, FINALISTS = 1.5, 16
SAMPLES = 16                                # samples of the averages per pass
CHUNK = 50000                               # numbers in the iterates of one group of configurations (stays in the cache)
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


def reach_ahead(cfgs, t, p, upp):
    """Bound of the distance (largest coordinate) that each configuration can still cover after t updates = p passes (whole number)."""
    out = np.full(len(cfgs), INF)
    starts = np.arange(p, BUDGET) * upp                                          # the steps decrease: upp times the step at the start of a pass
    tot = upp * steps_of([dict(c, warm=0.0) for c in cfgs], starts, upp).sum(axis=0)
    for j, c in enumerate(cfgs):
        r = c["beta1"] ** 2 / c["beta2"]
        if r < 1:
            out[j] = tot[j] * (1 - c["beta1"]) / np.sqrt((1 - c["beta2"]) * (1 - r)) / (1 - c["beta1"] ** (t + 1))
    return out


# ------------------------------------------------------------------ tuning
GG = {}                                     # problem, configurations, best scores: shared with the workers by fork


def sweep(job):
    """A group of configurations on the tuning seeds, side by side. job = (key, configurations, seeds, aims): aims lists, for each configuration, the
    targets it is a finalist for (None: first stage, every target). Returns {"ids", "seeds", "hits": [config][average][seed][target] (passes or null),
    "low": [config][average][seed] smallest gap seen}."""
    key, ids, seeds, aims = job
    prob, cfgs, best, spp = GG["prob"], [GG["cfgs"][i] for i in ids], GG["best"], GG["spp"]
    half, b = prob.K == 2, cfgs[0]["b"]
    grid = [g * prob.n for g in fine_grid()]
    upp = float(-(-prob.n // b))
    M, O, S, tg = len(ids), len(AVGS), len(seeds), np.array(TARGETS)
    hits, low = np.full((M, O, S, len(tg)), INF), np.full((M, O, S), INF)
    never = np.zeros((M, O, S, len(tg)), dtype=bool)
    aim = np.array([[aims is None or t in aims[x] for t in range(len(tg))] for x in range(M)])[:, None, :]
    cost = np.array([1.0, spp[f"{b}:{cfgs[0]['lazy']}"]])                        # per pass, in the two units
    end = np.array([c["a"] if c["sched"] in ("cos", "lin") else BUDGET for c in cfgs], dtype=float)
    ends, live = set(end), np.arange(M)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        runs = [adam(prob, cfgs, s, b, grid, AVGS, half) for s in seeds]
        keep = [None] * S
        for k, g in enumerate(grid):
            whole = g % prob.n == 0
            for s, r in enumerate(runs):
                rows, t, W, A = r.send(keep[s])
                p = rows / prob.n
                check = whole and p >= 10 and p % 5 == 0
                if check:
                    ahead = reach_ahead([cfgs[i] for i in live], t, int(p), upp)
                for o, a in enumerate(A):
                    q = gaps(prob, a, half, check)
                    if check:
                        q, slope = q
                        far = ahead + np.abs(a - W).max(axis=1).reshape(-1, len(live)).max(axis=0)
                        never[live, o, s] |= (q - slope * far)[:, None] > tg
                    q = np.where(np.isfinite(q), q, INF)
                    low[live, o, s] = np.minimum(low[live, o, s], q)
                    new = (q[:, None] <= tg) & np.isinf(hits[live, o, s])
                    h = hits[live, o, s]
                    h[new] = p
                    hits[live, o, s] = h
            keep = [None] * S
            if not whole and k + 1 < len(grid):
                continue
            done = np.isfinite(hits).all(axis=2)
            with best.get_lock():
                B = np.frombuffer(best.get_obj()).reshape(2, len(tg))
                if aims is None and done.any():
                    np.minimum(B, np.where(done, np.median(hits, axis=2), INF).min(axis=(0, 1)) * cost[:, None], out=B)
                B = B.copy()
            bound = np.median(np.minimum(hits, max(p, grid[min(k + 1, len(grid) - 1)] / prob.n)), axis=2)
            lost = (bound * cost[:, None, None, None] > SLACK * B[:, None, None]).all(axis=0)
            open_ = (aim & ~done & ~lost & ~never.all(axis=2)).any(axis=(1, 2)) & (end > p)
            stay = np.flatnonzero(open_[live])
            if len(stay) == 0:
                break
            if len(stay) <= 0.85 * len(live) or p in ends:
                live = live[stay]
                keep = [stay] * S
        for r in runs:
            r.close()
    f = [[[[float(f"{x:.6g}") if np.isfinite(x) else None for x in s] for s in o] for o in c] for c in hits]
    return {"key": key, "ids": list(map(int, ids)), "seeds": list(seeds), "hits": f, "low": [[[float(f"{x:.3g}") for x in o] for o in c] for c in low]}


def groups(prob, cfgs, ids):
    """Cuts the configurations into groups that run together: same batch and version, neighbouring horizons, iterates that stay in the cache."""
    K = 1 if prob.K == 2 else prob.K
    size = int(np.clip(CHUNK // (K * prob.d), 2, 64))
    out, by = [], {}
    for i in sorted(ids, key=lambda i: (cfgs[i]["a"] if cfgs[i]["sched"] in ("cos", "lin") else BUDGET + 1, cfgs[i]["sched"], cfgs[i]["a"])):
        by.setdefault((cfgs[i]["b"], cfgs[i]["lazy"]), []).append(i)
    for v in by.values():
        n = max(size, 8) if cfgs[v[0]]['lazy'] else size
        out += [v[s:s + n] for s in range(0, len(v), n)]
    return sorted(out, key=lambda v: (cfgs[v[0]]["b"], -len(v)))                 # the long groups (small batches) first


def batches_of(n):
    return [b for b in BATCHES if b <= n / 4 and (b > 8 or n <= SMALL)]


def grid_configs(prob):
    """The registered grid. Sparse data: both versions of the update."""
    bs = batches_of(prob.n)
    return [config(lr, s, a, b, lazy=z, warm=w) for b in bs for z in ((0, 1) if prob.sparse else (0,)) for w in WARMS
            for s, a in SCHEDULES for lr in STEPS]


def random_configs(prob):
    """75 draws, a different list for each problem (seed: CRC-32 of its name)."""
    r = np.random.default_rng([20261225, zlib.crc32(prob.name.encode())])
    lu = lambda a, b: float(f"{np.exp(r.uniform(np.log(a), np.log(b))):.6g}")  # noqa: E731
    bs = batches_of(prob.n)
    out = []
    for _ in range(DRAWS):
        lr, b1, b2, eps = lu(1e-4, 1.0), lu(0.5, 0.999), lu(0.8, 0.999), lu(1e-10, 1e-2)
        kind = ("const", "sqrt", "exp", "cos", "lin")[r.integers(5)]
        q, T = 1.0 - lu(1.0 - RATES[-1], 1.0 - RATES[0]), int(round(lu(HORIZONS[0], HORIZONS[-1])))
        out.append(config(lr, kind, q if kind == "exp" else T if kind in ("cos", "lin") else 0, int(bs[r.integers(len(bs))]),
                          lazy=int(r.integers(2)) if prob.sparse else 0, warm=WARMS[r.integers(len(WARMS))], beta1=b1, beta2=b2, eps=eps))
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


def rank(res, spp, cfgs, unit, t):
    """[(score, mean, smallest gap, config, average)] from the best. score: median over the seeds of the cost, infinite unless more than half arrive."""
    out = []
    for i, r in res.items():
        c = cfgs[i]
        u = 1.0 if unit == "passes" else spp[f"{c['b']}:{c['lazy']}"]
        for o in range(len(AVGS)):
            h = [INF if s[t] is None else s[t] for s in r["hits"][o]]
            fin = [x for x in h if x < INF]
            out.append((float(np.median(h)) * u, -len(fin), float(np.mean(fin)) * u if fin else INF, float(np.median(r["low"][o])), i, o))
    return sorted(out)


def tune(prob, cfgs, pool, spp, work, tag):
    """The two stages. Returns ({(target, unit): configuration}, short record of every tuning run)."""
    def stage(name, ids, seeds, aims):
        res, todo = {}, []
        for j, g in enumerate(groups(prob, cfgs, ids)):
            key = f"{tag}/{name}/{len(g)}:" + "%08x" % zlib.crc32(json.dumps([cfgs[i] for i in g] + [seeds, aims and [aims[i] for i in g], VERSION, AVGS]).encode())
            if key in work.done:
                res[key] = work.done[key]
            else:
                todo.append((key, g, seeds, aims and [aims[i] for i in g]))
        for r in () if aims else res.values():                                  # best scores of the groups already finished
            h = np.array([[[[INF if x is None else x for x in s] for s in o] for o in c] for c in r["hits"]]).mean(axis=2).min(axis=(0, 1))
            c = cfgs[r["ids"][0]]
            B = np.frombuffer(GG["best"].get_obj()).reshape(2, len(TARGETS))
            np.minimum(B, h * np.array([[1.0], [spp[f"{c['b']}:{c['lazy']}"]]]), out=B)
        for r in pool(todo):
            work.add(r)
            res[r["key"]] = r
        return {i: {"hits": r["hits"][x], "low": r["low"][x]} for r in res.values() for x, i in enumerate(r["ids"])}
    first = stage("two", range(len(cfgs)), TUNE, None)
    want = {}
    for t in range(len(TARGETS)):
        for u in UNITS:
            L = rank(first, spp, cfgs, u, t)
            full = [x for x in L if x[1] == -len(TUNE) and x[0] <= SLACK * L[0][0]]
            for x in full[:FINALISTS] or L[:FINALISTS // 4]:                     # nobody arrives with both seeds: the closest ones
                want.setdefault(x[4], set()).add(t)
    more = stage("more", sorted(want), MORE, {i: sorted(v) for i, v in want.items()})
    both = {i: {k: [a + b for a, b in zip(first[i][k], more[i][k])] for k in ("hits", "low")} for i in more}
    choice = {}
    for t, target in enumerate(TARGETS):
        for u in UNITS:
            s = rank(both, spp, cfgs, u, t)[0]
            choice[(target, u)] = dict(cfgs[s[4]], avg=AVGS[s[5]])
    short = [[i, r["hits"], r["low"]] for i, r in sorted({**first, **both}.items())]
    return choice, short


# ------------------------------------------------------------------ reporting runs
class FineRecorder(core.Recorder):
    """core.Recorder on the checkpoint grid of the test."""

    def __init__(self, prob, stop_gap):
        super().__init__(prob, budget=BUDGET, stop_gap=stop_gap)
        self._grid = [c * prob.n for c in fine_grid()]


def single(job):
    """One reported run, stopped at its smallest target."""
    cfg, seed, stop = job
    prob = GG["prob"]
    rec = FineRecorder(prob, stop)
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
        prob.suite = "stageA"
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


def line(prob, lam, method, track, choice, cfg, runs, spp, **more):
    out = {"problem": prob.name, "suite": prob.suite, "lam_name": lam, "lam": prob.lam, "method": method, "track": track, "n": prob.n, "d": prob.d,
           "K": prob.K, "b": cfg["b"], "choice": choice, "cfg": cfg}
    out.update(more)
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


def cmd_run(a):
    k, m = map(int, a.part.split("/"))
    mine, tail = parts(expand(a.names), m)[k - 1], "" if m == 1 else f"__part{k}"
    workers = a.workers or len(os.sched_getaffinity(0))
    method_of = {"grid": "adam_star", "random": "adam_star_random", "default": "adam_default"}
    for name in sorted(mine, key=estimate):
        t0 = time.time()
        prob = None
        for arm in a.arms.split(","):
            method = method_of[arm]
            if prob is None:
                prob = get_problem(name, a.lam)
            out = Path(a.out) / prob.suite / f"{method}{tail}.jsonl"
            if finished(out, name, a.lam):
                print(f"{name} {a.lam} {method}: already done", flush=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            work = Work(out.with_name(f".{method}{tail}.work"))
            cfgs = {"grid": grid_configs, "random": random_configs, "default": lambda p: [config(1e-3, "const", b=p.b)]}[arm](prob)
            tag = f"{name}/{a.lam}/{arm}"
            spp = work.done.get(tag + "/spp", {}).get("spp") or seconds_per_pass(prob, cfgs)
            work.add({"key": tag + "/spp", "spp": spp})
            GG.update(prob=prob, cfgs=cfgs, spp=spp, best=mp.Array("d", [INF] * (2 * len(TARGETS))))
            with mp.get_context("fork").Pool(workers) as p:
                t1 = time.time()
                if arm == "default":
                    choice, short = {(None, None): cfgs[0]}, []
                else:
                    choice, short = tune(prob, cfgs, lambda jobs: p.imap_unordered(sweep, jobs), spp, work, tag)
                t2 = time.time()
                stops = {}
                for (t, u), c in choice.items():
                    s = json.dumps(c)
                    stops[s] = min(stops.get(s, 1.0), t or min(TARGETS))
                jobs = [(json.loads(s), seed, stop) for s, stop in stops.items() for seed in SEEDS]
                res = p.map(single, jobs, chunksize=1)
            runs = {}
            for (c, seed, stop), r in zip(jobs, res):
                runs.setdefault(json.dumps(c), []).append(r)
            lines = []
            for (t, u), c in choice.items():
                rs, s = runs[json.dumps(c)], spp[f"{c['b']}:{c['lazy']}"]
                if t is None:
                    lines.append(line(prob, a.lam, method, "tuned", None, c, rs, s, summary={f"{x:g}": summary(rs, x, s) for x in TARGETS}))
                else:
                    lines.append(line(prob, a.lam, method, "tuned", {"target": t, "unit": u}, c, [cut(r, t) for r in rs], s, summary=summary(rs, t, s)))
            if short:
                append(out.with_name(out.stem + ".tuning.gz"), [{"problem": name, "lam_name": a.lam, "arm": arm, "spp": spp, "avgs": AVGS, "targets": TARGETS,
                                                                 "seeds": TUNE + MORE, "cfgs": cfgs, "runs": short}], zipped=True)
            append(out, lines)
            work.clear()
            print(f"{name} {a.lam} {method}: {len(cfgs)} configurations, tuning {t2 - t1:.0f} s, reporting {time.time() - t2:.0f} s, "
                  f"cell {time.time() - t0:.0f} s, {workers} workers", flush=True)
            for x in lines if arm != "default" else []:
                print("   ", describe(x), flush=True)


# ------------------------------------------------------------------ commands `cost` and `table`
def estimate(name):
    """Core-seconds of the grid arm at one ridge. Constants fitted on the development runs (see cmd_cost)."""
    n, d, K = sizes(name)
    k = 1 if K == 2 else K
    upd = sum(n / b for b in batches_of(n)) * 100
    nb = len(batches_of(n))
    cfg_seed = 2 * len(STEPS) * len(SCHEDULES) * 0.6                             # 0.6: share of the 100 passes that is run on average
    return cfg_seed * (upd * (3e-6 + 1.2e-8 * k * d) + nb * 100 * n * k * (2.5e-8 + 5e-10 * d))


def cmd_cost(a):
    tot = 0.0
    for n in expand(a.names):
        e = estimate(n)
        tot += e
        print(f"{n:20s} n d K = {sizes(n)}  {e:8.0f} core-s, {e / 8 / 60:6.1f} min on 8 cores")
    print(f"total {tot / 3600:.1f} core-hours, {tot / 8 / 3600:.1f} h on 8 cores, per ridge")


def edges(c):
    """The limits of the grid that a configuration touches (empty for the random arm, whose values are not on the grid)."""
    if c["lr"] not in STEPS:
        return []
    at = {"smallest step": c["lr"] == STEPS[0], "largest step": c["lr"] == STEPS[-1], "smallest batch": c["b"] == min(BATCHES),
          "largest batch": c["b"] == max(BATCHES)}
    if c["sched"] == "exp":
        at.update({"fastest rate": c["a"] == RATES[0], "slowest rate": c["a"] == RATES[-1]})
    if c["sched"] in ("cos", "lin"):
        at.update({"shortest horizon": c["a"] == HORIZONS[0], "longest horizon": c["a"] == HORIZONS[-1]})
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
    """For each problem, target and unit the better of the two arms, with the figure of the other; then how often each edge of the grid is chosen."""
    rows, count, total = {}, {}, 0
    for f in sorted(Path(a.out).glob("*/adam_star*.jsonl")):
        for x in map(json.loads, f.read_text().splitlines()):
            if x["lam_name"] == a.lam and x["choice"] and (not a.names or x["problem"] in a.names):
                rows.setdefault(x["problem"], {}).setdefault((-x["choice"]["target"], x["choice"]["unit"]), []).append(x)
    for name, d in rows.items():
        print(name)
        for (t, u), xs in sorted(d.items()):
            xs.sort(key=lambda x: (INF if x["summary"][u] is None else x["summary"][u], x["summary"]["lowest_gap"]))
            other = " ".join(f"({x['method'][10:] or 'grid'}: {x['summary'][u] if x['summary'][u] is not None else '-'})" for x in xs[1:])
            print("   ", f"{xs[0]['method'][10:] or 'grid':7s}", describe(xs[0]), other)
            for x in xs:
                if x["method"] == "adam_star" and x["summary"]["passes"] is not None:
                    total += 1
                    for e in edges(x["cfg"]):
                        count[(-t, e)] = count.get((-t, e), 0) + 1
    print(f"edges among the {total} choices of the grid arm that arrive:", ", ".join(f"{e} at {t:g}: {k}" for (t, e), k in sorted(count.items(), key=str)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for w in ("run", "cost", "table"):
        p = sub.add_parser(w)
        p.add_argument("names", nargs="*")
        p.add_argument("--lam", default="main")
        p.add_argument("--out", default=str(OUT))
        p.add_argument("--arms", default="grid,random,default")
        p.add_argument("--part", default="1/1")
        p.add_argument("--workers", type=int, default=0)
        p.add_argument("--warms", default="", help="development only: lengths of the warm-up to try, in passes, e.g. 0,1")
        p.add_argument("--batches", default="", help="development only: batch sizes to try, e.g. 8,16")
    a = ap.parse_args()
    global WARMS, BATCHES
    WARMS = tuple(float(x) for x in a.warms.split(",")) if a.warms else WARMS
    BATCHES = tuple(int(x) for x in a.batches.split(",")) if a.batches else BATCHES
    {"run": cmd_run, "cost": cmd_cost, "table": cmd_table}[a.what](a)


if __name__ == "__main__":
    main()
