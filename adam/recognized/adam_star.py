#!/usr/bin/env python3
"""Tuned Adam, the opponent of the test on recognized benchmarks (design: paper/adam/notes/v3_recognized_benchmarks.md, draft 2, Section 4; interface:
adam/recognized/README.md). Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (page 2), on the minibatch gradient of F, ridge included. The runs use the compiled
code, cadam.py; the numpy loop below is the check (test_adamstar.py: same scores).

  python3 adam/recognized/adam_star.py measure NAMES --alone [--lam main] [--out DIR]     seconds per pass of every batch size: one process, alone on a machine, BEFORE `run`
  python3 adam/recognized/adam_star.py run NAMES [--lam main] [--methods adam_star,adam_default,adam_one,adam_metric] [--ours FILE] [--part k/m] [--workers N] [--out DIR]
        NAMES: problems, suite:S, development datasets of the harness (mushrooms, ..., mnist), or subsamples "name@n" (function `subsample`). --ours: JSON file
        {"problem": seconds of our method, compiled, to 1e-6}, needed for the longer runs. Without a line of `measure` the seconds per pass are taken on the spot
        ("spp_alone": false). Restart-safe: finished cells are skipped; inside a cell the finished groups of runs are kept in a hidden file.
  python3 adam/recognized/adam_star.py one [SETS] --out DIR      one configuration for all the tasks, from the development sets -> DIR/adam_one.json, to be copied next to this file
  python3 adam/recognized/adam_star.py table [NAMES] [--out DIR]           the choices and their figures
  python3 adam/recognized/adam_star.py cost NAMES                          estimate of the time of `run`, from public sizes only

WHAT ADAM GETS. A candidate = a configuration and an iterate (the last one, or the exponential average of the iterates, bias corrected as in Algorithm 1).
  order      one fresh permutation per pass; the last batch of a pass is shorter
  step       with p = passes made and t = updates made: const lr | sqrt lr / sqrt(t+1) (Adam's paper, Section 6.1) | inv lr / (1 + p/t0) | exp lr q^p |
             cos lr (1 + cos(pi p/T))/2 | lin lr (1 - p/T); the last two end at T passes; warm-up (linear) over 0 to 10 passes
  form       Adam, or its Nesterov form (NAdam of Dozat 2016 with a constant beta1; PyTorch's NAdam lets beta1 vary with t, momentum_decay = 0.004: not tried): with t the update being
             made, beta1 m_t/(1 - beta1^(t+1)) + (1 - beta1) g_t/(1 - beta1^t) in place of m_t/(1 - beta1^t)
  stage 1    seeds TUNE. (a) the grid STEPS x SCHEDULES x BATCHES, once more in the Nesterov form at the batches NEST_BATCHES; (b) DRAWS draws from the laws of "Descending
             through a Crowded Valley" (arXiv:2007.01547, Table 4: step LU(1e-4,1), beta1 LU(0.5,0.999), beta2 LU(0.8,0.999); 75 is its large budget, Section 2.3; eps, schedule
             and batch: ours), never shortened, because they give the price of a random search; (c) 3,000 draws (fewer when a run is long: EFFORT) from the laws of
             `wide_configs`, half of them in the Nesterov form; (d) 1,000 more (EFFORT) with all the rows in one batch (`full_configs`): every seed gives the same run there
  stage 2    for each gap and unit of cost: seeds MORE for the BEST candidates, then, 5 times (EFFORT), all the `neighbours` of the 5 first ones: the other form, step, warm-up, beta1, beta2,
             eps, batch, length of the average, schedule and its parameter, batch that doubles every 1, 2 or 4 passes; and 12 configurations around each of
             them, everything moved at once. Up to 10 times for a gap that is nearly reached, up to 20 while a best candidate with all the rows in one batch still improves.
             The candidates with all the rows in one batch and the others are searched apart (`Tuner.kinds`), unless the best of one kind costs more than twice (APART) the best of the other
  ranking    the smallest median over the seven tuning seeds among the candidates that arrive with all of them (`score_of`). Seconds = passes x seconds per pass at that
             batch + conversion of the data, for the faster of double and single precision
  choice     the first 5 to 20 candidates of each ranking (80 while none passes) are run on twenty other seeds (CHECK); at every gap, the smallest median among all those, run for this gap or for a
             tighter one, that arrive with 16 of them (`Tuner.confirm`; favours Adam: the first of thousands of candidates owes its place to its seeds in part)
  report     seeds 10 to 19; "best_of_five": smallest median, on these reporting seeds, of the AROUND best candidates (favours Adam)
  longer     for the seconds only: `Tuner.longer`
  gaps       1e-2, 1e-3, 1e-6, 1e-9 and those of the source of the task (`targets_of`)
  seconds    passes x seconds per pass serve the choice only: between shared machines they differ by up to 2.7 for the same configuration. Run `measure` alone first; the
             seconds to be published are those of timing.py. Measured without the average and the Nesterov form (updates up to a sixth longer). For a batch that doubles: the
             mean of its first four stages
  held       runs of seeds 10, 11, 12 of adam_default and of the choices for 1e-3 and 1e-6: loss and error rate on the held-out rows at the checkpoints, outside the clock
  sparse     "dense" is exact Adam: the ridge moves every coordinate at each update. "lazy": only the columns present in the batch are updated (rule of
             torch.optim.SparseAdam), their ridge divided by the probability that the column is in a batch; other iterates, tried in addition

Why (c) and the rounds of neighbours, which draft 2 of the design does not have: on 28 subsamples of 500 to 4,000 rows of opened tasks they lower the reporting median of
the grid of draft 2 by 15 to 22 % (median over the tasks) at the gaps 1e-2 and 1e-3, and Adam reaches 1e-6 within 100 passes on 7 of them instead of 3. The larger
the task, the smaller this extra search (EFFORT, from public sizes only): 3,000, 1,500, 500 or 150 draws (long ones: 300, 300, 100 or 30) and 5, 3, 2 or 1 rounds.

ARM adam_metric. The same Adam, menu, tuning and rules, in the variables V of W = V S', S S' = P: the fixed metric of the row method (cadam.metric: diagonal of second moments and one direction,
from ALL the rows) is the identity there; rows S'x, gradient of the exact ridge lam V S'S. It answers "is it only the metric?". NOT CHARGED to this arm, neither in passes nor in seconds: the
statistics of the columns and the change of variables of the rows; said in each line ("metric_seconds"). The four more multiplications per coefficient and update are counted. No lazy update there;
the published draws are run with it too, but give no price of a random search.

VERSION 3 against version 2 (results of the opened suites before 25 December, evening): the Nesterov form (a second list of draws decides it: the published draws and the numbers of the wide ones
are those of version 2), the confirmation on twenty other seeds, the draws (d) and more rounds with all the rows in one batch (two searches of the size of version 2 gave 122 and 250 passes to
1e-6 on the same subsample), the two kinds of candidates searched apart, adam_metric, "held", a faster cadam.c. adam_one.json was chosen with version 2, among configurations without the Nesterov form.

VERSION 4 against version 3 (results of 25 and 26 December): wider axes. An independent search made for the audit before the freeze (6,000 to 950,000 runs per case on ten opened subsamples, evolution from its
own draws and from the choices of version 3) needed 6 % fewer reads than version 3 at 1e-3 (median; from 3 % more to 13 % fewer) with values outside its menu: eps above 0.1, averages over 9 to 16 passes,
beta1 above 0.98, other warm-ups. They are in the menu now, and the longer runs last six times the seconds of our method instead of five.

SHORTENED RUNS. In stage 1 a run goes no further than the passes at which its candidate can still enter the BEST ones (AROUND in stage 2) for some gap, in passes or
in seconds, given the seeds already run; the first candidates are the same as without this rule (test_adamstar.py, test_stops). A number missing in the tuning file can
therefore mean "out", not "never", except for the draws (b). A gap above 10 stops nothing: large first steps recover.

NUMPY LOOP. `adam` runs M configurations of one batch size at once on the same batches. M = 1 is the plain fast loop (`run`, interface of the harness, used for the
seconds in numpy). exact=True: the arithmetic of adam/bench/methods/adam.py, bit for bit; otherwise the bias corrections go into two scalars (end of Section 2 of
Adam's paper). half: with two classes the rows of W are opposite, only one is kept. --engine numpy tunes with it (grid and draws (b) only). It knows the Nesterov form, not the metric.

OUTPUT (README, Section 4; read by stats.py): <out>/<suite>/<method>[__partK].jsonl, one line per (problem, lam, choice {"target", "unit"}), written when the problem is
finished; the runs of a line stop at its gap. Tuning runs in short form: <method>[__partK].tuning.gz and, for the draws (b), <method>_random[__partK].tuning.gz."""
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
HERE = Path(__file__).resolve().parent
for _p in (ROOT / "adam/recognized", ROOT / "adam/tools", ROOT / "adam/bench", HERE):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))
import cadam               # noqa: E402
import core                # noqa: E402
import hostlabel           # noqa: E402

if not {"tau", "grow", "nest", "metric"} <= set(cadam.DEFAULT):
    raise ImportError("adam_star.py needs the version of cadam.c and cadam.py that has the keys tau (length of the average), grow (batch that doubles), nest (Nesterov form) and metric")

# ------------------------------------------------------------------ constants of the design
INF = float("inf")
VERSION = 4
ENGINE = "compiled"                        # of the tuning and of the reporting runs: cadam.py, or "numpy" (check)
PERM = "c"                                 # permutations of the compiled code; "numpy": those of core.batches (check)
DTYPES = ("float64", "float32")            # precisions that Adam may use for the seconds; stage 1 runs in float32
OF_OPTIMUM = {"bopt": (1e-4, 1e-6, 1e-10), "bopts": (1e-4, 1e-6, 1e-10)}       # gaps F - F* <= x F*, by suite (design, 3.F)
TARGETS = (1e-2, 1e-3, 1e-6, 1e-9)
UNITS = ("passes", "seconds")
BUDGET = 100                               # passes of a run; `cell` puts here the one of the suite
BUDGETS = {"promise": 200}                 # by suite (design, 3.B), as in suite.py and stats.py
STEPS = tuple(float(f"{x:.4g}") for x in np.geomspace(1e-4, 3.0, 13))
RATES = (0.5, 0.75, 0.9, 0.95, 0.98)
HORIZONS = (3, 10, 30, 60, 100)
SCHEDULES = (("const", 0), ("sqrt", 0)) + tuple(("exp", q) for q in RATES) + tuple((k, T) for k in ("cos", "lin") for T in HORIZONS)
BATCHES = (32, None, 512, 2048)            # None: the batch of the source (128 in suite A); each replaced by n if larger
SMALL_BATCH, SMALL = 8, 5000               # one more batch when n < SMALL
AVGS = ("none", "ema1")
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
DRAWS = 75
NEST_BATCHES = (8, 32, None)               # the grid is repeated with the Nesterov form at these batches (None: the batch of the source); EFFORT cuts them for the largest tasks
TUNED = ("adam_star", "adam_metric")       # the two arms with the whole tuning; adam_metric: the same Adam in the variables where the fixed metric of the row method is the identity
ABSENT = 0                                 # seeds of the seven that may miss the gap
TUNE, MORE, SEEDS = (0, 1), (2, 3, 4, 5, 6), tuple(range(10, 20))
CHECK, ENOUGH = tuple(range(20, 40)), 16   # seeds of `Tuner.confirm`, and arrivals wanted among them
CONFIRM_MORE = 4                           # rounds of `Tuner.confirm` for a gap where no candidate is confirmed: so many times EFFORT "confirm"
HELD_SEEDS, HELD_GAPS = (10, 11, 12), (1e-3, 1e-6)     # reporting runs with the figures of the held-out rows (suite.py): adam_default, and the choices for these gaps
BEST, AROUND, FACTOR = 20, 5, 1.5                 # stage 2: candidates kept; how many of them get neighbours; step ratio of these
EDGE_VALUES, FAR_ROUNDS = 3, 2             # more steps beyond an edge of the grid; rounds of neighbours for a gap that nobody reaches or nearly reaches
APART = 2.0                                # stage 2: the kind of candidates (`Tuner.kinds`) whose best one costs more than APART times the best one is left
FULL_ROUNDS = 4                            # rounds, in multiples of EFFORT "rounds", while the best candidate has all the rows in a batch and still improves (`Tuner.falling`)
BETA1S, BETA2S = (0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995), (0.0, 0.5, 0.7, 0.8, 0.9, 0.97, 0.99, 0.999, 0.9999, 0.99999)      # the axes of stage 2, with STEPS and the batches
EPSS, TAUS = (1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0), (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0)
WARMS, GROWS = (0.0, 0.1, 0.3, 1.0, 3.0), (0.0, 1.0, 2.0, 4.0)     # warm-up (passes); passes after which the batch doubles (0: never)
HOPELESS = 300.0                           # no stage 2 for a gap when the smallest gap of all the runs of stage 1 is more than HOPELESS times larger
NEAR = 30.0                                # "nearly reached": the best candidate comes within NEAR times the gap
LONG_MAX, LONG_TIMES = 3000, 6.0           # longer runs for the seconds: passes at most, and times the time of our method (the count asks for 5 times, measured again: stats.py, PATIENCE)
LONG_HORIZONS, LONG_STEPS = (300, 1000, 3000), (-2, -1, 0, 1, 2)      # their horizons; their steps: the best step times FACTOR^k
LONG_AROUND = 3                            # configurations that get these horizons and steps (at most EFFORT "around")
WIDE_LAW = (0.1, 0.1, 0.15, 0.25, 0.2, 0.2)    # probabilities of the schedules const, sqrt, inv, exp, cos, lin in these draws
EFFORT = ((0.15, {"wide": 3000, "rounds": 5, "hard": 10, "around": 5, "shaken": 12, "nest": 3, "confirm": 4, "full": 1000, "long": 300}),      # by `run_seconds`: draws from the wide laws (`wide_configs`), rounds of neighbours,
          (1.0, {"wide": 1500, "rounds": 3, "hard": 5, "around": 3, "shaken": 8, "nest": 3, "confirm": 3, "full": 500, "long": 300}),         # rounds for a gap nearly reached, configurations that get neighbours,
          (5.0, {"wide": 500, "rounds": 2, "hard": 3, "around": 2, "shaken": 4, "nest": 2, "confirm": 2, "full": 200, "long": 100}),          # and draws around each of them, all its numbers moved at once (`shaken`);
          (INF, {"wide": 150, "rounds": 1, "hard": 2, "around": 1, "shaken": 3, "nest": 1, "confirm": 1, "full": 50, "long": 30}))          # batches of NEST_BATCHES, from the last; rounds of `Tuner.confirm`; `full_configs`; long draws of `Tuner.longer`. The largest tasks: less search beyond the grid, to be said with the results
ESTIMATE = (350.0, (24000.0, 17000.0, 7500.0, 5500.0))     # core-seconds of `run`, one arm and one ridge: a constant, and per second of `run_seconds` at each level of EFFORT (see `estimate`)
SPARSE_OPENED = {"w8a": 579586, "rcv1": 1498952, "realsim": 3709083}     # nonzero numbers of the development sets kept sparse
SAMPLES = 16                               # samples of the averages per pass
CHUNK = 50000                               # numbers in the iterates of one group of configurations (stays in the cache)
GROUP_BYTES = 262144                        # rows copied at once
OPENED = ("mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4", "sensorless", "rcv1",
          "realsim", "mnist", "digits")     # development datasets of stage A, through core.load_problem
OUT = ROOT / "adam" / "results" / "recognized"
SUBREF = ROOT / "adam" / "dev2" / "recognized" / "subsamples_ref.json"      # reference values of `subsample`
SUBSAMPLES = tuple(f"{k}@{n}" for k, v in (("cc18_6", (500, 2000, 4000)), ("cc18_28", (500, 1000, 4000)), ("cc18_32", (500, 1000, 4000)), ("cc18_2074", (500, 1000, 4000)),
                   ("cc18_7592", (500, 1000, 2000, 4000)), ("cc18_14952", (500, 1000, 2000, 4000)), ("cc18_146195", (1000, 2000, 4000)), ("digits", (500, 1000)),
                   ("codrna", (2000,)), ("shuttle", (4000,)), ("ijcnn1", (2000,)), ("sensorless", (2000,)), ("protein", (1000,))) for n in v)      # thirty


def fine_grid(budget=100):
    """Design, Section 5: 0.05, 0.1, 0.15, 0.2, every quarter of a pass up to 8, every half pass up to 20, then every pass; beyond 100 passes every 1 %."""
    g = [0.05, 0.1, 0.15, 0.2] + [0.25 * i for i in range(1, 33)] + [8 + 0.5 * i for i in range(1, 25)] + list(range(21, min(int(budget), 100) + 1))
    while g[-1] < budget:
        g.append(min(int(budget), g[-1] + g[-1] // 100))
    return g


def targets_of(prob):
    """Relative gaps, decreasing: TARGETS and those asked by the source of the problem, if any (an absolute gap; for Benchopt's suite, multiples of the optimal
    value, OF_OPTIMUM); only those that the certificate of the reference value allows (core.Problem.set_reference)."""
    scale = prob.f0 - prob.fref
    more = [prob.abs_target / scale] if getattr(prob, "abs_target", None) else []
    more += [x * prob.fref / scale for x in OF_OPTIMUM.get(getattr(prob, "suite", None), ())]
    return sorted((t for t in set(TARGETS) | set(more) if core.CERT_FACTOR * prob.cert <= t * scale), reverse=True)


def config(lr, sched, a=0, b=128, avg="none", lazy=0, warm=0.0, beta1=BETA1, beta2=BETA2, eps=EPS, tau=1.0, grow=0.0, nest=0, metric=0):
    return {"lr": lr, "sched": sched, "a": a, "b": b, "avg": avg, "lazy": lazy, "warm": warm, "beta1": beta1, "beta2": beta2, "eps": eps, "tau": tau, "grow": grow,
            "nest": nest, "metric": metric}


# ------------------------------------------------------------------ engine
def steps_of(cfgs, t, upp, shift=0.0):
    """(len(t), M) array of the steps at the updates t (updates already made); (t + shift) / upp: the passes made."""
    out = np.zeros((len(t), len(cfgs)))
    p = (t + shift) / upp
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
    nesterov = any(c.get("nest") and c["beta1"] > 0 for c in cfgs)
    if any(c.get("metric") for c in cfgs) or nesterov and exact:
        raise ValueError("adam: the metric needs the compiled code; exact=True is the plain form of Adam")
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
    Q, t, rows, k, kept, b0, grow = np.zeros((K * M, b)), 0, 0, 0, 1.0, b, cfgs[0].get("grow", 0.0)
    while True:
        if grow:                                                                 # the batch doubles every `grow` passes
            b = int(min(n, b0 * 2 ** min(40, int(rows // n / grow + 1e-9))))
            upp = float(-(-n // b))
            every = max(1, int(round(upp / SAMPLES)))
        idx = draw.choice(n, b, replace=False, shuffle=False) if order == "iid" else draw.permutation(n)
        ts = np.arange(t, t + -(-len(idx) // b))
        lrs = np.tile(steps_of(cfgs, ts, upp, rows // n * upp - t if grow else 0.0), (1, K))[:, :, None]
        c1, c2 = (np.array([1.0 - x ** (int(s) + 1) for s in ts])[:, None, None] if isinstance(x, float)
                  else 1.0 - np.power(x[None], ts[:, None, None] + 1.0) for x in (b1, b2))
        if exact:
            ep = np.full((len(ts), 1, 1), eps)
        else:
            lrs, ep = lrs * np.sqrt(c2) / c1, eps * np.sqrt(c2)
        cg = np.zeros_like(lrs)
        if nesterov:                                                             # numerator cm m + (1 - beta1) g, cm = beta1 (1 - beta1^t) / (1 - beta1^(t+1)), t = this update
            B1, on = np.broadcast_to(b1, (K * M, 1)), np.tile([float(bool(c["nest"]) and c["beta1"] > 0) for c in cfgs], K)[:, None] > 0
            cm = np.where(on, B1 * c1 / (1.0 - np.power(B1[None], ts[:, None, None] + 2.0)), 1.0)
            lrs, cg = lrs * cm, np.where(on, (1.0 - B1) / cm, 0.0)
        par = (lrs, c1, c2, ep, cg) if M > 1 else [a[:, 0, 0].tolist() for a in (lrs, c1, c2, ep, cg)]
        keep = None
        for (Xb, yb), lr, q1, q2, e, wg in zip(blocks(X, y, idx, b), *par):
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
                np.exp(np.minimum(Q, 700.0, out=Q), out=Q)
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
                if nesterov:                                                     # wg, lr: the weight of m is taken out
                    G1 *= wg
                    G1 += m1
                np.divide(G1 if nesterov else m1, T1, out=T1)
                T1 *= lr
            W1 -= T1
            if lazy:
                for a, a1 in ((W, W1), (m, m1), (v, v1)):
                    a.ravel()[flat] = a1.ravel()
            t += 1
            rows += nb
            if t % every == 0 and avgs != ("none",):
                w = min(1.0, every / upp / cfgs[0].get("tau", 1.0))              # time constant of tau passes; bias correction as for m and v
                kept *= 1.0 - w
                for a, name in zip(A, avgs):
                    if name != "none":
                        np.subtract(W, a, out=T)
                        T *= w / (1.0 - kept)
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
            nesterov = any(c.get("nest") and c["beta1"] > 0 for c in cfgs)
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


def reach_ahead(cfgs, t, p, upp, budget=100):
    """Bound of the distance (largest coordinate) that each configuration can still cover after t updates = p passes (whole number)."""
    out = np.full(len(cfgs), INF)
    starts = np.arange(p, budget) * upp                                          # the steps decrease: upp times the step at the start of a pass
    tot = upp * steps_of([dict(c, warm=0.0) for c in cfgs], starts, upp).sum(axis=0)
    for j, c in enumerate(cfgs):
        r = c["beta1"] ** 2 / c["beta2"] if c["beta2"] else INF
        if r < 1:
            out[j] = tot[j] * (1 - c["beta1"]) / np.sqrt((1 - c["beta2"]) * (1 - r)) / (1 - c["beta1"] ** (t + 1))
    return out


# ------------------------------------------------------------------ tuning
GG = {}                                     # problem, targets, seconds per pass, best scores: shared with the workers by fork


def floats(h):
    """Nested lists of passes with null for "not reached" -> array with infinities."""
    return np.array([[[[INF if x is None else x for x in s] for s in o] for o in c] for c in h], dtype=float)


def needed(k):
    """Arrivals wanted among k seeds: 6 of the ten reporting seeds (rule of the report), ENOUGH of the twenty of the confirmation, all the seeds of stages 1 and 2 but ABSENT of
    them when there are seven."""
    return 6 if k == len(SEEDS) else ENOUGH if k == len(CHECK) else k - (ABSENT if k > 2 else 0)


def score_of(h):
    """Median over the seeds (axis 2) of the passes; infinite if fewer than `needed` arrive. More arrivals later do not change the median."""
    k = h.shape[2]
    return np.where(np.isfinite(h).sum(axis=2) >= needed(k), np.median(h, axis=2), INF)


def most_of(k):
    """Passes allowed for the choice k = (target number, unit): the longer runs serve the seconds only."""
    return BUDGET if k[1] == "passes" else INF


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
    cost = np.array([1.0, pace(GG["spp"], cfgs[0], n)["float64"][0]])[:, None, None, None]     # of a pass, in the two units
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


def last_pass(c, upp, budget):
    """Passes after which an exponential schedule can no longer move a coordinate by 1e-10 (bound of `reach_ahead`), and ten more for the average."""
    r = c["beta1"] ** 2 / c["beta2"] if c["beta2"] else INF
    if c["sched"] != "exp" or r >= 1:
        return budget
    far = c["lr"] * upp / (1 - c["a"] ** (1.0 / upp)) / upp * (1 - c["beta1"]) / np.sqrt((1 - c["beta2"]) * (1 - r))
    return min(budget, int(np.ceil(np.log(1e-10 / max(far, 1e-10)) / np.log(c["a"]))) + 10 * max(1, int(np.ceil(c.get("tau", 1.0)))))


def sweep_compiled(job):
    """`sweep` with the compiled code: the seeds of a configuration run one after the other, each no further than the passes that can still matter."""
    prob, tg, size = GG["prob"], np.array(GG["targets"]), job["size"]             # size 0: no run is shortened (studies)
    nt, S, before = len(tg), len(job["seeds"]), floats(job["prev"]) if job["prev"] else None
    out_h, out_l = [], []
    for x, c in enumerate(job["cfgs"]):
        P = pace(GG["spp"], c, prob.n)
        prev = before[x] if before is not None else np.zeros((2, 0, nt))
        k0 = prev.shape[1]
        k = k0 + S
        need, half = needed(k), k // 2 + 1        # arrivals wanted; values above the bound that put the median above it
        h, low = np.concatenate([prev, np.full((2, S, nt), INF)], axis=1), np.full((2, S), INF)
        aim = np.array([job["aims"] is None or t in job["aims"][x] for t in range(nt)])
        full = last_pass(c, float(-(-prob.n // min(c["b"], prob.n))), job["budget"])

        def go(s, lim):
            """Seed number s, up to the largest of the limits `lim` (passes, one per iterate and gap; 0: not wanted)."""
            want, stop = lim > 0, float(lim.max()) * (1 + 1e-9)
            g = [p for p in fine_grid(job["budget"]) if p <= stop] or [0.05]
            r = cadam.run_full(prob, dict(c, avg="ema1"), job["seeds"][s], None, [float(t) for t, w in zip(tg, want.any(axis=0)) if w], dtype=job["dtype"], perm=PERM,
                               grid=g, screen=job["dtype"] == "float32")
            Z = np.array([p[:4] for p in r["points"]])
            for o in range(2):
                q = np.where(np.isfinite(Z[:, 2 + o]), Z[:, 2 + o], INF)
                low[o, s] = min(low[o, s], q.min())
                for t in range(nt):
                    j = np.flatnonzero(q <= tg[t])
                    if len(j):
                        h[o, k0 + s, t] = Z[j[0], 0]

        def bounds():
            """Passes above which a score is out in both units."""
            B = np.frombuffer(GG["best"].get_obj()).reshape(2, nt, BEST)[:, :, size - 1].copy()
            return np.maximum(B[0], to_passes(P, B[1])) if size else np.full(nt, INF)
        cut, misses = {}, np.zeros((2, nt), dtype=int)                           # seeds stopped before the end; seeds that missed a gap with the whole budget
        if c["b"] >= prob.n:                                                     # all the rows in a batch: every seed gives the same run, one is made
            go(0, np.tile(np.where(aim, np.minimum(bounds(), full), 0.0), (2, 1)))
            h[:], low[:] = h.min(axis=1, keepdims=True), low[:, :1]
        for s in range(S if c["b"] < prob.n else 0):
            bound, done = bounds(), h[:, :k0 + s]
            if k == 2:                                                           # the median of two is their mean
                lim = np.where(np.isinf(done).any(axis=1), 0.0, 2 * bound - (np.where(np.isfinite(done[:, 0]), done[:, 0], 0.0) if s else 0.0))
            else:
                lim = np.where(((done > bound).sum(axis=1) >= half) | (misses > (k - need) + 1) & (size > 0), 0.0, bound)
            lim = np.where(aim & (lim > 0), np.minimum(lim, full), 0.0)
            if not (lim > 0).any():
                break
            cut[s] = lim.max() < full
            go(s, lim)
            if not cut[s]:
                misses += np.isinf(h[:, k0 + s])
        else:
            for s in [s for s in cut if cut[s] and k > 2]:                       # not out, but too few seeds have arrived so far: do the others arrive later?
                todo = aim & ((h > bounds()).sum(axis=1) < half) & (np.isfinite(h).sum(axis=1) < need) & np.isinf(h[:, k0 + s])
                if todo.any():
                    go(s, np.where(todo, float(full), 0.0))
        if len(cut) and len(cut) < S and k > 2:                                  # seeds not run because it is out: they count as misses; smallest gap: the median of the others
            low[:, len(cut):] = np.median(low[:, :len(cut)], axis=1)[:, None]
        score = np.where(aim, score_of(h[None])[0], INF)
        with GG["best"].get_lock():
            insert(np.frombuffer(GG["best"].get_obj()).reshape(2, nt, BEST), np.stack([score.T, to_seconds(P, score.T)]))
        out_h.append(h[:, k0:])
        out_l.append(low)
    return {"key": job["key"], "hits": [[[[float(f"{x:.6g}") if x < INF else None for x in s] for s in o] for o in c] for c in out_h],
            "low": [[[float(f"{x:.3g}") if x < INF else 1e300 for x in o] for o in c] for c in out_l]}


def groups(prob, cfgs, ids):
    """Compiled code: a few configurations per task of the pool, in a random order. numpy: cuts the configurations into groups that run together: same batch and version, neighbouring horizons, iterates that stay in the cache."""
    K = 1 if prob.K == 2 else prob.K
    if ENGINE == "compiled":
        size, ids = int(np.clip(3e6 // (K * prob.n * min(prob.d, 100)), 1, 8)), sorted(ids)
        ids = [ids[i] for i in np.random.default_rng(len(ids)).permutation(len(ids))]
        return [ids[s:s + size] for s in range(0, len(ids), size)]
    size = int(np.clip(CHUNK // (K * prob.d), 2, 64))
    out, by = [], {}
    for i in sorted(ids, key=lambda i: (cfgs[i]["a"] if cfgs[i]["sched"] in ("cos", "lin") else BUDGET + 1, cfgs[i]["sched"], cfgs[i]["a"])):
        by.setdefault((cfgs[i]["b"], cfgs[i]["lazy"], cfgs[i]["beta1"] == BETA1, cfgs[i]["tau"], cfgs[i]["grow"]), []).append(i)
    for v in by.values():
        g = max(size, 8) if cfgs[v[0]]["lazy"] else size
        out += [v[s:s + g] for s in range(0, len(v), g)]
    return sorted(out, key=lambda v: (cfgs[v[0]]["b"], -len(v)))                 # the long groups (small batches) first


def batches_of(prob):
    return sorted({min(b or prob.b, prob.n) for b in BATCHES + ((SMALL_BATCH,) if prob.n < SMALL else ())})


def grid_configs(prob):
    """Stage 1: 13 steps, 17 schedules, the batches; sparse data: both versions of the update. Then the same with the Nesterov form at the batches NEST_BATCHES (EFFORT: "nest")."""
    grid = [config(lr, s, a, b, lazy=z) for b in batches_of(prob) for z in ((0, 1) if prob.sparse else (0,)) for s, a in SCHEDULES for lr in STEPS]
    some = {min(b or prob.b, prob.n) for b in NEST_BATCHES[len(NEST_BATCHES) - effort_of(prob)["nest"]:]}
    return grid + [dict(c, nest=1) for c in grid if c["b"] in some]


def effort_of(prob):
    return effort(prob.n, prob.d, prob.K, prob._X.nnz if prob.sparse else None)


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


def least_of(prob):
    return least_batch(prob.n, prob.d, prob.K, prob._X.nnz if prob.sparse else None)


def wide_configs(prob, count, longest=0, name=None):
    """`count` draws from laws wider than the published ones, chosen on opened data because the best configurations for small gaps lie outside the grid (small beta2,
    large eps, all the rows in one batch): lr LU(1e-4,3), beta1 0 (one draw in ten) or 1 - LU(0.004,0.6), beta2 1 - LU(3e-5,1), eps LU(1e-10,1), batch uniform in
    {2, 4, ..., 8192, n}, schedule by WIDE_LAW, 1/(1 + p/t0) (t0 LU(0.1,30)), exponential (1 - q LU(0.02,0.8)), cosine, linear (horizon LU(1,200)),
    average over one of the lengths TAUS, Nesterov form with probability 1/2, a warm-up LU(0.05,5) with probability 0.3, a batch that doubles every 1, 2 or 4 passes with probability 0.15. A
    different list for each problem.
    longest: long horizons instead, LU(100, longest), and 1 - q in LU(2/longest, 0.1)."""
    r, out = np.random.default_rng([20261226, zlib.crc32((name or prob.name).encode()), int(longest > 0)]), []
    lu = lambda a, b: num(np.exp(r.uniform(np.log(a), np.log(b))))  # noqa: E731
    low = least_of(prob) if hasattr(prob, "d") else 1
    nest = np.random.default_rng([20261228, zlib.crc32((name or prob.name).encode()), int(longest > 0)]).integers(0, 2, count)
    more = np.random.default_rng([20261229, zlib.crc32((name or prob.name).encode()), int(longest > 0)]).random((count, 4))
    for i in range(count):
        kind, j = ("const", "sqrt", "inv", "exp", "cos", "lin")[r.choice(6, p=WIDE_LAW)], int(r.integers(1, 15))
        if longest:
            a = round(1 - lu(2 / longest, 0.1), 7) if kind == "exp" else int(round(lu(100, max(101, longest)))) if kind in ("cos", "lin") else lu(1, 300) if kind == "inv" else 0
        else:
            a = num(1 - lu(0.02, 0.8)) if kind == "exp" else int(round(lu(1, 200))) if kind in ("cos", "lin") else lu(0.1, 30) if kind == "inv" else 0
        out.append(config(lu(1e-4, 3), kind, a, prob.n if j == 14 else min(prob.n, max(low, 2 ** j)), beta1=0.0 if r.random() < 0.1 else num(1 - lu(0.004, 0.6)),
                          beta2=round(1 - lu(3e-5, 1), 6), eps=lu(1e-10, 1.0), tau=float(r.choice(TAUS)), lazy=int(r.integers(2)) if prob.sparse else 0))
        out[-1]["nest"] = int(nest[i]) if out[-1]["beta1"] else 0
        out[-1]["warm"] = num(0.05 * 100 ** more[i, 1]) if more[i, 0] < 0.3 else 0.0
        out[-1]["grow"] = GROWS[1 + int(3 * more[i, 3])] if more[i, 2] < 0.15 and out[-1]["b"] < prob.n and not out[-1]["lazy"] else 0.0
    return out


def full_configs(prob, count, longest=0):
    """`count` more draws of these laws with all the rows in one batch, steps LU(0.01,3): the small gaps are reached there, and every seed gives the same run, so one run tells."""
    return [dict(c, b=prob.n, lazy=0, grow=0.0, lr=num(0.01 * (c["lr"] / 1e-4) ** (np.log(300) / np.log(30000)))) for c in wide_configs(prob, count, longest, prob.name + ":full")]


def seconds_per_pass(prob, cfgs, more=(1, 4, 16, 64, 256, 1024, 8192), metric=0):
    """{"batch:lazy": {precision: [seconds of one pass of the single run (evaluations excluded), seconds of preparation]}}, one process, for the batches of `cfgs`, `more` and n.
    numpy: best of three timings of at least 0.1 s."""
    out = {}
    if ENGINE == "compiled":
        for b, z in sorted({(min(b, prob.n), z) for z in {c["lazy"] for c in cfgs} for b in {c["b"] for c in cfgs} | {b for b in more if b >= least_of(prob)} | {prob.n}}):
            out[f"{b}:{z}"] = {t: compiled_pass(prob, b, z, t, metric) for t in DTYPES}
        return out
    for b, z in sorted({(c["b"], c["lazy"]) for c in cfgs}):
        c, best = config(1e-3, "const", b=b, lazy=z), INF
        for _ in range(3):
            t0, p = time.perf_counter(), 0
            for p, _ in enumerate(adam(prob, [c], 0, b, [prob.n * i for i in range(1, 101)]), 1):
                if time.perf_counter() - t0 > 0.1:
                    break
            best = min(best, (time.perf_counter() - t0) / p)
        out[f"{b}:{z}"] = {"float64": [best, 0.0]}
    return out


def pace(spp, c, n):
    """{precision: (seconds per pass, seconds of preparation)} of a configuration, from the measured ones: linear in the number of updates of a pass between two measured
    batches (a pass is a fixed number of products with rows, and ceil(n/b) updates); a growing batch: mean of its first four stages (used in the tuning only)."""
    if c.get("grow"):
        v = [pace(spp, dict(c, b=min(n, c["b"] * 2 ** j), grow=0), n) for j in range(4)]
        return {t: tuple(np.mean([q[t] for q in v], axis=0)) for t in v[0]}
    k = f"{c['b']}:{c['lazy']}"
    if k in spp:
        return {t: tuple(v) for t, v in spp[k].items()}
    known = sorted((-(-n // int(q.split(":")[0])), q) for q in spp if q.endswith(f":{c['lazy']}"))
    x = [q[0] for q in known]
    return {t: (float(np.interp(-(-n // c["b"]), x, [spp[q[1]][t][0] for q in known])), spp[known[0][1]][t][1]) for t in spp[known[0][1]]}


def to_seconds(P, passes):
    """Seconds of `passes` passes with the precision that is the faster one for them (P: `pace`)."""
    return np.min([s * passes + z for s, z in P.values()], axis=0)


def to_passes(P, seconds):
    """The passes that fit in `seconds`."""
    return np.max([(seconds - z) / s for s, z in P.values()], axis=0)


def compiled_pass(prob, b, lazy, dtype, metric=0, seconds=0.02):
    """(seconds per pass, first pass and preparation excluded: median of three runs; seconds of the conversion of the data)."""
    def one(seed, m):
        r = cadam.run_full(prob, dict(b=b, lazy=lazy, metric=metric), seed, m, (), grid=[1, m], dtype=dtype, timed=True)
        return (r["points"][-1][1] - r["points"][0][1]) / (m - 1), r["setup"]
    m = int(min(500, max(3, seconds / one(0, 3)[0])))
    v = [one(s, m) for s in range(3)]
    return [float(f"{np.median([x[0] for x in v]):.4g}"), float(f"{v[0][1]:.4g}")]


def num(x):
    return float(f"{x:.4g}")


def neighbours(c, n):
    """The configurations next to c, one thing changed at a time (the step follows the batch): what a user tries around a good one."""
    lr, b, out = c["lr"], c["b"], []

    def put(**k):
        out.append(dict(c, **k))
        if not out[-1]["beta1"]:                                                 # without momentum the two forms are the same
            out[-1]["nest"] = 0
    if c["beta1"]:
        put(nest=1 - c["nest"])
    for f in (1.5, 1 / 1.5, 1.22, 1 / 1.22):
        put(lr=num(lr * f))
    put(warm=0.0 if c["warm"] else WARMS[-2])
    for key, values in (("beta1", BETA1S), ("beta2", BETA2S), ("eps", EPSS), ("tau", TAUS), ("warm", WARMS[1:])):
        below, above = [v for v in values if v < c[key] * (1 - 1e-9)], [v for v in values if v > c[key] * (1 + 1e-9)]
        for v in below[-1:] + above[:1]:
            put(**{key: v})
    for x, f in ((b // 2, 0.71), (b // 2, 1.0), (2 * b, 1.0), (2 * b, 1.41)):
        if 1 <= x and b < n or x < b:
            put(b=max(1, min(x, n)), lr=num(lr * f))
    if c["sched"] == "exp":
        for f in (1.5, 1 / 1.5):
            put(a=round(1 - min(0.95, (1 - c["a"]) * f), 7))
    elif c["sched"] == "inv":
        for f in (1.5, 1 / 1.5):
            put(a=num(c["a"] * f))
    elif c["sched"] in ("cos", "lin"):
        put(sched="lin" if c["sched"] == "cos" else "cos")
        for T in sorted({max(1, int(round(c["a"] * 1.4))), max(1, int(c["a"] / 1.4))} - {c["a"]}):
            put(a=T)
    if not c["lazy"] and b < n:
        for g in sorted(set(GROWS) - {c["grow"]}):
            put(grow=g)
    return out


def shaken(c, n, r, count):
    """`count` configurations around c, everything numeric moved at once (logarithmic normal factors)."""
    out = []
    for _ in range(count):
        z = r.standard_normal(6)
        b = max(1, min(n, int(c["b"] * 2.0 ** int(r.integers(-1, 2)))))
        v = dict(c, lr=num(c["lr"] * np.exp(0.4 * z[0]) * (b / c["b"]) ** 0.5), b=b, beta1=float(np.clip(num(1 - (1 - c["beta1"]) * np.exp(0.5 * z[1])), 0.0, 0.998)),
                 beta2=float(np.clip(num(1 - (1 - c["beta2"]) * np.exp(0.7 * z[2])), 0.0, 0.99999)), eps=min(1.0, num(c["eps"] * np.exp(1.5 * z[3]))),
                 tau=float(min(TAUS[-1], max(TAUS[0], c["tau"] * 2.0 ** int(r.integers(-1, 2))))))
        if c["sched"] == "exp":
            v["a"] = round(1 - min(0.95, (1 - c["a"]) * np.exp(0.3 * z[4])), 7)
        elif c["sched"] == "inv":
            v["a"] = num(c["a"] * np.exp(0.3 * z[4]))
        elif c["sched"] in ("cos", "lin"):
            v["a"] = max(1, int(round(c["a"] * np.exp(0.3 * z[4]))))
        v["nest"] = v["nest"] if v["beta1"] else 0
        if c["warm"] or r.random() < 0.2:
            v["warm"] = num(min(10.0, max(0.02, (c["warm"] or 0.5) * np.exp((0.5 if c["warm"] else 1.0) * z[5]))))
        out.append(v)
    return out


def in_metric(c):
    """The same configuration for the arm adam_metric (exact Adam only: no lazy update there)."""
    return dict(c, metric=1, lazy=0)


def distinct(L):
    """A ranking where a candidate appears once, at its best place."""
    seen, out = set(), []
    for x in sorted(L):
        if (x[4], x[5]) not in seen:
            seen.add((x[4], x[5]))
            out.append(x)
    return out


def beyond(c):
    """More steps beyond an edge of the grid of stage 1."""
    r = STEPS[1] / STEPS[0]
    r = r if c["lr"] >= STEPS[-1] else 1 / r if c["lr"] <= STEPS[0] else None
    return [dict(c, lr=num(c["lr"] * r ** k)) for k in range(1, EDGE_VALUES + 1)] if r else []


class Tuner:
    """The stages of the choice. `cfgs` grows (neighbours, edges, long runs); `rec`[i] = {"hits", "low"} of configuration i, seeds in the order run."""

    def __init__(self, prob, cfgs, targets, spp, pool, work, tag):
        self.prob, self.cfgs, self.targets, self.spp, self.pool, self.work, self.tag = prob, cfgs, targets, spp, pool, work, tag
        self.rec, self.moved, self.whole, self.best, self.paces = {}, 0, (0, 0), {}, {}
        self.effort, self.low = effort_of(prob), least_of(prob)
        self.index = {json.dumps(c): i for i, c in enumerate(cfgs)}

    def add(self, c):
        k = json.dumps(c)
        if k not in self.index:
            self.index[k] = len(self.cfgs)
            self.cfgs.append(c)
        return self.index[k]

    def pace(self, i):
        if i not in self.paces:
            self.paces[i] = {t: (float(s), float(z)) for t, (s, z) in pace(self.spp, self.cfgs[i], self.prob.n).items()}
        return self.paces[i]

    def cost(self, i, u, passes):
        """`passes` (a number) in the unit u."""
        return passes if u == "passes" else min(s * passes + z for s, z in self.pace(i).values())

    def run(self, ids, seeds, aims, size, budget=None, fresh=True, record=None, dtype="float32"):
        """Runs the configurations `ids` (aims: {i: set of targets} or None) on `seeds`; fresh: the list of the best scores starts empty. budget: passes, or {i: passes} (one pool for all)."""
        budget, by = budget or BUDGET, {}
        for i in ids:
            by.setdefault(budget[i] if isinstance(budget, dict) else budget, []).append(i)
        record = self.rec if record is None else record
        B = np.frombuffer(GG["best"].get_obj()).reshape(2, len(self.targets), BEST)
        if fresh:
            B[:] = INF
        jobs, old = [], []
        for P, g in ((P, g) for P in sorted(by) for g in groups(self.prob, self.cfgs, by[P])):
            j = {"cfgs": [self.cfgs[i] for i in g], "seeds": list(seeds), "size": size, "budget": P,
                 "prev": [record[i]["hits"] for i in g] if all(i in record for i in g) else None, "aims": aims and [sorted(aims[i]) for i in g],
                 "dtype": dtype}
            j["key"] = f"{self.tag}/" + "%08x" % zlib.crc32(json.dumps([j, VERSION, ENGINE, PERM, self.targets, AVGS]).encode())
            (old if j["key"] in self.work.done else jobs).append((j, g))
        ids_of, res = {j["key"]: g for j, g in jobs + old}, [self.work.done[j["key"]] for j, _ in old]
        for (j, g), r in zip(old, res):                                          # best scores of the groups finished before a restart
            h = floats(r["hits"])
            m = score_of(np.concatenate([floats(j["prev"]), h], axis=2) if j["prev"] else h)
            m = np.stack([m, np.stack([to_seconds(self.pace(i), x) for i, x in zip(g, m)])])
            m = np.where(np.isfinite(m), m, INF).transpose(0, 3, 1, 2).reshape(2, len(self.targets), -1)
            insert(B, m)
        for r in self.pool([j for j, _ in jobs]):
            self.work.add(r)
            res.append(r)
        self.work.flush()
        for r in res:
            for i, h, l in zip(ids_of[r["key"]], r["hits"], r["low"]):
                was = record.get(i, {"hits": [[] for _ in AVGS], "low": [[] for _ in AVGS]})
                record[i] = {"hits": [a + b for a, b in zip(was["hits"], h)], "low": [a + b for a, b in zip(was["low"], l)]}

    def rank(self, t, u, seeds, record=None, most=INF):
        """[(score (`score_of`) in unit u, -seeds that arrive, mean cost of these, median of the smallest gaps, configuration, average)] from the best, among the
        configurations run on `seeds` seeds or more; an arrival after `most` passes is a miss. Plain Python: numpy on lists of seven numbers takes twenty times longer, and the other processes wait."""
        out, n, middle = [], self.prob.n, lambda v: (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2      # median of a sorted list
        for i, r in (self.rec if record is None else record).items():
            for o, (H, low) in enumerate(zip(r["hits"], r["low"])):
                if len(H) >= seeds:
                    h = sorted([INF if s[t] is None or s[t] > most else s[t] for s in H])
                    if self.cfgs[i]["b"] >= n:                                   # every seed gives the same run; some were cut earlier than others
                        h = h[:1] * len(h)
                    k = sum([x < INF for x in h])
                    m = middle(h) if k >= needed(len(h)) else INF
                    out.append((self.cost(i, u, m) if m < INF else INF, -k, sum(h[:k]) / k if k else INF, middle(sorted(low)), i, o))
        return sorted(out)

    def falling(self, k, L):
        """More rounds than the others for the cell k when its best candidate has all the rows in a batch (one run instead of seven): while two rounds lower its cost by 1 % or more."""
        if L[0][0] == INF or self.cfgs[L[0][4]]["b"] < self.prob.n:
            return False
        v = self.best.setdefault(k, [])
        v.append(L[0][0])
        return len(v) < 3 or v[-1] <= 0.99 * v[-3]

    def kinds(self, L, size):
        """The first `size` candidates of a ranking that have all the rows in one batch, and the first `size` other ones: two lists (or one), searched apart. One run tells for the first kind, so many
        of them are tried; at a gap that nobody reaches yet they would hide the small batches, which arrive after some rounds (cc18_14952 at 1e-6: 91 passes with batches of two rows)."""
        full = [self.cfgs[x[4]]["b"] >= self.prob.n for x in L]
        return [v for v in ([x for x, f in zip(L, full) if f == kind][:size] for kind in (False, True)) if v]

    def rounds(self, t, L, least):
        """Rounds of neighbours for the list L of one kind at the gap number t; least: the best score of both kinds."""
        e, near = self.effort, L[0][3] <= NEAR * self.targets[t]
        if least == INF:
            return e["hard"] if near else FAR_ROUNDS
        return e["rounds"] if L[0][0] <= APART * least or L[0][0] == INF and near else 0

    def tune(self):
        """{(target number, unit): the ranking after stage 2} (design, Section 4, points 1 and 2)."""
        both, final, keys = len(TUNE) + len(MORE), {}, [(t, u) for t in range(len(self.targets)) for u in UNITS]
        whole = list(range(*self.whole))                                         # the published draws are never shortened: they give the price of a random search
        self.run(whole, TUNE, None, 0, dtype="float32")
        self.run([i for i in range(len(self.cfgs)) if i not in self.rec], TUNE, None, BEST, fresh=False, dtype="float32")
        lowest = min(min(o) for r in self.rec.values() for o in r["low"])
        tried = [k for k in keys if lowest <= HOPELESS * self.targets[k[0]]]
        first, aims = {k: sorted(x for v in self.kinds(self.rank(*k, 2), BEST) for x in v) for k in keys}, {}
        for k in tried:
            for x in first[k]:
                aims.setdefault(x[4], set()).add(k[0])
        self.run(sorted(aims), MORE, aims, AROUND)
        e = self.effort
        for r in range(max(e["hard"], FULL_ROUNDS * e["rounds"])):                # neighbours of the first ones, again and again while something new appears
            near = {}
            for t, u in tried:
                two = self.kinds(self.rank(t, u, both if r else 2), e["around"])
                least, some = min(L[0][0] for L in two), []
                for L in two:
                    most = self.rounds(t, L, least)
                    if r < most or most and self.falling((t, u), L):
                        some += enumerate(L)
                for j, x in some:
                    c = self.cfgs[x[4]]
                    r0 = np.random.default_rng([20261227, zlib.crc32(json.dumps(c).encode()), r])
                    for v in neighbours(c, self.prob.n) + shaken(c, self.prob.n, r0, e["shaken"]) + (beyond(c) if j == 0 else []):
                        if v["b"] < self.low:
                            continue
                        i = self.add(v)
                        if len(self.rec.get(i, {"hits": [[]]})["hits"][0]) < both:
                            near.setdefault(i, set()).add(t)
            if not near:
                break
            old = {i: v for i, v in near.items() if i in self.rec}
            self.run(sorted(old), MORE, old, AROUND, fresh=False)
            new = {i: v for i, v in near.items() if i not in old}
            self.run(sorted(new), TUNE + MORE, new, AROUND, fresh=False)
            self.moved = r + 1
        for k in keys:
            final[k] = self.rank(*k, both) if k in tried else first[k]
        return final

    def longer(self, final, ours, passes=0):
        """Point 4, for the seconds: every configuration may use LONG_TIMES times the seconds `ours` of our method to 1e-6, at least 100 and at most LONG_MAX passes. For each gap
        down to 1e-6 the BEST ones go on; added: long horizons around the first LONG_AROUND, EFFORT "long" draws of the wide laws with horizons up to the limit, then the
        rounds of neighbours of stage 2. A candidate found here that arrives within 100 passes is also offered for the reads. Updates `final`; returns {configuration: its limit in passes} and the targets whose limit was cut at LONG_MAX without an arrival.
        ours missing (tests): the limit is the time of `passes` passes with all the rows in one batch."""
        limits, undecided, both, rec = {}, [], len(TUNE) + len(MORE), {}
        ours = ours or float(to_seconds(pace(self.spp, dict(self.cfgs[0], b=self.prob.n, lazy=0, grow=0.0), self.prob.n), passes)) / LONG_TIMES
        wanted = lambda i: float(to_passes(self.pace(i), LONG_TIMES * ours))  # noqa: E731
        limit = lambda i: int(np.ceil(min(LONG_MAX, max(BUDGET, wanted(i)))))  # noqa: E731
        nt = [t for t, x in enumerate(self.targets) if x >= 1e-6 * (1 - 1e-9)]
        most = max((wanted(x[4]) for t in nt for x in final[(t, "seconds")][:BEST]), default=0)
        if most <= BUDGET:
            return limits, undecided
        B = np.frombuffer(GG["best"].get_obj()).reshape(2, len(self.targets), BEST)
        B[:] = INF

        def go(aims, seeds):
            limits.update({i: limit(i) for i in aims if i not in limits})
            self.run(sorted(aims), seeds, aims, AROUND, limits, fresh=False, record=rec)
        aims = {}
        for t in nt:
            L = final[(t, "seconds")]
            B[1, t, :AROUND] = np.sort([x[0] for x in L[:AROUND]] + [INF] * AROUND)[:AROUND]      # what is known within 100 passes
            for x in sum(self.kinds(L, BEST), []):
                aims.setdefault(x[4], set()).add(t)
            for x in sum(self.kinds(L, min(LONG_AROUND, self.effort["around"])), []):
                c = self.cfgs[x[4]]
                for k in LONG_STEPS:
                    for kind in ("cos", "lin"):
                        for T in LONG_HORIZONS:
                            aims.setdefault(self.add(dict(c, lr=num(c["lr"] * FACTOR ** k), sched=kind, a=T)), set()).add(t)
        for c in wide_configs(self.prob, self.effort["long"], min(LONG_MAX, most)) + full_configs(self.prob, self.effort["full"] // 4, min(LONG_MAX, most)):
            aims[self.add(in_metric(c) if self.cfgs[0]["metric"] else c)] = set(nt)
        go(aims, TUNE)
        for r in range(FULL_ROUNDS * self.effort["rounds"] + 1):                                # round 0: more seeds for the first ones
            near = {}
            for t in nt:
                two = self.kinds(self.rank(t, "seconds", both if r > 1 else 2, rec), self.effort["around"])
                least = min((L[0][0] for L in two), default=INF)
                for x in sum((L for L in two if r <= (self.rounds(t, L, least) if least < INF else self.effort["rounds"]) or L[0][0] <= APART * least and self.falling((t, "long"), L)), []):
                    for i in [x[4]] + ([self.add(v) for v in neighbours(self.cfgs[x[4]], self.prob.n) if v["b"] >= self.low] if r else []):
                        if len(rec.get(i, {"hits": [[]]})["hits"][0]) < both:
                            near.setdefault(i, set()).add(t)
            old = {i: v for i, v in near.items() if i in rec}
            go(old, MORE)
            go({i: v for i, v in near.items() if i not in old}, TUNE + MORE)
        for t in nt:
            final[(t, "seconds")] = distinct(final[(t, "seconds")] + self.rank(t, "seconds", both, rec))
            final[(t, "passes")] = distinct(final[(t, "passes")] + [x for x in self.rank(t, "passes", both, rec) if x[0] <= BUDGET])
            if final[(t, "seconds")][0][0] == INF and most > LONG_MAX:
                undecided.append(t)
        return limits, undecided

    def again(self, aims, limits, seeds, rec):
        """Runs the configurations aims = {i: numbers of the gaps} on `seeds`, anew, none shortened, into `rec`."""
        self.run(sorted(aims), seeds, aims, 0, {i: limits.get(i, BUDGET) for i in aims}, record=rec)

    def confirm(self, final, limits):
        """The first of thousands of candidates owes part of its place to its seeds (near the smallest gap that a configuration can reach, seven arrivals out of seven are often luck:
        one such choice arrived with 57 seeds of 100). The AROUND first ones of every gap and unit are ranked on twenty other seeds (CHECK), ENOUGH arrivals wanted; then the next AROUND
        ones, as long as the first of them did better on the seven seeds than the best confirmed one: at most EFFORT "confirm" times, CONFIRM_MORE times as often while none is
        confirmed. A candidate counts for both units and for every gap that it reaches: those found for the tighter gaps compete for the larger ones. The choice is the best confirmed one (none: the one with most arrivals). Returns the number of choices that change."""
        seeds, first = CHECK, {k: L[0][4:6] for k, L in final.items()}
        rest, aims, rec, sure = {k: [x for x in L if x[0] < INF] for k, L in final.items()}, {}, {}, {}
        for (t, _), L in rest.items():
            for x in L:
                aims.setdefault(x[4], set()).add(t)
        for r in range(CONFIRM_MORE * self.effort["confirm"]):
            todo = set()
            for k in rest:
                rest[k] = [x for x in rest[k] if x[4] not in rec]
                best = sure[k][0][0] if sure.get(k) else INF
                if rest[k] and rest[k][0][0] < best and (r < self.effort["confirm"] or best == INF):
                    todo |= {x[4] for x in rest[k][:AROUND]}
            if not todo:
                break
            self.again({i: aims[i] for i in todo}, limits, seeds, rec)
            sure = {k: [x for x in self.rank(*k, len(seeds), rec, most_of(k)) if k[0] in aims[x[4]]] for k in final}
        for k, L in final.items():
            if L[0][0] < INF:
                done = {x[4] for x in sure[k]}
                final[k] = sure[k] + [x for x in L if x[4] not in done]
        return sum(final[k][0][4:6] != first[k] for k in final)

    def five(self, final, limits):
        """{(target number, unit): the smallest median, on the reporting seeds, of the five best (point 3: a bound that favours Adam)}; none for a gap that nobody reaches."""
        aims, rec, out = {}, {}, {}
        for (t, _), L in final.items():
            for x in L[:AROUND] if L[0][0] < INF else ():
                aims.setdefault(x[4], set()).add(t)
        self.again(aims, limits, SEEDS, rec)
        for k, L in final.items():
            mine = {x[4:6] for x in L[:AROUND]} if L[0][0] < INF else ()
            best = min((x[0] for x in self.rank(*k, len(SEEDS), rec, most_of(k)) if x[4:6] in mine), default=INF)
            out[k] = float(f"{best:.5g}") if best < INF else None
        return out


# ------------------------------------------------------------------ reporting runs
class FineRecorder(core.Recorder):
    """core.Recorder on the checkpoint grid of the test."""

    def __init__(self, prob, stop_gap, budget):
        super().__init__(prob, budget=budget, stop_gap=stop_gap)
        self._grid = [c * prob.n for c in fine_grid(budget)]


def held_out(prob, W):
    """Loss (without ridge) and error rate on the held-out rows, as suite.Recorder writes them."""
    y, Z = prob.y_test, np.asarray(prob.X_test @ W.T)
    m = Z.max(axis=1)
    loss = (np.log(np.exp(Z - m[:, None]).sum(axis=1)) + m - Z[np.arange(len(y)), y]).mean()
    return [float(f"{loss:.5g}"), float(f"{(Z.argmax(axis=1) != y).mean():.5g}")]


def single(job):
    """One reported run, stopped at its smallest target; held: with "held" = [[passes, loss, error rate], ...] on the held-out rows at the checkpoints (outside the clock)."""
    cfg, seed, stop, budget, held = job
    prob = GG["prob"]
    if ENGINE == "compiled":
        r = cadam.run_full(prob, cfg, seed, None, [stop], grid=fine_grid(budget), dtype=cfg.get("dtype", "float64"), perm=PERM, trace=held)
        col = 2 if cfg["avg"] == "none" else 3
        k = next((i for i, p in enumerate(r["points"]) if p[col] <= stop), len(r["points"]) - 1)
        pts = [[round(p[0], 5), float(f"{p[1]:.4g}"), float(f"{p[col]:.4g}"), 0, int(p[4])] for p in r["points"][:k + 1]]
        out = {"seed": seed, "status": {"complete": "complete", "reached": f"stopped: reached {stop:g}", "not finite": "diverged"}.get(r["status"], r["status"]), "points": pts}
        if held:
            out["held"] = [[p[0], *held_out(prob, W)] for p, W in zip(pts, r["trace"]) if np.isfinite(W).all()]
        return out
    rec = FineRecorder(prob, stop, budget)
    run(prob, cfg, seed, rec)
    rec.finish()
    pts = [[round(p[0], 5), float(f"{p[1]:.4g}"), float(f"{p[2]:.4g}"), 0, int(p[4])] for p in rec.points]
    return {"seed": seed, "status": rec.status, "points": pts}


def cut(r, target):
    """The run up to the first checkpoint at or below the target."""
    pts = r["points"]
    k = next((i for i, p in enumerate(pts) if p[2] <= target), None)
    if k is None:
        return r
    held = {"held": [h for h in r["held"] if h[0] <= pts[k][0]]} if "held" in r else {}
    return dict({"seed": r["seed"], "status": f"stopped: reached {target:g}", "points": pts[:k + 1]}, **held)


def summary(runs, target, spp, setup=0.0, most=INF):
    """Median over the seeds of the passes to the target (null unless at least 6 of 10 arrive, within `most` passes), and passes x seconds per pass."""
    h = [next((p[0] for p in r["points"] if p[2] <= target and p[0] <= most * (1 + 1e-9)), INF) for r in runs]
    k = sum(x < INF for x in h)
    m = float(np.median(h)) if k >= 0.6 * len(h) else None
    return {"reached": k, "passes": m, "seconds": None if m is None or not np.isfinite(m) else float(f"{m * spp + setup:.4g}"),
            "lowest_gap": float(f"{np.median([min(p[2] for p in r['points']) for r in runs]):.3g}")}


# ------------------------------------------------------------------ files, pool, command `run`
class Work:
    """Finished groups of runs of a part, one JSON line each, so that a job that was cut goes on where it stopped. Written once a second at most (network disk)."""

    def __init__(self, path):
        self.path, self.done, self.late, self.last = Path(path), {}, [], 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.done[r["key"]] = r
                except ValueError:                                               # a line cut in the middle
                    pass

    def add(self, r):
        self.done[r["key"]] = r
        self.late.append(json.dumps(r) + "\n")
        if time.time() - self.last > 1.0:
            self.flush()

    def flush(self):
        if self.late:
            with open(self.path, "a") as f:
                f.write("".join(self.late))
            self.late, self.last = [], time.time()

    def clear(self):
        self.done, self.late = {}, []
        if self.path.exists():
            self.path.unlink()


def subsample(name, n, seed=0, lam="main"):
    """A small problem made of n rows of an opened one, drawn without replacement: core.Problem named "name@n" ("name@n.seed" if seed > 0), ridge 1/n (ill: 1e-2/n),
    batch 128 at most n. `name`: a development dataset of the harness or an opened problem of problems.py. Absent classes and empty columns are removed. Dense
    columns are scaled again on the rows drawn: divided by their root mean square (datasets of the harness), or centred and divided by their standard
    deviation unless they only hold 0 and 1 (suite A; constant columns are dropped except the column of ones). Reference value: L-BFGS then Newton,
    kept in SUBREF (one JSON file for all, read first) or in adam/results/recognized/ref."""
    parent = get_problem(name, "main")
    X, y = parent._X, parent._y
    if not n < parent.n:
        raise ValueError(f"{name} has {parent.n} rows")
    rows = np.sort(np.random.default_rng([20261225, zlib.crc32(name.encode()), n, seed]).choice(parent.n, n, replace=False))
    X, y = X[rows], np.unique(y[rows], return_inverse=True)[1]
    if isinstance(X, np.ndarray):
        X = X[:, (X != 0).any(axis=0)]
        if name in OPENED:
            X = X / np.sqrt((X * X).mean(axis=0))
        else:
            binary, sd = ((X == 0) | (X == 1)).all(axis=0), X.std(axis=0)
            keep = binary | (sd > 1e-12)
            X, binary, sd = X[:, keep], binary[keep], sd[keep]
            X = np.where(binary, X, (X - X.mean(axis=0)) / np.where(binary, 1.0, sd))
        X = np.ascontiguousarray(X, dtype=np.float64)
    else:
        X = X[:, np.flatnonzero(np.bincount(X.indices, minlength=X.shape[1]))].tocsr()
        X.sort_indices()
    full = f"{name}@{n}" + (f".{seed}" if seed else "")
    prob = core.Problem(full, X, y, (1.0 if lam == "main" else 1e-2) / n, lam_name=lam)
    prob.b, prob.suite, prob.abs_target, key = min(128, n), "sub", None, f"{full}__{lam}"
    r = json.loads(SUBREF.read_text()).get(key) if SUBREF.exists() else None
    f = ROOT / "adam/results/recognized/ref" / f"sub_{key}.json"
    if r is None and f.exists():
        r = json.loads(f.read_text())
    if r is None or abs(r["f0"] - prob.f0) > 1e-12 or r["d"] != prob.d:
        import problems
        quiet = lambda *a: None  # noqa: E731
        best = core.reference(prob, 120.0, quiet)
        prob.set_reference(best["fref"], best["cert"])
        if prob.cert > 1e-12 * (prob.f0 - prob.fref):
            new = problems.full_newton(prob, best["W"], 120.0, log=quiet)
            best = new if new["cert"] < best["cert"] else best
        r = {"n": n, "d": prob.d, "K": prob.K, "f0": prob.f0, "fref": best["fref"], "cert": best["cert"]}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(r))
    prob.set_reference(r["fref"], r["cert"])
    return prob


def get_problem(name, lam):
    """The problem, with its reference value; a fresh one is refused until the method is frozen. "name@n[.seed]": `subsample`."""
    if "@" in name:
        parent, _, rest = name.partition("@")
        n, _, seed = rest.partition(".")
        return subsample(parent, int(n), int(seed or 0), lam)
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
    if "@" in name:
        p = get_problem(name, "main")
        return p.n, p.d, p.K
    if name in OPENED:
        return {"mnist": (60000, 784, 10), "digits": (1797, 64, 10)}.get(name) or __import__("libsvm").SIZES[name]
    e = __import__("problems").meta(name)["expected"]
    return (e["n"], e["d"], e["K"]) if e.get("n") else (100000, 2000, 2)          # sizes not given by the source: a guess, for the plan only


def nonzeros(name):
    """Nonzero numbers of a sparse problem, from public metadata; None: dense, or not given."""
    if "@" in name or name in OPENED:
        return SPARSE_OPENED.get(name)
    m = __import__("problems").meta(name)
    e = m["expected"]
    return e["n"] * (e.get("nnz_row") or 150) if (e.get("d") or 0) > 5000 and not m["suite"].startswith("cc18") else None      # the rule of suite.public_sizes


def parts(names, m):
    """Splits the problems into m parts of similar estimated cost."""
    out, load = [[] for _ in range(m)], [0.0] * m
    for n in sorted(names, key=lambda n: -estimate(n)):
        i = load.index(min(load))
        out[i].append(n)
        load[i] += estimate(n)
    return out


def multiplications(prob, cfg, updates=None):
    """Multiplications of one pass of the compiled code (cadam.ops): 2 K per nonzero number, 2 K per row, 7 K d per update, one more for an average, one for the Nesterov form,
    four in the metric. Dense data whose columns often take the same value are used as one common row plus few numbers (`cadam.plan`): these numbers, and 2 K d per update."""
    U, nnz, common = updates or -(-prob.n // cfg["b"]), prob._X.nnz if prob.sparse else prob.n * prob.d, 0.0
    if not prob.sparse and cadam.plan(prob, cfg["b"], cfg.get("dtype", "float64"), cfg["metric"])["form"] == "csr":
        nnz, common = cadam.density(prob) * nnz, 2.0 * U * (1 if prob.K == 2 else prob.K) * prob.d
    return float(common + cadam.ops(prob.n, prob.d, prob.K, cfg["b"], nnz, cfg["avg"] != "none", cfg["nest"], cfg["metric"], U))


def line(prob, lam, method, choice, cfg, runs, spp, **more):
    grown = float(np.median([r["points"][-1][4] / r["points"][-1][0] for r in runs])) if cfg.get("grow") else None
    out = {"problem": prob.name, "suite": prob.suite, "lam_name": lam, "lam": prob.lam, "method": method, "track": "tuned", "n": prob.n, "d": prob.d,
           "K": prob.K, "b": cfg["b"], "choice": choice, "cfg": cfg, "f0": prob.f0, "fref": prob.fref, "cert": prob.cert}
    out.update(more)
    out["arithmetic_per_pass"] = multiplications(prob, cfg, grown)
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


def run_cost(n, d, K, nnz, b):
    """Rough seconds (one core, double) of 100 passes with batches of b rows: (rows, with the evaluations; updates). The constants of a pass were fitted on dense data."""
    k, m = (1 if K == 2 else K), (nnz or n * d) / n
    return 180e-9 * n * (5.3 + 0.1 * k + 0.087 * k * m), 100e-9 * np.ceil(n / min(n, b)) * (4.5 + 0.67 * k * d)


def least_batch(n, d, K, nnz=None):
    """Smallest batch tried beyond the grid: a run of 100 passes must cost less than a minute, or less than three times the same run with 32 rows. It is 1
    except on tasks with hundreds of thousands of coefficients, where an update of exact Adam costs far more than the rows of a small batch."""
    cost = lambda b: sum(run_cost(n, d, K, nnz, b))  # noqa: E731
    return next(b for b in (1, 2, 4, 8, 16, 32) if cost(b) <= max(60.0, 3 * cost(32)))


def run_seconds(n, d, K, nnz=None):
    """Mean of `run_cost` over the batches tried."""
    low = least_batch(n, d, K, nnz)
    return float(np.mean([sum(run_cost(n, d, K, nnz, b)) for b in (2, 8, 16, 32, 64, 128, 512, 2048) if b >= low]))


def effort(n, d, K, nnz=None):
    """The size of the search beyond the grid and the published draws, from public sizes only: see EFFORT."""
    s = run_seconds(n, d, K, nnz)
    return next(v for top, v in EFFORT if s < top)


def spp_file(out, suite):
    return Path(out) / suite / "adam_star.spp"


def one_choice(prob, targets):
    """Adam with one configuration for all the tasks, chosen on the development sets (command `one`): {(target number, unit): configuration}."""
    d = json.loads(ONE.read_text())["choice"]
    near = lambda t: min(d, key=lambda k: abs(np.log(float(k) / t)))  # noqa: E731
    return {(i, u): dict(config(1e-3, "const"), **dict(d[near(t)][u], b=min(prob.n, d[near(t)][u]["b"]))) for i, t in enumerate(targets) for u in UNITS}


def cell(prob, lam, method, out, workers, ours, long=0):
    """One cell: tuning, choice, reporting runs, result lines."""
    global BUDGET
    BUDGET = BUDGETS.get(prob.suite, 100)
    work = Work(out.with_name(f".{out.stem}.{prob.name}.{lam}.work"))             # one file per cell: two jobs may write in the same folder
    tag, tuned, metric = f"{prob.name}/{lam}/{method}", method in TUNED, int(method == "adam_metric")
    if metric and ENGINE != "compiled":
        raise ValueError("adam_metric needs the compiled code")
    grid, draws = (grid_configs(prob), random_configs(prob)) if tuned else ([], [])
    wide, of = wide_configs(prob, effort_of(prob)["wide"]) + full_configs(prob, effort_of(prob)["full"]) if tuned and ENGINE == "compiled" else [], "spp_metric" if metric else "spp"
    if metric:
        grid, draws, wide = [in_metric(c) for c in grid if not c["lazy"]], [in_metric(c) for c in draws], [in_metric(c) for c in wide]
    cfgs = grid + draws + wide
    spp, alone = None, False
    if spp_file(out.parent.parent, prob.suite).exists() and ENGINE == "compiled":
        for r in map(json.loads, spp_file(out.parent.parent, prob.suite).read_text().splitlines()):
            if (r["problem"], r["lam_name"]) == (prob.name, lam) and r.get(of):
                spp, alone = r[of], r["alone"]
    spp = spp or work.done.get(f"{prob.name}/{lam}/{of}", {}).get("spp") or seconds_per_pass(prob, grid or [config(1e-3, "const", b=prob.b)], metric=metric)
    work.add({"key": f"{prob.name}/{lam}/{of}", "spp": spp})
    targets, t0 = targets_of(prob), time.time()
    GG.update(prob=prob, targets=targets, spp=spp, best=mp.Array("d", [INF] * (2 * len(targets) * BEST)))
    with mp.get_context("fork").Pool(workers) as p:
        limits, undecided, five, T = {}, [], {}, None
        if tuned:
            T = Tuner(prob, cfgs, targets, spp, lambda jobs: p.imap_unordered(sweep_compiled if ENGINE == "compiled" else sweep, jobs), work, tag)
            T.whole = (len(grid), len(grid) + len(draws))
            final = T.tune()
            if ours or long:
                limits, undecided = T.longer(final, ours, 0 if ours else long)
            confirmed = T.confirm(final, limits)
            five = T.five(final, limits)
            choice = {k: dict(cfgs[L[0][4]], avg=AVGS[L[0][5]]) for k, L in final.items()}
        elif method == "adam_one":
            choice = one_choice(prob, targets)
        else:
            choice = {(None, None): config(1e-3, "const", b=prob.b)}
        t1, need, cost, show = time.time(), {}, {}, set()                        # one set of runs for each configuration, down to its smallest target; show: with the held-out rows
        for (t, u), c in choice.items():
            P, i = pace(spp, c, prob.n), final[(t, u)][0][4] if tuned else None
            h = final[(t, u)][0][0] if tuned and u == "passes" and final[(t, u)][0][0] < INF else BUDGET
            if u == "seconds" and tuned and final[(t, u)][0][0] < INF:
                h = float(to_passes(P, final[(t, u)][0][0]))
            kind = min(P, key=lambda k: P[k][0] * h + P[k][1])                   # precision: the faster one for that number of passes; double when reads count
            cost[(t, u)], c["dtype"] = P[kind], kind if u == "seconds" else "float64"
            s, b = need.get(json.dumps(c), (1.0, BUDGET))
            need[json.dumps(c)] = (min(s, targets[-1 if t is None else t]), max(b, limits.get(i, BUDGET) if u == "seconds" else BUDGET))
            if t is None or targets[t] in HELD_GAPS:
                show.add(json.dumps(c))
        test = getattr(prob, "X_test", None) is not None
        jobs = [(json.loads(c), seed, *v, test and seed in HELD_SEEDS and c in show) for c, v in need.items() for seed in SEEDS]
        runs = {}
        for j, r in zip(jobs, p.map(single, jobs, chunksize=1)):
            runs.setdefault(json.dumps(j[0]), []).append(r)
    lines, most = [], max([BUDGET] + [b for _, b in need.values()])
    for (t, u), c in choice.items():
        rs, (s, z) = runs[json.dumps(c)], cost[(t, u)]
        head = {"setup_seconds": z, "spp_alone": alone, "budget_passes": most}
        if metric:                                                               # statistics of the columns and change of variables: said, not charged
            head["metric_seconds"] = float(f"{cadam.prepare(prob, cadam.plan(prob, c['b'], c['dtype'], 1)['form'], c['dtype'], 1)['metric_seconds']:.3g}")
        if t is None:
            lines.append(line(prob, lam, method, None, c, rs, s, summary={f"{x:g}": summary(rs, x, s, z) for x in targets}, **head))
        else:
            more = {"best_of_five": five[(t, u)], "edge": edges(c), "rounds": T.moved, "confirmation_changes": confirmed, "configurations": len(cfgs), "ours": ours, "tuning_seconds": round(t1 - t0, 1)} if tuned else {}
            more.update({"undecided": True} if t in undecided and u == "seconds" else {})
            lines.append(line(prob, lam, method, {"target": targets[t], "unit": u}, c, [cut(r, targets[t]) for r in rs], s, summary=summary(rs, targets[t], s, z, most_of((t, u))), **head, **more))
    if tuned:                                                                    # every tuning run in short form; the published draws once more, alone
        head = {"problem": prob.name, "lam_name": lam, "spp": spp, "avgs": AVGS, "targets": targets, "seeds": TUNE + MORE}
        full = [[i, r["hits"], r["low"]] for i, r in sorted(T.rec.items())]
        k = len(grid)
        append(out.with_name(out.stem + ".tuning.gz"), [dict(head, arm="all", draws=[k, k + DRAWS], cfgs=cfgs, runs=full)], zipped=True)
        if not metric:
            append(out.with_name(out.stem.replace(method, method + "_random") + ".tuning.gz"),
                   [dict(head, arm="random", cfgs=draws, runs=[[i - k, h, l] for i, h, l in full if k <= i < k + DRAWS])], zipped=True)
    append(out, lines)
    work.clear()
    print(f"{prob.name} {lam} {method}: {len(cfgs)} configurations, tuning {t1 - t0:.0f} s, reporting {time.time() - t1:.0f} s, {workers} workers", flush=True)
    for x in lines if tuned else []:
        print("   ", describe(x), flush=True)


def suite_name(name):
    return "sub" if "@" in name else "stageA" if name in OPENED else __import__("problems").meta(name)["suite"]


def cmd_measure(a):
    """Seconds per pass of every batch size, one process: to be run alone on a machine, for Adam ("spp") and in the metric ("spp_metric"). One line per problem, skipped when it is there."""
    for name in expand(a.names):
        f = spp_file(a.out, suite_name(name))
        if f.exists() and any((r["problem"], r["lam_name"]) == (name, a.lam) for r in map(json.loads, f.read_text().splitlines())):
            continue
        prob, t0 = get_problem(name, a.lam), time.time()
        spp, inner = seconds_per_pass(prob, grid_configs(prob)), seconds_per_pass(prob, [in_metric(c) for c in grid_configs(prob)], metric=1)
        append(f, [{"problem": name, "lam_name": a.lam, "spp": spp, "spp_metric": inner, "alone": bool(a.alone), "node": hostlabel.label(), "cpu": hostlabel.cpu()}])
        print(f"{name}: {time.time() - t0:.1f} s", flush=True)


ONE = HERE / "adam_one.json"
ONE_SETS = ("mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "seismic", "connect4", "sensorless", "w8a", "rcv1", "realsim", "digits")


def cmd_one(a):
    """One configuration for all the tasks, for each gap and cost: the grid of stage 1 (batches 32, 128, 512, 2048) and 1,000 draws of the wide laws, the same for all the development
    sets, seeds TUNE, no run shortened. Score of a candidate on a set: cost / smallest cost on this set, a failure counting as twice BUDGET passes; the smallest geometric
    mean over the sets wins. The hits of each set are kept in <out>/one/<set>.json, so that the sets can be run by several jobs; the choice is made when all are there."""
    folder = Path(a.out) / "one"
    folder.mkdir(parents=True, exist_ok=True)
    fake = type("P", (), {"n": 10 ** 9, "sparse": False, "name": "one"})()
    base = [config(lr, k, x, b) for b in (32, 128, 512, 2048) for k, x in SCHEDULES for lr in STEPS]
    cfgs = base + [c for c in wide_configs(fake, 1000) if c["b"] < 10 ** 9]
    for name in a.names or ONE_SETS:
        f = folder / f"{name}.json"
        if f.exists():
            continue
        prob = get_problem(name, "main")
        mine = [dict(c, b=min(c["b"], prob.n)) for c in cfgs]
        spp, t0 = seconds_per_pass(prob, grid_configs(prob)), time.time()
        tg = list(TARGETS[:3])
        GG.update(prob=prob, targets=tg, spp=spp, best=mp.Array("d", [INF] * (2 * len(tg) * BEST)))
        jobs = [{"key": str(i), "cfgs": [mine[i]], "seeds": TUNE, "prev": None, "aims": None, "size": 0, "budget": BUDGET, "dtype": "float32"} for i in range(len(mine))]
        jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]
        with mp.get_context("fork").Pool(a.workers or len(os.sched_getaffinity(0))) as p:
            H = {r["key"]: r["hits"][0] for r in p.imap_unordered(sweep_compiled, jobs)}
        f.write_text(json.dumps({"n": prob.n, "spp": spp, "hits": [H[str(i)] for i in range(len(mine))]}))
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    if not all((folder / f"{n}.json").exists() for n in ONE_SETS):
        return
    choice, sets = {}, {n: json.loads((folder / f"{n}.json").read_text()) for n in ONE_SETS}
    for t, target in enumerate(TARGETS[:3]):
        for u in UNITS:
            tot = np.zeros((len(cfgs), 2))
            arrive = np.zeros((len(cfgs), 2), dtype=int)
            for d in sets.values():
                h = np.median(floats(d["hits"])[:, :, :, t], axis=2)
                arrive += np.isfinite(h)
                h = np.where(np.isfinite(h), h, 2.0 * BUDGET)
                if u == "seconds":
                    h = np.array([to_seconds(pace(d["spp"], dict(c, b=min(c["b"], d["n"])), d["n"]), x) for c, x in zip(cfgs, h)])
                tot += np.log(h / h.min())
            i, o = np.unravel_index(np.argmin(tot), tot.shape)
            choice.setdefault(f"{target:g}", {})[u] = dict(cfgs[i], avg=AVGS[o])
            print(f"{target:g} {u}: arrives on {arrive[i, o]} of {len(sets)}, geometric mean ratio to the best {np.exp(tot[i, o] / len(sets)):.2f}: {choice[f'{target:g}'][u]}", flush=True)
    choice["1e-09"] = choice["1e-06"]
    (Path(a.out) / "adam_one.json").write_text(json.dumps({"sets": ONE_SETS, "choice": choice}, indent=1) + "\n")


def cmd_run(a):
    k, m = map(int, a.part.split("/"))
    mine, tail = parts(expand(a.names), m)[k - 1], "" if m == 1 else f"__part{k}"
    workers = a.workers or len(os.sched_getaffinity(0))
    ours = json.loads(Path(a.ours).read_text()) if a.ours else {}
    for name in sorted(mine, key=estimate):
        prob = None
        for method in a.methods.split(","):
            suite = suite_name(name)
            out = Path(a.out) / suite / f"{method}{tail}.jsonl"
            if finished(out, name, a.lam):
                print(f"{name} {a.lam} {method}: already done", flush=True)
                continue
            prob = prob or get_problem(name, a.lam)
            out.parent.mkdir(parents=True, exist_ok=True)
            cell(prob, a.lam, method, out, workers, ours.get(name), a.long)


# ------------------------------------------------------------------ commands `cost` and `table`
def estimate(name):
    """Core-seconds of `run` for one arm at one ridge (processes times duration), from public sizes only. Measured on opened tasks with SIXTEEN processes side by side on one machine. Level 0:
    34 cells (30 subsamples, 4 whole tasks), measured / estimated 0.3 to 2.9, their sum within 3 %; a whole task at the small ridge: 1.4. Level 1: one whole task, eight processes. Levels 2 and 3: the search of the level forced on
    subsamples of mnist_784, corrected by the speed of single runs on the whole task; no task of these levels was tuned whole. The processes share the memory: with eight of them on fast cores the
    same work took 1.5 to 4 times fewer core-seconds."""
    t = run_seconds(*sizes(name), nonzeros(name))
    return ESTIMATE[0] + ESTIMATE[1][[e[0] for e in EFFORT].index(next(top for top, _ in EFFORT if t < top))] * t


def cmd_cost(a):
    tot = 0.0
    for n in expand(a.names):
        e = estimate(n)
        tot += e
        print(f"{n:20s} n d K = {sizes(n)}  {e:8.0f} core-s, {e / 8 / 60:6.1f} min on 8 cores")
    print(f"total {tot / 3600:.1f} core-hours, {tot / 8 / 3600:.1f} h on 8 cores, per ridge")


def edges(c):
    """Where a configuration stands at the end of what the tuning may try (the steps have no end)."""
    at = {"largest beta1": c["beta1"] >= BETA1S[-1], "largest beta2": c["beta2"] >= BETA2S[-1], "largest eps": c["eps"] >= EPSS[-1], "batch 1": c["b"] == 1}
    if c["avg"] != "none":
        at.update({"shortest average": c["tau"] <= TAUS[0], "longest average": c["tau"] >= TAUS[-1]})
    return [k for k, v in at.items() if v]


def describe(x):
    c, s = x["cfg"], x["summary"]
    par = {"inv": f" t0={c['a']:.3g}", "exp": f" q={c['a']:.3g}", "cos": f" T={c['a']}", "lin": f" T={c['a']}"}.get(c["sched"], "")
    ext = "" if (c["beta1"], c["beta2"], c["eps"]) == (BETA1, BETA2, EPS) else f" beta=({c['beta1']:.2g},{c['beta2']:.3g}) eps={c['eps']:.0e}"
    p, sec = ("-", "-") if s["passes"] is None else (f"{s['passes']:.4g}", f"{s['seconds']:.3g}")
    e = ", ".join(edges(c))
    return (f"{x['choice']['target']:<6g} {x['choice']['unit']:8s} {p:>6s} passes {sec:>8s} s {s['reached']:2d}/10 low {s['lowest_gap']:.1e} | "
            f"{c['sched']}{par} lr={c['lr']:.3g} b={c['b']}{'' if c['avg'] == 'none' else ' ' + c['avg']}{' lazy' if c['lazy'] else ''}"
            f"{' warm' if c['warm'] else ''}{' nesterov' if c['nest'] else ''}{ext}" + (f" tau={c['tau']:g}" if c['avg'] != 'none' and c['tau'] != 1 else '') + (f" grow={c['grow']:g}" if c['grow'] else '') + (f" | {e}" if e else ""))


def cmd_table(a):
    """The choices, then how often each edge of the grid and each option is chosen."""
    count, total, options = {}, 0, {}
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
                for e, yes in options_of(x["cfg"], x["n"]).items():
                    options[e] = options.get(e, 0) + yes
                for e in x["edge"]:
                    k = (x["choice"]["target"], x["choice"]["unit"], e)
                    count[k] = count.get(k, 0) + 1
    print(f"edges among the {total} choices that arrive:", "; ".join(f"{e} for {u} to {t:g}: {k}" for (t, u, e), k in sorted(count.items())))
    print(f"options among the {total} choices that arrive:", "; ".join(f"{e}: {k}" for e, k in options.items()))


def options_of(c, n=None):
    return {"Nesterov form": c["nest"], "average": c["avg"] != "none", "warm-up": bool(c["warm"]), "batch that doubles": bool(c["grow"]), "schedule 1/(1 + p/t0)": c["sched"] == "inv",
            "all the rows in a batch": c["b"] == n, "batch 1": c["b"] == 1, "beta2 below 0.9": c["beta2"] < 0.9, "eps above 1e-6": c["eps"] > 1e-6}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for w in ("run", "measure", "one", "cost", "table"):
        p = sub.add_parser(w)
        p.add_argument("names", nargs="*")
        p.add_argument("--lam", default="main")
        p.add_argument("--out", default=str(OUT))
        p.add_argument("--methods", default="adam_star,adam_default,adam_one")
        p.add_argument("--ours", default="", help='file {"problem": seconds of our method (numpy) to 1e-6}: longer runs for the seconds (Section 4, point 4)')
        p.add_argument("--long", type=int, default=0, help="problems that are not in the file of --ours (tests): longer runs up to the time of so many passes with all the rows in one batch")
        p.add_argument("--part", default="1/1")
        p.add_argument("--workers", type=int, default=0)
        p.add_argument("--alone", action="store_true", help="measure: written in the file; the job must really be alone on its machine")
        p.add_argument("--engine", default=ENGINE, choices=("compiled", "numpy"))
    a = ap.parse_args()
    globals()["ENGINE"] = a.engine
    {"run": cmd_run, "measure": cmd_measure, "one": cmd_one, "cost": cmd_cost, "table": cmd_table}[a.what](a)


if __name__ == "__main__":
    main()
