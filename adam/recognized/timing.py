#!/usr/bin/env python3
"""Seconds of the final test on recognized benchmarks (design: Sections 4 and 5; interface: README.md).

One process, one thread, pinned to one core of a machine that runs nothing else. All the methods of a problem are timed in the same process, seed
after seed, in random order inside a seed: the two registered methods (grit, the row method, and ct_adam12, the matrix method; printed names: stats.py), the arms of Adam, the published row methods as rivals.py tuned
them, the standard solvers compiled by us and those of scikit-learn. For one seed, a first run finds at which checkpoint each target is reached, then the same run (same seed,
same iterates) is repeated with the objective evaluated at these checkpoints only: an evaluation is outside the clock, but it empties the caches.
At least REPS repetitions and REPS_SECONDS in all; median of the repetitions, then of the seeds. Runs longer than QUICK or LONG seconds: fewer
repetitions, fewer seeds (constants below). A problem is ONE LINE of the output file, with its machine (a pseudonym) and its processor: a comparison
inside a line can never mix two processors. Lines are written when the problem is finished; a job started again skips the problems already in its file.

STACKS (implementations), field "stack" of an entry of the plan:
  numpy     a method file of the harness, run by run.execute with a given configuration (null: the default rule, whose time counts). Loop seconds,
            set-up included, evaluations of the objective excluded (core.Recorder). Gap looked at on the grid of README.md, Section 4.
  library   scikit-learn's LogisticRegression, called as Benchopt does (benchmark_logreg_l2, solvers/sklearn.py: clf.max_iter = n; clf.fit(X, y); tol
            1e-15; benchopt/stopping_criterion.py, get_next_stop_val: next limit = max(n + 1, int(1.5 n)); benchopt/runner.py: perf_counter around
            the whole run). Every limit is a fit from zero. Added here: between the last limit that misses a target and the first that reaches it, the
            first iteration that reaches it is found by bisection (in favour of the library; for sag and saga by looking at every epoch of one
            fit), and only that fit is timed again, after each of the first ROUNDS seeds. Seconds of fit(), its checks of the input included.
  compiled, torch   any function (problem, configuration, seed, targets, budget) -> list of [passes, seconds, gap], named in the plan as "file.py:function"
            (path from the repository root). It must exclude its own evaluations of the objective from the seconds and compute the gap as the
            harness does; targets are relative gaps, decreasing; the batch size is problem.b; budget: passes; an argument `seconds` (limit of the run on its
            own clock), if it has one, is given; an argument `repeats` (timed runs inside one call) is given 1, for every code the same: the repetitions are made here. An empty list: the method does not apply to the problem; the entry is left out and the line says so ("left_out").
            The entries of the test: COMPILED below, one function `timing_entry` for each code.

WHAT THE CLOCK CONTAINS. The same rule for every code: from the raw array of doubles, the labels and the ridge to the iterate. Charged: the conversion of the data to the
layout and the precision of the code, the statistics of the columns and of the rows, the permutations, the factorizations, everything a method computes to choose its own
steps. Never charged: evaluations of the objective, compilation, tuning (of Adam and of the rivals; grit and ct_adam12 have none).
  grit      copy of the rows in the metric (single precision), statistics of the first pass, orders, tables
  ct_adam12c  set-up, conversion of the labels, allocation (inside the C code of ct12.c); the dense copy of sparse rows
  cadam     conversion of the data (float32, CSR) when its plan asks for it, allocation, permutations; arm adam_metric: the statistics of the columns are NOT charged, in favour of Adam
  rows      conversion (single precision, metric, columns filled up to a multiple of eight), norms, metric, constants of the steps, sampling tables, orders; NOT the memory of the tables, allocated and set to zero before, in favour of the rivals
  solvers   conversion to single precision, every allocation (in the C code)
  library   the whole of fit(): checks of the input, conversions
An allocation is almost free from the second repetition on, because the C library gives the same pages back (blocks under 32 MB): the median over the repetitions does not see it.
The compiled codes run once to be evaluated and once more, without any evaluation, to be timed, inside one call.

STOPS. A value that is not finite; a gap above 10 after two passes (published methods only, never the two registered ones, told by their names); 100 reads (Adam: its
longer runs; standard solvers: their own limits on the iterations); one limit on the seconds of a run, by the sizes of the problem only and THE SAME FOR EVERY METHOD OF
THE LINE (`limit_of`): 300 s, and SLOW_LIMIT where sizes.run_limit gives an hour, never more than LINE_SECONDS divided by the number of entries, so that a line fits in one
job. After each seed the line ends early, for all its methods together, if one more seed could pass LINE_SECONDS or the end of the job (a line that is cut is lost). On the slow problems (sizes.run_limit above 300 s) the numpy entries
are left out, and the line is cut in two: "main" keeps the registered methods and Adam, "published0" has grit, the rivals, the standard solvers and scikit-learn.

SCIKIT-LEARN AND OUR OBJECTIVE. C = 1/(n lam) for three classes or more. For two classes our softmax with ridge lam is the binary logistic loss on
v = w_1 - w_0 with ridge lam/2: C = 2/(n lam), and W = [-v/2; v/2] (adam/bench/sklearn_ref.py, docstring and command check). In scikit-learn 1.6.1
liblinear fits one classifier per class when there are three classes or more, which is another objective: it is run on two classes only.
newton-cholesky does minimize the softmax loss there, although the class docstring says no in one place (linear_model/_logistic.py, lines 81 to
96; test_timing.py checks that it reaches our reference value). liblinear refuses tol = 0, hence Benchopt's 1e-15.

BLAS. The OpenBLAS 0.3.18 of numpy 1.22 and scipy 1.9 does not know the processors sold after it (Core i7-14700K, Core Ultra 7) and runs its
"Prescott" kernels of 2004 there, without AVX, which slows down matrix products, hence not all methods by the same factor. The kernels "Haswell"
(AVX2, the ones it chooses on the older machines of the pool) are asked for on every machine; the kernels in use are recorded.

TARGETS. Relative gaps (F - F_ref)/(F(0) - F_ref); for some problems also an absolute gap a ("abs:a": the relative gap a/(F(0) - F_ref)) and gaps
relative to the optimal value ("opt:x": the relative gap x F_ref/(F(0) - F_ref), suite F). A target is reported only if the certificate of F_ref allows it
(protocol: certificate <= target x (F(0) - F_ref) / 100).

ONE LINE, ONE COMPARISON. All that is compared is timed in the same process on the same core: the registered methods, Adam, the rivals of the main table (rivals.MAIN) and the
standard solvers in the lines of kind "main"; grit and the other rivals in the lines of kind "published1", ... `export` gives every line a number, and stats.py forms no ratio of
seconds between two lines, except through grit, which is in all of them (the yardstick). In numpy: adam_star and the reference program of ct_adam12 (NUMPY_OURS) only, for the
comparison of the two in the same language; grit makes one step per row and has no numpy version that makes sense. On the tasks where grit.py chooses its second engine by the
sizes, the main line has one more entry, grit_ramp (its first form alone, suite.VARIANT): described only. One entry more, a rival, on the tasks with (K - 1) d <= LAPLACE and once suite.VARIANT holds it: laplace (Laplace propagation, 2003,
one row per factor: the second form of grit with the rules of that paper; nothing to tune). On sparse data with more than 1,024 unknowns the registered program of
ct_adam12 is itself in numpy (ct_adam12c.py): its seconds there are a handicap for it. The published methods of the study in numpy (suite.PUBLISHED) are compared in reads; they are timed only on request (`plan --kind published --methods ...`).

PLAN (JSON): [{"problem": name, "lam": "main", "library": true, "entries": [ENTRY, ...]}, ...] with
  ENTRY = {"stack", "label" (unique with the stack), "method" (numpy) or "entry" (compiled, torch), "cfg", "b" (default: the problem's),
           "targets" (optional: the only targets this entry counts for, e.g. an Adam configuration chosen for 1e-3), "budget" (passes),
           "name" and "track" (optional: the name of the method and "tuned" or "default" in the file made by `export`)}
  An item may carry "kind": "main" (default) or "published1", ...; an entry "limit", in seconds of a run.

FILES. jobs/NAME.jsonl: one line per problem, as above. `export` turns them into timing.jsonl, one line per (problem, lam, method, track) as
README.md, Section 4, describes ("timed": true; "choice" when a configuration serves one target only; one run per seed, whose seconds are the
medians of its repetitions): what stats.py reads. Several lines for one problem (a job done again) are never mixed: `read` keeps one whole line.

  python3 adam/recognized/timing.py plan NAMES|suite:S [--lam main] [--kind main|published1 --methods a,b] --plan PLAN.json
            made from the result files of suite.py, adam_star.py and rivals.py: Adam and the rivals with one configuration per target, chosen for SECONDS
            (blocks.py makes the same items by itself, inside the jobs)
  python3 adam/recognized/timing.py run --plan PLAN.json --out FILE.jsonl [--part 2/6] [--methods-dir DIR] [--problems a,b]   (inside a job)
  python3 adam/recognized/timing.py submit --plan PLAN.json --name NAME --parts 6 --only 1,2 --minutes 110  (jobs through cluster.py --alone)
  python3 adam/recognized/timing.py table FILE.jsonl ...                 seconds per problem, and the noise
  python3 adam/recognized/timing.py export FILE.jsonl ... [--to adam/results/recognized/timing/timing.jsonl]
  python3 adam/recognized/timing.py compare FILE1.jsonl FILE2.jsonl      two jobs on the same problems
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                                    # before numpy is imported
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")       # see BLAS in the docstring

import argparse            # noqa: E402
import copy                # noqa: E402
import gzip                # noqa: E402
import hashlib             # noqa: E402
import importlib.util      # noqa: E402
import inspect             # noqa: E402
import json                # noqa: E402
import subprocess          # noqa: E402
import sys                 # noqa: E402
import time                # noqa: E402
import warnings            # noqa: E402
from pathlib import Path   # noqa: E402

import numpy as np         # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _p in ("adam/recognized", "adam/tools", "adam/bench"):
    sys.path.insert(0, str(ROOT / _p))
import core                # noqa: E402
import get_data            # noqa: E402
import hostlabel           # noqa: E402
import run as harness      # noqa: E402
import sizes               # noqa: E402
import sklearn_ref         # noqa: E402

TARGETS = (1e-2, 1e-3, 1e-6)                # relative gaps; the design's 1e-9 is reported in passes only
MORE_TARGETS = {"bopt": ("opt:0.0001", "opt:1e-06", "opt:1e-10"), "bopts": ("opt:0.0001", "opt:1e-06", "opt:1e-10")}      # by suite (design, 3.F)
SEEDS = tuple(range(10, 20))                # the reporting seeds of the harness
REPS, REPS_SECONDS, REPS_MAX = 3, 0.2, 25   # repetitions of a run: at least 3 and until 0.2 s (design, Section 5), at most 25
QUICK, LONG, FEW = 1.0, 20.0, 3             # wall seconds of the first run of an entry: above QUICK its first runs are the timed ones (one per seed);
                                            # above LONG also, and on the first FEW seeds only; above HUGE on the first seed only
HUGE = 100.0
ROUNDS = 3                                  # timed fits of the library: one series after each of the first ROUNDS seeds
SEED = 10                                   # scikit-learn's random_state
BUDGET = 100                                # passes (design, Section 5)
BUDGET_OF = {"lbfgs": 1000}                 # numpy L-BFGS: 100 passes cut runs that are cheap in seconds (adam_fair.md, Overview, point 4)
SOLVER_BUDGET = 1000                        # the compiled standard solvers have limits on their iterations, not on the reads
SLOW_LIMIT = 900.0                          # seconds of one run where sizes.run_limit gives an hour; 300 elsewhere: the run stops there and keeps its points
LINE_SECONDS = 5100.0                       # all the runs of a line together, scikit-learn apart (a job lasts 110 minutes)
LIB_SOLVERS = {True: ("lbfgs", "newton-cg", "newton-cholesky", "liblinear", "saga", "sag"),      # two classes
               False: ("lbfgs", "newton-cg", "newton-cholesky", "saga", "sag")}                                      # three or more
LIB_TOL = 1e-15                             # Benchopt's
LIB_RHO = 1.5                               # Benchopt's
LIB_MAX_ITER = 20000
LIB_EPOCHS = 2000                           # sag, saga
LIB_LONG = 10.0                             # a fit that takes longer is timed once, not ROUNDS times
LIB_SLOW = 5.0                              # sag and saga come last and are cut at LIB_SLOW times the seconds of the fastest solver at the smallest target
                                            # (never below LIB_LONG): the best of the library never depends on this
LIB_NEXT, LIB_TOTAL = 60.0, 120.0           # no fit expected to take longer; no new fit once a solver has used this (seconds)
CHOLESKY_MAX = 4e11                         # newton-cholesky builds a dense D x D matrix, D = d (two classes) or K d: not run when
                                            # n D^2 is larger, nor when D > 10,000
DISTURBED = 1.10                            # a line is flagged when the witness computation varies by more, or the runs had less than 0.97 of a core
METHOD_DIRS = [ROOT / "adam" / "recognized", ROOT / "adam" / "bench" / "methods"]
OUT = ROOT / "adam" / "results" / "recognized" / "timing"


def fine_grid(budget):
    """Checkpoints of the test (design, Section 5): 0.05, 0.1, 0.15, 0.2 pass, every quarter of a pass up to 8, every half pass up to 20, then every pass; beyond
    100 passes every 1 %, as adam_star.py and cadam.py."""
    g = [0.05, 0.1, 0.15, 0.2] + [0.25 * i for i in range(1, 33)] + [8 + 0.5 * i for i in range(1, 25)] + list(range(21, min(100, int(budget)) + 1))
    while g[-1] < int(budget):
        g.append(min(int(budget), g[-1] + max(1, g[-1] // 100)))
    return [x for x in g if x <= budget]


class Recorder(core.Recorder):
    """The recorder of the harness with a limit on the loop seconds, and without its stop at an early excursion of the gap (suite.py, Recorder)."""

    def _excursion(self):
        if self.status == "diverged" and np.isfinite(self.points[-1][2]) and (self.prob._is_ours or self.passes() <= 2.0):
            self.status = "complete"
            return True
        return False

    def after_update(self, W):
        super().after_update(W)
        if self.stop and self._excursion():
            self.stop = self.prob.grads >= self._limit
        if not self.stop and self.elapsed + time.perf_counter() - self._t0 > self.prob._seconds:
            self.stop = self.cut = True

    def finish(self):
        super().finish()
        self._excursion()
        return self


GRID = []                                   # when not empty: the checkpoints of a timed run
core.checkpoint_grid, core.Recorder = (lambda budget: list(GRID) or fine_grid(budget)), Recorder      # in this process only: no file is changed


# ------------------------------------------------------------------ problems
def load(name, lam="main"):
    """A development dataset of the harness, or a problem of the suites. A fresh one goes through the lock first."""
    if name in get_data.FRESH and get_data.frozen_problem():
        raise RuntimeError("fresh problem, refused: " + get_data.frozen_problem())
    if name in get_data.SETS or name in ("mnist", "digits"):
        return core.load_problem(name, lam)
    import problems
    if problems.meta(name)["status"] != "opened":
        problems.lock()
    return problems.load(name, lam)


def fresh(prob, b=None):
    """The same data without the harness's caches: otherwise only the first run of a problem would pay for them."""
    p = copy.copy(prob)
    p._cache_idx = p._cache_X = p._cache_X2 = p._Xsq = None
    p.b, p._is_ours = int(b or prob.b), False
    p._seconds = limit_of(prob)
    return p


def limit_of(prob, entries=1):
    """Seconds of one run, the same for all the methods of a line."""
    z = (prob.n, prob.d, prob.K, prob.b, prob._X.nnz if prob.sparse else None)
    return min(SLOW_LIMIT if sizes.run_limit(*z) > sizes.RUN_SECONDS else sizes.RUN_SECONDS, LINE_SECONDS / max(1, entries))


def targets_of(prob):
    """{name: relative gap} of the certified targets, and the names of the others."""
    scale = prob.f0 - prob.fref
    t = {f"{x:g}": x for x in TARGETS}
    if getattr(prob, "abs_target", None):
        t[f"abs:{prob.abs_target:g}"] = prob.abs_target / scale
    for x in MORE_TARGETS.get(prob.name.split("_")[0], ()):
        t[x] = float(x[4:]) * prob.fref / scale
    ok = {k: x for k, x in t.items() if core.CERT_FACTOR * prob.cert <= x * scale}
    return ok, sorted(set(t) - set(ok))


# ------------------------------------------------------------------ the three kinds of runs: each returns points [passes, seconds, gap, ...]
_MODULES = {}


def module(path):
    path = Path(path)
    if path not in _MODULES:
        spec = importlib.util.spec_from_file_location("timed_" + path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODULES[path] = mod
    return _MODULES[path]


def method_file(name):
    for d in METHOD_DIRS:
        if (Path(d) / f"{name}.py").exists():
            return Path(d) / f"{name}.py"
    raise FileNotFoundError(f"method {name}: not in {[Path(d).name for d in METHOD_DIRS]}")


def code_file(e):
    return method_file(e["method"]) if e["stack"] == "numpy" else ROOT / e["entry"].split(":")[0]


def run_entry(prob, e, targets, seed=SEEDS[0], grid=()):
    """One run of an entry of the plan, from zero; grid: checkpoints of a timed run (passes).
    Returns (points, status, [processor seconds, wall seconds] of the whole call)."""
    p = fresh(prob, (e.get("cfg") or {}).get("b") or e.get("b"))      # adam_star.py keeps its batch size in the configuration
    p._seconds = e.get("limit") or p._seconds
    GRID[:] = [x - 1e-9 for x in grid]
    w0, c0 = time.perf_counter(), time.process_time()
    if e["stack"] == "numpy":
        budget = e.get("budget") or BUDGET_OF.get(e["method"], BUDGET)
        mod = module(method_file(e["method"]))
        p._is_ours = e["method"] in REGISTERED + (NUMPY_OURS,) or mod.SPEC.get("role") == "candidate"
        r = harness.execute(p, mod, e.get("cfg"), seed, budget=budget, stop_gap=min(targets))
        points, status = r["_rec"].points, "stopped: time limit" if hasattr(r["_rec"], "cut") else r["status"]
    else:
        fn = getattr(module(code_file(e)), e["entry"].split(":")[1])
        more = {k: v for k, v in (("budget", e.get("budget") or BUDGET), ("seconds", p._seconds), ("repeats", 1)) if k in inspect.signature(fn).parameters}
        points = [list(map(float, q[:3])) for q in fn(p, e.get("cfg"), seed, sorted(targets, reverse=True), **more)]
        status = "does not apply" if not points else "stopped: time limit" if points[-1][2] > min(targets) and points[-1][1] >= 0.9 * p._seconds else "complete"      # stats.py reads these words: a run of
                                                                                                        # Adam cut by the clock before 5 times our seconds decides nothing in seconds
    used = [time.process_time() - c0, time.perf_counter() - w0]
    GRID.clear()
    return points, status, used


def reach(points, target):
    """(seconds, passes) at the first point at or below the target, or (None, None)."""
    for q in points:
        if q[2] <= target:
            return q[1], q[0]
    return None, None


def useful(points, targets):
    """The points of a run that are stored: the first one at or below each target, and the last."""
    keep = {len(points) - 1} | {next((i for i, q in enumerate(points) if q[2] <= t), len(points) - 1) for t in targets}
    return [[r4(x) for x in points[i]] for i in sorted(keep)]


def library_fit(prob, solver, max_iter, tol=LIB_TOL):
    """(seconds, gap, iterations done) of one fit from zero (C and W from adam/bench/sklearn_ref.py)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W, it, s = sklearn_ref.fit(prob, solver, "binary" if prob.K == 2 else "multinomial", max_iter, tol, random_state=SEED)
    return s, sklearn_ref.gap(prob, W), it


def epoch_curve(prob, solver, targets, limit):
    """library_curve for sag and saga: one fit looked at after every epoch (sklearn_ref.fit_by_epoch: epoch m is the fit with limit m, bit for bit;
    command `prefix`). The seconds of this curve are those of the loop and are not used for the figures."""
    curve, spent, t0 = {}, 0.0, time.perf_counter()

    def look(m, W):
        nonlocal spent, t0
        spent += time.perf_counter() - t0
        curve[m] = [spent, sklearn_ref.gap(prob, W), m]
        t0 = time.perf_counter()
        return curve[m][1] <= min(targets) or spent > limit or not np.isfinite(curve[m][1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sklearn_ref.fit_by_epoch(prob, solver, "binary" if prob.K == 2 else "multinomial", LIB_EPOCHS, SEED, look)
    first = {t: next((m for m in curve if curve[m][1] <= t), None) for t in targets}
    keep, m = {x for x in first.values() if x} | {max(curve)}, 1
    while m < max(curve):                                      # stored at Benchopt's limits only
        keep.add(m)
        m = max(m + 1, int(LIB_RHO * m))
    return {m: curve[m] for m in keep}, first, "every target reached" if first[min(targets)] else "limit of time or iterations"


def library_curve(prob, solver, targets, limit=LIB_NEXT):
    """Fits with limits 1, 2, 3, 4, 6, 9, ... until the smallest target, then a bisection per target.
    Returns ({limit: [seconds, gap, iterations]}, {target: first limit that reaches it or None}, why it ended)."""
    if solver in ("sag", "saga"):
        return epoch_curve(prob, solver, targets, limit)
    curve, spent, m, why = {}, 0.0, 1, "every target reached"

    def fit(k):
        nonlocal spent
        if k not in curve:
            curve[k] = library_fit(prob, solver, k)
            spent += curve[k][0]
        return curve[k]

    while True:
        s, g, it = fit(m)
        if g <= min(targets):
            break
        if it < m or not np.isfinite(g):
            why = "the solver stopped by itself" if np.isfinite(g) else "not finite"
            break
        if m >= LIB_MAX_ITER or LIB_RHO * s > LIB_NEXT or spent > LIB_TOTAL:
            why = "limit of time or iterations"
            break
        m = min(LIB_MAX_ITER, max(m + 1, int(LIB_RHO * m)))
    first = {}
    for t in targets:
        hit = [k for k in sorted(curve) if curve[k][1] <= t]
        if not hit:
            first[t] = None
            continue
        hi = hit[0]
        lo = max([k for k in curve if k < hi], default=0)
        while hi - lo > 1 and spent <= LIB_TOTAL:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if fit(mid)[1] <= t else (mid, hi)
        first[t] = hi
    return curve, first, why


def library_skips(prob, solver):
    D = prob.d * (1 if prob.K == 2 else prob.K)
    if solver == "newton-cholesky" and (D > 10000 or prob.n * D ** 2 > CHOLESKY_MAX):
        return "not run: dense matrix of the second derivatives too large"
    return None


# ------------------------------------------------------------------ the machine
def pin():
    """Pins the process to one of the fastest cores (recent processors mix two kinds), the least busy one."""
    def mhz(c):
        try:
            return int(Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq").read_text()) // 1000
        except OSError:
            return 0

    def busy():
        rows = [l.split() for l in Path("/proc/stat").read_text().splitlines() if l.startswith("cpu") and l[3].isdigit()]
        return {int(r[0][3:]): sum(map(int, r[1:4])) + sum(map(int, r[6:9])) for r in rows}
    cores = sorted(os.sched_getaffinity(0))
    a = busy(); time.sleep(0.5); b = busy()
    top = max(mhz(c) for c in cores)
    best = min((c for c in cores if mhz(c) == top), key=lambda c: (b.get(c, 0) - a.get(c, 0), -c))
    os.sched_setaffinity(0, {best})
    kinds = {}                                             # processors with two kinds of cores say which core is of which kind
    for kind, name in (("fast", "cpu_core"), ("slow", "cpu_atom")):
        try:
            for w in Path(f"/sys/devices/{name}/cpus").read_text().strip().split(","):
                a, _, b = w.partition("-")
                kinds.update(dict.fromkeys(range(int(a), int(b or a) + 1), kind))
        except (OSError, ValueError):
            pass
    if kinds.get(best) == "slow":
        raise RuntimeError("the job was given slow cores only: no timing here")
    return {"core": best, "core_max_mhz": top, "core_kind": kinds.get(best, "one kind"), "cores_allowed": len(cores)}


_WA = np.random.default_rng(0).standard_normal((256, 256))
_WB = np.ones(4_000_000)


def witness():
    """Seconds of a fixed computation (products of 256 x 256 matrices, a sum over 32 MB): tells whether the machine changed speed."""
    out = []
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(10):
            _WA @ _WA
        _WB.sum()
        out.append(time.perf_counter() - t0)
    return float(np.median(out))


def machine():
    import scipy.linalg
    import sklearn
    out = {"node": hostlabel.label(), "processor": hostlabel.cpu(), "numpy": np.__version__, "scipy": scipy.__version__,
           "sklearn": sklearn.__version__}
    try:
        from threadpoolctl import threadpool_info
        out["threads"] = max((i["num_threads"] for i in threadpool_info()), default=1)
        out["blas"] = sorted({f"{i.get('internal_api')} {i.get('version')} {i.get('architecture')}" for i in threadpool_info() if i["user_api"] == "blas"})
    except ImportError:
        pass
    return out


def warm_up(entries, sparse):
    """First call of every library and of every method before any clock counts: tiny random problems, two and three classes."""
    from scipy.sparse import csr_matrix
    rng = np.random.default_rng(1)
    X = rng.standard_normal((600, 8))
    for K in (2, 3):
        p = core.Problem("warm-up", csr_matrix(X) if sparse else X, np.arange(600) % K, 1.0 / 600)
        p.set_reference(0.0, 0.0)
        for s in LIB_SOLVERS[K == 2]:
            library_fit(p, s, 2)
        for e in entries:
            try:
                run_entry(p, dict(e, b=32, budget=3, cfg=dict(e["cfg"], b=32) if (e.get("cfg") or {}).get("b", 0) > 8 else e.get("cfg")), [1e-3])      # rows.py: 1 or 8 rows, kept
            except Exception as err:                     # a configuration may not fit the tiny problem; the real run will tell
                print(f"  warm-up of {e['label']}: {type(err).__name__}: {err}", flush=True)


# ------------------------------------------------------------------ one problem
def r4(x):
    return None if x is None else float(f"{x:.5g}")


def summary(cells):
    """[(seconds, passes or iterations) or (None, None), one per seed or round] -> medians; fewer than six arrivals out of ten: not reached."""
    v = sorted((a, b) for a, b in cells if a is not None)
    ok = len(v) >= 0.6 * len(cells) - 1e-9 and v
    x = [a for a, _ in v] + [np.inf] * (len(cells) - len(v))
    return {"seconds": r4(float(np.median(x))) if ok else None, "at": r4(float(np.median([b for _, b in v]))) if ok else None, "reached": len(v),
            "each": [r4(a) for a, _ in cells]}


def timed_run(prob, e, mine, seed, first_only):
    """The first run and its repetitions for one seed. Returns {"points", "status", "wall", "reps", "spread", "first"}: points kept, with the median
    seconds; spread: largest / smallest seconds of the repetitions at the last target reached; first: first run / median of the repetitions."""
    pts, status, use = run_entry(prob, e, list(mine.values()), seed)
    if not pts:
        return {"points": [], "status": status, "wall": use[1], "use": [use], "reps": 0}
    at = {t: reach(pts, x)[1] for t, x in mine.items()}
    todo = {t: x for t, x in mine.items() if at[t] is not None}
    out = {"points": useful(pts, mine.values()), "status": status, "wall": use[1], "use": [use], "reps": 1}
    if first_only(use[1]) or not todo:
        return out
    grid = sorted({at[t] for t in todo}) if e["stack"] == "numpy" else ()
    many = []
    while len(many) < REPS or (sum(m[-1][1] for m in many) < REPS_SECONDS and len(many) < REPS_MAX):
        q, _, use = run_entry(prob, e, list(todo.values()), seed, grid)
        out["use"].append(use)
        if any(reach(q, x)[1] is None or abs(reach(q, x)[1] - at[t]) > 1e-6 for t, x in todo.items()):
            out["status"] = "NOT REPEATED: another run with the same seed did not reach a target at the same checkpoint"
            return out
        many.append(useful(q, todo.values()))
    s, first = np.array([[p[1] for p in m] for m in many]), min(reach(pts, min(todo.values()))[0], np.inf)
    k = [i for i, p in enumerate(many[0]) if p[2] <= min(todo.values())][0]
    out["points"] = [[p[0], r4(np.median(s[:, i])), *p[2:]] for i, p in enumerate(many[0])]
    if len(todo) < len(mine):                              # the last point of the first run says what was spent without reaching the other targets
        out["points"] += [useful(pts, [])[-1]] if pts[-1][0] > many[0][-1][0] else []
    out.update(reps=len(many), spread=float(s[:, k].max() / s[:, k].min()), first=float(first / np.median(s[:, k])))
    return out


def serve_all(entries, ts):
    """Entries that serve some targets only (tuned Adam): an "abs:" or "opt:" target that no entry of the same name and stack serves goes to the one chosen for the
    nearest tighter target, or for the tightest."""
    for code in sorted({(str(e.get("stack")), str(e.get("name"))) for e in entries if e.get("targets")}):
        group = [e for e in entries if e.get("targets") and (str(e.get("stack")), str(e.get("name"))) == code]
        for e in group:
            e["targets"] = [t if isinstance(t, str) else f"{t:g}" for t in e["targets"]]
        served = {ts[t]: e for e in group for t in e["targets"] if t in ts}
        for t in [t for t in ts if t[:4] in ("abs:", "opt:") and served and t not in [u for e in group for u in e["targets"]]]:
            served[max([x for x in served if x <= ts[t]], default=min(served))]["targets"].append(t)
    return entries


def time_problem(item, box, seconds=None):
    """The line of one problem. seconds: what is left of the job; the last seed is the last one that fits (at least one)."""
    begin = time.time()
    prob = load(item["problem"], item.get("lam", "main"))
    t_start, ts, dropped = time.time(), *targets_of(prob)
    sha = {}
    entries = [dict(e, b=int((e.get("cfg") or {}).get("b") or e.get("b") or prob.b)) for e in item["entries"]]
    entries = serve_all(entries, ts)
    keys = [(e["stack"], e["label"]) for e in entries]
    assert len(set(keys)) == len(keys), "two entries of a problem have the same stack and label"
    limit = limit_of(prob, len(entries))
    for e in entries:
        e.setdefault("limit", limit)
        f = code_file(e)
        for g in (f, f.with_name("_" + f.name), f.with_suffix(".c"), *(f.parent / x for x in getattr(module(f), "SOURCES", ()))):
            if g.exists():
                sha[g.name] = hashlib.sha256(g.read_bytes()).hexdigest()[:12]
    warm_up(entries, prob.sparse)
    wit, load0, rng = [witness()], os.getloadavg()[0], np.random.default_rng(0)
    got, lib, lib_rows, defaults, arrived, left_out = {k: [] for k in keys}, {}, {}, {}, [], {}
    solvers = LIB_SOLVERS[prob.K == 2] if item.get("library", True) and ts else ()
    t0 = time.time()
    for s in solvers:
        why = library_skips(prob, s)
        if why:
            lib[s] = {"note": why, "curve": []}
            continue
        best = min([c[m][0] for c, m in arrived], default=LIB_NEXT / LIB_SLOW)
        curve, first, end = library_curve(prob, s, list(ts.values()), min(LIB_NEXT, max(LIB_LONG, LIB_SLOW * best)))
        arrived += [(curve, first[min(ts.values())])] if first[min(ts.values())] else []
        lib[s] = {"note": end, "first": first, "curve": [[k, r4(v[0]), r4(v[1]), v[2]] for k, v in sorted(curve.items())]}
        lib_rows[s], defaults[s] = {t: [] for t in ts}, []
    search, t1, longest, whole, rounds = round(time.time() - t0, 1), time.time(), 0.0, 0.0, 0
    for i, seed in enumerate(SEEDS):
        if i and (time.time() - t1 + longest > LINE_SECONDS or seconds and time.time() - begin + whole > seconds - 60):      # one more seed might not fit: the line ends here, for all the methods
            break
        t2, rounds = time.time(), i + 1
        for j in rng.permutation(len(entries)):
            e, k = entries[j], keys[j]
            mine = {t: x for t, x in ts.items() if t in (e.get("targets") or ts)}
            wall = got[k][0]["wall"] if got[k] else 0.0
            if mine and k not in left_out and i < (1 if wall > HUGE else FEW if wall > LONG else len(SEEDS)):
                r = dict(timed_run(prob, e, mine, seed, lambda w: max(w, wall) > QUICK), seed=seed)
                if r["points"]:
                    got[k].append(r)
                else:
                    left_out[k] = r["status"]
        longest = max(longest, time.time() - t2)
        for s in lib_rows if i < ROUNDS else ():
            done = {}                                                      # two targets may be reached by the same limit
            for t, x in ts.items():
                m = lib[s]["first"][x]
                if i and lib_rows[s][t][0][0] and lib_rows[s][t][0][0] > LIB_LONG:
                    continue
                if m is not None and m not in done:
                    many = [library_fit(prob, s, m)[0]]
                    while sum(many) < REPS_SECONDS and len(many) < REPS_MAX:
                        many.append(library_fit(prob, s, m)[0])
                    done[m] = float(np.median(many))
                lib_rows[s][t].append((done.get(m), m))
            if i == 0 or defaults[s][0][0] < LIB_LONG:
                defaults[s].append(library_fit(prob, s, 100, 1e-4))        # scikit-learn's own default limits
        whole = max(whole, time.time() - t2)                               # the library included
        wit.append(witness())
    use = np.sum([u for v in got.values() for r in v for u in r["use"] if r["reps"]] or [[1, 1]], axis=0)
    out = {"problem": prob.name, "kind": item.get("kind", "main"), "date": time.strftime("%Y-%m-%d %H:%M:%S"), "lam": item.get("lam", "main"), "lam_value": prob.lam, "n": prob.n, "d": prob.d, "K": prob.K,
           "sparse": prob.sparse, "f0": prob.f0, "fref": prob.fref, "targets": ts, "not_certified": dropped, "seeds": rounds, "limit": r4(limit), "left_out": {k[1]: v for k, v in left_out.items()}, **box,
           "witness": [r4(x) for x in wit], "cpu_share": round(float(use[0] / use[1]), 3),
           "load": [round(load0, 2), round(os.getloadavg()[0], 2)],
           "sha": sha, "entries": []}
    out["disturbed"] = bool(max(wit) > DISTURBED * min(wit) or out["cpu_share"] < 0.97)
    for e, k in zip(entries, keys):
        v = got[k]
        if not v:
            continue
        x = {a: e.get(a) for a in ("stack", "label", "method", "entry", "b", "cfg", "name", "track", "targets", "budget") if a in e}
        x["to"] = {t: summary([reach(r["points"], ts[t]) for r in v]) for t in ts if t in (e.get("targets") or ts)}
        x.update(wall=r4(v[0]["wall"]), reps=[r["reps"] for r in v], spread=r4(max([r.get("spread", 1.0) for r in v])),
                 first=r4(float(np.median([r.get("first", 1.0) for r in v]))), runs=[{a: r[a] for a in ("seed", "status", "points")} for r in v])
        out["entries"].append(x)
    for s in lib:
        e = {"stack": "library", "label": s, "note": lib[s]["note"], "curve": lib[s]["curve"]}
        if s in lib_rows:
            e.update(to={t: summary(v) for t, v in lib_rows[s].items()}, default={
                "seconds": r4(float(np.median([v[0] for v in defaults[s]]))), "gap": r4(defaults[s][0][1]),
                                                       "iterations": defaults[s][0][2]})
        out["entries"].append(e)
    out["wall_seconds"], out["search_seconds"] = round(time.time() - t_start, 1), search
    return out


# ------------------------------------------------------------------ plans, parts, files
REGISTERED = ("grit", "ct_adam12")                         # as suite.REGISTERED; the first one is the yardstick, in every line
OURS = REGISTERED[0]
NUMPY_OURS = "ct_adam12r"                                  # the numpy program of the second registered method (suite.REFERENCE)
ADAM_ARMS = ("adam_star", "adam_metric", "adam_one", "adam_default")        # method names of the lines of adam_star.py; all are run by its function `run`
COMPILED = {k: f"adam/recognized/{f}.py:timing_entry" for k, f in (("grit", "grit"), ("ct_adam12", "ct_adam12c"), ("adam_star", "cadam"), ("rivals", "rows"), ("solvers", "solvers"))}
STANDARD = {"own_newton": "newton", "own_newton_growing": "newton_sub", "own_lbfgs": "lbfgs", "own_lbfgs_scaled": "lbfgs_d", "own_tron": "tron", "own_mm": "bohning"}      # solvers.METHODS


def chosen_entries(lines):
    """One entry for each distinct configuration of a tuned method, from its result lines, with the targets it serves (the choices for seconds; a configuration without
    a choice serves every target)."""
    chosen, budget = {}, {}
    for r in lines:
        c = r.get("choice")
        if c and c["unit"] != "seconds":
            continue
        k = json.dumps(r["cfg"], sort_keys=True)
        t = float(c["target"]) if c else None
        name = next((f"{x:g}" for x in TARGETS if t and abs(x / t - 1) < 1e-6), None)
        if c and name is None:                                   # the absolute gap of the source: served by the nearest tighter one (serve_all); 1e-9: not timed
            continue
        chosen.setdefault(k, []).extend([name] if name else [])
        far = max((x["points"][-1][0] for x in r["runs"] if x["points"]), default=0)
        budget[k] = int(max(BUDGET, budget.get(k, 0), r.get("budget_passes") or 0, np.ceil(far)))
    return [{"cfg": json.loads(k), "targets": v or None, "budget": budget[k]} for k, v in chosen.items()]


def tuned_entries(lines, name, code):
    """The compiled entries of one tuned method (an arm of Adam, a rival)"""
    out = []
    for e in chosen_entries([r for r in lines if r["method"] == name]):
        e = {"stack": "compiled", "label": name + ("@" + ",".join(e["targets"]) if e["targets"] else ""), "entry": COMPILED[code], "name": name, "track": "tuned", **e}
        out.append({a: b for a, b in e.items() if b is not None})
    return out


LAPLACE = getattr(sizes, "LAPLACE", 300)                    # largest (K - 1) d of the entry "laplace"


def variants(name):
    """{method: (its program, its fixed configuration)}: the entries of suite.VARIANT that are run on a task. grit_ramp (the first form of grit alone, described only) where grit.py chooses its second form by the sizes; laplace
    (Laplace propagation, one row per factor, a published rival without any tuning) where (K - 1) d <= LAPLACE. SWITCH: laplace is run as soon as suite.VARIANT holds "laplace": ("grit", {"engine": "laplace"})."""
    import suite
    z = suite.public_sizes(name)
    return {} if z is None else {m: v for m, v in suite.VARIANT.items() if ((z[2] - 1) * z[1] <= LAPLACE if m == "laplace" else sizes.grit_engine(*z[:3], z[4]) != v[1]["engine"])}


def refused(name):
    """{method: the reason written in its result line} for "laplace" on the other tasks."""
    import suite
    return {} if suite.public_sizes(name) is None or "laplace" in variants(name) or "laplace" not in suite.VARIANT else {
        "laplace": f"not applicable: arithmetic (K-1)^2 d^2 per row, run up to (K-1) d = {LAPLACE}"}


def make_item(name, lam="main", kind="main", methods=(), lines=None):
    """(item of the plan, what is missing). lines: the result lines of the suite (suite.every_line), read when not given. kind: "main" (everything that stands in the main
    table; on the slow problems without the rivals and the standard solvers), "published0" (the slow problems: these ones), "published1", ... (grit and `methods`)"""
    import problems
    import suite
    lines = suite.every_line(problems.meta(name)["suite"]) if lines is None else lines
    lines = [r for r in lines if r["problem"] == name and r["lam_name"] == lam and not r.get("timed")]
    absent = {r["method"]: r["error"] for r in lines if "error" in r}       # a rival that does not apply says so in its line
    lines, slow, missing = [r for r in lines if "error" not in r], is_slow(name), []
    entries = [{"stack": "compiled", "label": m, "entry": COMPILED[m], "cfg": None, "name": m} for m in (REGISTERED if kind == "main" else REGISTERED[:1])]
    if kind == "main":
        entries += [{"stack": "compiled", "label": m, "entry": COMPILED[of], "cfg": dict(cfg), "name": m, "track": "default"} for m, (of, cfg) in variants(name).items()]
        entries += [] if slow else [{"stack": "numpy", "label": NUMPY_OURS, "method": NUMPY_OURS, "cfg": None}]
        for m in ADAM_ARMS:
            got = tuned_entries(lines, m, "adam_star")
            missing += [] if got or m == "adam_metric" and not (metric_arm(name, lam) and sizes.planned(m, name)) else [m]
            entries += got + [dict({k: v for k, v in e.items() if k != "entry"}, stack="numpy", method="adam_star") for e in got if m == "adam_star" and not slow]
    if kind == "published0" or (kind == "main" and not slow):
        import rivals
        methods = rivals.MAIN
        entries += [{"stack": "compiled", "label": k, "entry": COMPILED["solvers"], "cfg": {"method": v, "repeats": 1}, "name": k, "track": "default", "budget": SOLVER_BUDGET} for k, v in STANDARD.items()]
    for m in methods:
        numpy = not m.startswith("pub_")                                    # a numpy method of the study (suite.PUBLISHED), on request
        got = [] if numpy else tuned_entries(lines, m, "rivals")
        if numpy:
            r = next((r for t in ("tuned", "default") for r in reversed(lines) if r["method"] == m and r["track"] == t), None)
            got = [{"stack": "numpy", "label": m, "method": m, "cfg": r["cfg"], "track": "tuned"}] if r else []
        missing += [] if got or m in absent or (kind in ("main", "published0") and not metric_arm(name, lam)) else [m]
        entries += got
    if any(e["stack"] == "numpy" and e["method"] not in (NUMPY_OURS, "adam_star") for e in entries):
        entries.append({"stack": "numpy", "label": NUMPY_OURS, "method": NUMPY_OURS, "cfg": None})
    gone = sorted({e["entry"] for e in entries if "entry" in e and not (ROOT / e["entry"].split(":")[0]).exists()})
    return {"problem": name, "lam": lam, "kind": kind, "library": kind == "published0" or (kind == "main" and not slow), "entries": [e for e in entries if e.get("entry") not in gone]}, missing + gone


def is_slow(name):
    """A problem where sizes.run_limit gives an hour (public sizes only)."""
    import suite
    z = suite.public_sizes(name)
    return z is not None and sizes.run_limit(*z) > sizes.RUN_SECONDS


def metric_arm(name, lam):
    """The arm adam_metric and the rivals are run on suite A at the ridge 1/n only (blocks.py)."""
    import problems
    return lam == "main" and "@" not in name and problems.meta(name)["suite"] == "cc18"


def cmd_plan(a):
    """One item per problem. A problem without a result of one of the methods is planned without it, and this is printed."""
    import problems
    plan = []
    for p in problems.expand(a.names):
        if a.lam in problems.meta(p)["lams"]:
            item, missing = make_item(p, a.lam, a.kind, a.methods.split(",") if a.methods else ())
            if missing:
                print(f"{p}: no result for {', '.join(missing)}")
            plan.append(item)
    Path(a.plan).parent.mkdir(parents=True, exist_ok=True)
    Path(a.plan).write_text(json.dumps(plan) + "\n")
    print(f"{len(plan)} problems, {sum(len(i['entries']) for i in plan)} entries: {a.plan}")


def weight(item):
    """Rough cost of a problem from public sizes (only to share the problems between jobs): one pass of a gradient method plus a constant."""
    if "weight" in item:
        return float(item["weight"])
    try:
        import problems
        x = problems.meta(item["problem"])["expected"]
        return 5e6 + float(x["n"]) * x["d"] * x["K"]
    except Exception:
        return 5e6


def part_of(plan, spec):
    """Part k of K ("k/K"): heaviest problems first, each to the lightest part. A problem is never cut."""
    if not spec:
        return plan
    k, K = map(int, spec.split("/"))
    bins, sums = [[] for _ in range(K)], [0.0] * K
    for it in sorted(plan, key=lambda i: (-weight(i), i["problem"], i.get("lam", "main"))):
        j = sums.index(min(sums))
        bins[j].append(it); sums[j] += weight(it)
    return sorted(bins[k - 1], key=weight)                  # the small ones first: a job that is cut loses the fewest problems


def read(files):
    """{(problem, lam, kind): line}. Several lines of one key: the last undisturbed one, else the last one. Never two lines mixed."""
    out = {}
    for f in files:
        f = Path(f)
        for l in (gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()).splitlines():
            try:
                r = json.loads(l)
            except json.JSONDecodeError:                   # cut by the end of a job
                continue
            k = (r["problem"], r["lam"], r.get("kind", "main")); times = out[k]["times"] + 1 if k in out else 1
            if k not in out or out[k]["disturbed"] or not r["disturbed"]:
                out[k] = r
            out[k]["times"] = times                        # how often this line was timed: said by stats.py
    return out


def write_line(f, r):
    with open(f, "a") as h:
        h.write(json.dumps(r, separators=(",", ":")) + "\n")
        h.flush()
        os.fsync(h.fileno())
    print(f"{r['problem']} {r['lam']} {r['kind']}: {r['wall_seconds']} s, witness {r['witness']}, cpu share {r['cpu_share']}"
          + (", DISTURBED" if r["disturbed"] else ""), flush=True)


def cmd_run(a):
    global METHOD_DIRS
    METHOD_DIRS = [Path(x) for x in a.methods_dir] + METHOD_DIRS
    plan = part_of(json.loads(Path(a.plan).read_text()), a.part)
    if a.problems:
        plan = [i for i in plan if i["problem"] in a.problems.split(",")]
    f = Path(a.out)
    f.parent.mkdir(parents=True, exist_ok=True)
    done = set(read([f])) if f.exists() else set()
    box = {**machine(), **pin()}
    print(json.dumps(box), flush=True)
    for item in plan:
        if (item["problem"], item.get("lam", "main"), item.get("kind", "main")) in done:
            print(item["problem"], "already in the file", flush=True)
            continue
        write_line(f, time_problem(item, box))


def cmd_submit(a):
    """One bounded batch of jobs, one per part listed in --only; it does not wait and submits nothing later."""
    for k in a.only.split(","):
        name = f"{a.name}-{k}of{a.parts}"
        cmd = [sys.executable, str(ROOT / "adam/tools/cluster.py"), "submit", "--alone", "-c", "8", "-t", str(a.minutes), "-n", name, "--mem-gb",
               str(a.mem_gb), "--max-wait", "1", "--", "python3", "adam/recognized/timing.py", "run", "--plan", a.plan, "--out",
               str(Path(a.out_dir) / f"{name}.jsonl"), "--part", f"{k}/{a.parts}"] + [x for d in a.methods_dir for x in ("--methods-dir", d)]
        r = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(name, r.stdout.strip())


# ------------------------------------------------------------------ reading
def cells(r):
    """{(stack, label): {target: median seconds}}"""
    return {(e["stack"], e["label"]): {t: v["seconds"] for t, v in e.get("to", {}).items()} for e in r["entries"]}


def cmd_table(a):
    spread, first, rounds, seeds = [], [], [], []
    for (p, lam, kind), r in read(a.files).items():
        ts = list(r["targets"])
        print(f"\n{p} (lam {lam}, {kind}; n {r['n']}, d {r['d']}, K {r['K']}); {r['processor']}, {r['node']}; {r['wall_seconds']} s in all"
              + ("; DISTURBED" if r["disturbed"] else "") + "\n\n| stack | method | " + " | ".join(ts) + " |\n|---|---|" + "---|" * len(ts))
        for e in r["entries"]:
            row = []
            for t in ts:
                v = e.get("to", {}).get(t)
                row.append("" if v is None else "-" if v["seconds"] is None else f"{v['seconds']:.3g} ({v['at']:.3g})")
                got = [x for x in v["each"] if x] if v and v["seconds"] else []
                if len(got) > 1 and e["stack"] == "library":
                    rounds.append(max(got) / min(got))
                elif len(got) > 1:
                    seeds.append(max(got) / min(got))
            print(f"| {e['stack']} | {e['label']} | " + " | ".join(row) + " |")
            if "spread" in e and max(e["reps"]) > 1:
                spread.append(e["spread"]); first.append(e["first"])
    print("\nMedian over the seeds; in brackets passes (numpy, compiled, torch) or iterations (library). '-': not reached; blank: not asked.")
    for what, x in (("repetitions of one run, largest/smallest seconds (worst seed of each entry)", spread), ("three rounds of the library, largest/smallest", rounds),
                    ("ten seeds, largest/smallest", seeds), ("first run (every checkpoint) / repetitions (few checkpoints)", first)):
        if x:
            print(f"{what}: median {np.median(x):.3f}, 90 % {np.quantile(x, .9):.3f}, max {max(x):.3f} over {len(x)}")


LEFT_OUT = {"does not apply": "not applicable: its program gives no point on these sizes (dense data only, or a limited number of unknowns)"}


def cmd_export(a):
    """README.md, Section 4: one line per (problem, lam, method, track). For the library the points are [0, seconds, gap, 0, iterations].
    "line": the same for all that was timed together."""
    n = 0
    Path(a.to).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{a.to}.{os.getpid()}"
    with open(tmp, "w") as h:
        for number, ((p, lam, kind), r) in enumerate(sorted(read(a.files).items())):
            base = {"problem": p, "lam_name": lam, "lam": r["lam_value"], "timed": True, "line": number, "kind": kind, "date": r["date"],
                    **{k: r.get(k) for k in ("n", "d", "K", "node", "processor", "core_kind", "disturbed", "times")}}
            for e in r["entries"]:
                if "to" not in e:
                    continue
                x = {**base, "stack": e["stack"], "note": e.get("note")}
                if e["stack"] == "library":
                    gaps = {k: g for k, _, g, _ in e["curve"]}
                    hit = [v for v in e["to"].values() if v["seconds"] is not None]
                    pts = [[[0.0, v["each"][i], gaps[int(v["at"])], 0.0, int(v["at"])] for v in hit if i < len(v["each"])] for i in range(ROUNDS)]
                    if not hit:                              # never arrives: the longest fit made
                        k, s, g, _ = e["curve"][-1]
                        pts = [[[0.0, s, g, 0.0, k]]]
                    x.update(method="sklearn_" + e["label"], track="default", runs=[{"seed": SEED, "points": sorted(q, key=lambda z: z[4])} for q in pts if q])
                    lines = [x]
                else:
                    stack = "" if e["stack"] == "numpy" else "_" + e["stack"]
                    x.update(method=(e.get("name") or e.get("method") or e["label"]) + stack, cfg=e["cfg"], b=e["b"], runs=e["runs"],
                             track=e.get("track") or ("default" if e["cfg"] is None else "tuned"))
                    lines = [dict(x, choice={"target": r["targets"][t], "unit": "seconds"}) for t in e["to"]] if e.get("targets") else [x]
                for y in lines:
                    h.write(json.dumps(y, separators=(",", ":")) + "\n"); n += 1
            there = {(e.get("name") or e.get("method") or e["label"]) for e in r["entries"]}
            for m, why in sorted({label.split("@")[0]: why for label, why in r.get("left_out", {}).items()}.items()):
                if m not in there:                           # its program gave no point: said in the tables of stats.py ("Not run")
                    h.write(json.dumps({**base, "stack": "compiled", "method": m + "_compiled", "track": "tuned" if m.startswith(("pub_", "adam_")) else "default", "error": LEFT_OUT.get(why, why)}, separators=(",", ":")) + "\n"); n += 1
    os.replace(tmp, a.to)
    print(f"{n} lines written")


def cmd_compare(a):
    one, two = read([a.files[0]]), read([a.files[1]])
    ratios, order = [], [0, 0]
    for k in sorted(set(one) & set(two)):
        A, B = cells(one[k]), cells(two[k])
        print(f"{k[0]}: {one[k]['processor']} ({one[k]['node']}) | {two[k]['processor']} ({two[k]['node']})")
        for t in one[k]["targets"]:
            c = [(m, A[m][t], B[m][t]) for m in A if m in B and A[m].get(t) and B[m].get(t)]
            if not c:
                continue
            q = np.array([b / x for _, x, b in c])
            c0 = np.median(q)
            ratios += list(q / c0)
            for i in range(len(c)):
                for j in range(i):
                    order[0] += (c[i][1] < c[j][1]) == (c[i][2] < c[j][2]); order[1] += 1
            print(f"  {t:>6}: job 2 / job 1, median over the methods {c0:.3f}; per method: " + ", ".join(f"{'sk-' * (m[0] == 'library')}{m[1]} {x:.2f}" for (m, _, _), x in zip(c, q)))
    r = np.array(ratios)
    print(f"ratio of a method divided by the median ratio of its problem: 5 % {np.quantile(r, .05):.3f}, 95 % {np.quantile(r, .95):.3f}, extremes "
          f"{r.min():.3f} {r.max():.3f}; pairs of methods in the same order in both jobs: {order[0]} of {order[1]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("plan")
    p.add_argument("names", nargs="+"); p.add_argument("--lam", default="main"); p.add_argument("--kind", default="main", help="main, published0, published1, ...")
    p.add_argument("--plan", required=True); p.add_argument("--methods", default="", help="kind published1, ...: names of rivals.OTHERS or of numpy methods")
    p = sub.add_parser("run")
    p.add_argument("--plan", required=True); p.add_argument("--out", required=True); p.add_argument("--part"); p.add_argument("--problems")
    p.add_argument("--methods-dir", action="append", default=[])
    p = sub.add_parser("submit")
    p.add_argument("--plan", required=True); p.add_argument("--name", required=True); p.add_argument("--parts", type=int, required=True)
    p.add_argument("--only", required=True); p.add_argument("--minutes", type=int, default=110); p.add_argument("--mem-gb", type=int, default=12)
    p.add_argument("--out-dir", default="adam/results/recognized/timing/jobs"); p.add_argument("--methods-dir", action="append", default=[])
    for x in ("table", "compare", "export"):
        p = sub.add_parser(x); p.add_argument("files", nargs="+")
    p.add_argument("--to", default=str(OUT / "timing.jsonl"))
    a = ap.parse_args()
    {"plan": cmd_plan, "run": cmd_run, "submit": cmd_submit, "table": cmd_table, "compare": cmd_compare, "export": cmd_export}[a.what](a)


if __name__ == "__main__":
    main()
