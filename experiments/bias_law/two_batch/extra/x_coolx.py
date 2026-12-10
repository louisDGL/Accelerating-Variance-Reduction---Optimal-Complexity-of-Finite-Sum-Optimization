"""Complementary run "coolx" of the two-batch study (10 December 2026, evening): is "no consistent gain under Muon's
geometric cooldown" a property of the benchmark class, or of the one instance that was run?

What the note says today (phase C, tb_merge.merge_cool): on ONE instance of the talk's 8 x 40 ridge least-squares
benchmark "ls-cond", with ten evaluation seeds, R2 ends at 1.16, 0.63, 0.95 times the squared error of Muon at batch 2b
for b = 8, 16, 32 and R1 at 1.25, 0.90, 1.57.

Design, fixed before any result.
  Instance. phaseC_cooldown.SPEC = common.spec("ls", 200, 40, 8, 1e4, 2.0): its field "seed" (default 0) is the seed
  of lab.problems.make_matrix_ls (np.random.default_rng(seed) draws the inputs, the planted matrix and the noise).
  Instance k is the same specification with seed = k, as muon/experiments/exp_M8_dataseeds.py draws its other
  "ls-cond" instances; k = 0 is the talk's instance. phaseC_cooldown.run reads the module-level SPEC at each call:
  run_one replaces it for the time of one task and puts the original back (no existing file is edited).
  Part (i), "grid": instances k = 1..15; the grid and protocol of the main phase "Ccool2" (tb_slurm.plan_Ccool):
  methods muon_b, muon_2b, R1, R2, saga_muon on the 9 x 7 grid of (q, lr0), saga_euclid on its 11 constants c,
  b in (8, 16, 32), 300 passes, seeds 10..19 to select the cell of each method and 20..29 to report it.
  Part (ii), "talk": instance 0, the cells already selected in phaseC_cooldown.json for muon_2b, R1, R2 at each b
  (constant TALK_CELLS, checked against the file), 100 fresh seeds 200..299.
  A task is (part, instance, method, b, seed, passes, cells): one random stream, all the cells of the grid (the main
  phase uses the same stream in every cell of a method, batch size and seed: common random numbers along the grid).
  Streams. phaseC_cooldown.run seeds with SeedSequence([s, method id, b]). Here s = 1000 k + seed: k = 0 gives the
  main's own streams for seeds 10..29 (used by the replay only, never planned) and new ones for seeds 200..299;
  k >= 1 gives s >= 1010, used nowhere else. No two tasks share a stream; methods are not paired.
  Arithmetic. The products and the SVD go through OpenBLAS (0.3.18, bundled with numpy 1.22), which picks its
  kernels from the processor: "Prescott" (its generic fallback) on the nodes of the main phase, "Haswell" on other
  machines of the cluster. The two round differently: a run differs by 1e-16 to 1e-10 relative in a cell whose steps
  die out and by up to tens of percent in a cell whose steps do not (q = 1, lr0 = 10), where a rounding error grows.
  So that a task gives the same bits on every machine, and the bits of the main phase, run_one computes under the
  Prescott kernels on one thread: directly if the process already does (OPENBLAS_CORETYPE=PRESCOTT and
  OPENBLAS_NUM_THREADS=1 in the environment of the pool), otherwise in a helper process started with these variables
  (one per shard, fed through a pipe). If the helper cannot be started the task is computed in place and marked;
  finalize counts the kernels that were used.

Statistics (finalize). The quantity is the one of phase C: ||W - W_*||_F^2 / ||W_0 - W_*||_F^2 at the last iterate of
a run; medians over seeds. Nothing is pooled over chains, so there is no noise floor of a pooled bias here.
  Per instance and b: the cell selected for each method (smallest median over the selection seeds, first cell in
  increasing (q, lr0) on a tie: the rule of tb_merge.merge_cool, re-implemented in summarize() because merge_cool
  cannot be called without rewriting the main result file; the replay below shows the two agree), whether it is on an
  edge of the grid, median, minimum, maximum over the evaluation seeds; ratios R2 / Muon(2b) and R1 / Muon(2b) of the
  evaluation medians with a bootstrap standard error and 95 % percentile interval (10000 resamplings of the
  evaluation seeds, the two methods resampled independently); the better of R1 and R2 chosen on the SELECTION seeds
  ("best_select") and on the evaluation medians ("best_oracle", optimistic); medians of SAGA+Muon and SAGA.
  Across the instances (the talk's included, from the 19560 runs stored in phaseC_cooldown.json with six significant
  digits; an instance with a missing task at a batch size is left out at that batch size and listed): median, minimum,
  maximum, geometric mean (with a Student interval over the instances) of each ratio; number of instances where the
  method is better than Muon(2b) (ratio < 1), the number where it is better or worse by more than two bootstrap
  standard errors of the log ratio, and the exact two-sided sign test. The bootstrap standard error of an instance
  is that of its evaluation seeds with the selected cells held fixed (the choice of the cell is not resampled);
  "seed_noise_share" = mean of its square / variance over the instances of the log ratio says how much of the
  spread over the instances (hence of the minimum and the maximum) can be seed noise.
  Decision rule: "consistent gain at b" = better on more instances than not AND sign test below 0.05 / 3 (Bonferroni
  over the three batch sizes; with 16 instances: at least 14); "consistent loss" likewise. Also stored with 0.05.
  The question was raised by the ratios of the talk's instance, so a test that counts that instance is not a
  confirmation: the same statistics and the same rule over the instances of this run ALONE (with 15: at least 13)
  are stored under "across_new_instances" and "verdict_new_instances" (macros ...New...).
  Part (ii): ratio of medians on the fresh seeds with a 95 % bootstrap percentile interval, the probability that a
  run of R2 (R1) ends below a run of Muon(2b) (Mann-Whitney U / (n m), ties one half) with its bootstrap interval,
  and the ratio of means (x_common.mean_se, delta method).

Validation (--validate, about one minute; written to coolx_validation.json and copied into coolx.json).
  (a) instance: the specification of k = 0 is phaseC_cooldown.SPEC; that of k is common.spec(..., seed=k).
  (b) replay of runs: run_one on instance 0, after a task on another instance, for tasks of the main plan (every
      method, the three batch sizes, selection and evaluation seeds, three cells each, one of them with steps that
      do not die out): "final" and "min" equal to the values stored in results/bias_law/two_batch/shards/Ccool2/ to
      the last bit. Then, in the validating process itself: tb_slurm.run_cool, the main's own entry point, gives the
      same bits as this module's in-place computation after tasks on other instances (the default path is
      unchanged), and the stored bits when the process uses the Prescott kernels; under other kernels the
      differences to the stored values are listed (the paragraph "Arithmetic" above, to the digit).
      Run it twice to cover both paths: as is, and with OPENBLAS_CORETYPE=PRESCOTT.
  (c) replay of the statistics: summarize() on the main shards gives the "summary" of phaseC_cooldown.json exactly;
      on the rounded runs of that file it selects the same cells (medians within 1e-5 relative) and the report gives
      the ratios printed in the note.
  (d) determinism and memory: one task run twice gives identical arrays; peak resident memory of the process.
  Checks (c, on the JSON) and the comparison of TALK_CELLS with the file are repeated at each finalize.

Cost. 6300 tasks, 294300 runs of 300 passes: 24 core-hours at the speed of the node of the main phase (seconds
per run stored in its shards); on a machine like the login machine 4 to 5.3 times more with one process per core
and 7.4 times more with one process per hardware thread (measured, constants below: 178 core-hours at the bound
SLOW, above the ceiling of 150). Shards of 1.7 minutes (12.7 at that bound), about 70 MB per process.
The run itself (2026-12-10, 19:28 to 19:40, ten nodes of 16 to 28 cpus, one pool of as many workers per node) cost
27.7 core-hours, 1.17 times the prediction; its longest shard took 3.5 minutes (constant RUN).
To spend less: shorten INSTANCES from its end before the first shard is computed (the shards of the other instances
keep their indices); once started, stop the pool: finalize leaves out the instances with a missing task and says
so. The plan (tasks) must not change any more: the shards of the run exist.

Usage (from the study directory; OPENBLAS_CORETYPE=PRESCOTT OPENBLAS_NUM_THREADS=1 in the environment of the pool
spare the helper):
    python3 extra/x_pool.py pool --names coolx --workers W [--smoke]     the computation (one pool per node)
    python3 extra/x_coolx.py --plan [--smoke]                            shards, tasks, estimated core-hours
    python3 extra/x_coolx.py --validate                                  the replay above (also under OPENBLAS_CORETYPE=PRESCOTT)
    python3 extra/x_coolx.py --finalize [--smoke]                        statistics from the finished shards
Outputs (results/bias_law/two_batch/extra/): coolx_parts[_smoke]/ (one file per shard), coolx.json (statistics),
coolx_grids.json (every cell of every instance), coolx_macros.json, coolx_validation.json; with --smoke:
coolx_smoke.json, coolx_smoke_grids.json, coolx_smoke_macros.json.
"""
import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import x_common as XC  # noqa: E402
import x_pool as XP  # noqa: E402
import tb_slurm as T  # noqa: E402   (grid, seeds and batch sizes of the main phase "Ccool2")

NAME = "coolx"
PREFIX = "Xcoolx"
SEED = 20261210                                   # bootstrap streams only: SeedSequence([SEED, 9, kind, instance, b, pair])
TALK = 0                                          # instance seed of the talk's instance (default of common.spec)
INSTANCES = tuple(range(1, 16))                   # the 15 other instances
METHODS = T.C_COOL + ("saga_euclid",)             # muon_b, muon_2b, R1, R2, saga_muon, saga_euclid
BATCHES = T.C_BATCHES                             # (8, 16, 32)
GRID = tuple((q, lr0) for q in T.C_QS for lr0 in T.C_LR0S)        # 63 cells
CGRID = tuple((1.0, c) for c in T.C_CS)                           # 11 constants of Euclidean SAGA (q is not used)
SELECT, EVAL = T.C_SELECT, T.C_EVAL               # seeds 10..19 and 20..29
PASSES = T.C_PASSES                               # 300
FRESH = tuple(range(200, 300))                    # part (ii): fresh evaluation seeds on the talk's instance
COMPARE = ("muon_2b", "R1", "R2")
# cells selected by the main phase on the talk's instance (phaseC_cooldown.json, "summary", "best"); checked at
# each finalize and by --validate. Constants, so that the plan does not depend on a file.
TALK_CELLS = {("muon_2b", 8): (0.98, 3.0), ("R1", 8): (0.99, 0.1), ("R2", 8): (0.99, 0.1),
              ("muon_2b", 16): (0.98, 3.0), ("R1", 16): (0.99, 1.0), ("R2", 16): (0.99, 1.0),
              ("muon_2b", 32): (0.98, 3.0), ("R1", 32): (0.99, 1.0), ("R2", 32): (0.99, 1.0)}
NOTE_RATIOS = {("R2", 8): "1.16", ("R2", 16): "0.63", ("R2", 32): "0.95",          # the note (analyze.py, CratioR...)
               ("R1", 8): "1.25", ("R1", 16): "0.90", ("R1", 32): "1.57"}
AT_PASS = (10, 30, 100, 200, 300)
NBOOT = 10000
WORD = {8: "Eight", 16: "Sixteen", 32: "Thirtytwo"}

# Seconds of one run of 300 passes (one cell, one seed), per method and batch size: means over the 19560 runs of the
# main phase "Ccool2" (field "seconds" of its shards, which name one host: a node of 28 cpus with 28 workers according
# to its Slurm log, 2026-12-10 morning).
SEC_PER_RUN = {("muon_b", 8): 0.490, ("muon_b", 16): 0.257, ("muon_b", 32): 0.136,
               ("muon_2b", 8): 0.308, ("muon_2b", 16): 0.160, ("muon_2b", 32): 0.088,
               ("R1", 8): 0.470, ("R1", 16): 0.243, ("R1", 32): 0.128,
               ("R2", 8): 0.627, ("R2", 16): 0.325, ("R2", 32): 0.169,
               ("saga_muon", 8): 0.579, ("saga_muon", 16): 0.305, ("saga_muon", 32): 0.160,
               ("saga_euclid", 8): 0.193, ("saga_euclid", 16): 0.110, ("saga_euclid", 32): 0.065}
# Timed on the login machine, 2026-12-10 19:05-19:17 (8 cores / 16 threads held at 0.8-1.2 GHz by its governor, shared,
# load 4 to 9, nice 19): [seconds measured, seconds predicted by SEC_PER_RUN]. It is 3.2 to 5.3 times slower than the
# node of the main phase with at most one process per core, and 7.4 times with two processes on the two hardware
# threads of one core (the three entries "review", timed 19:33-19:38 with taskset; a pool of 16 workers on such a
# node is in that case).
MEASURED = {"review: 21 of the 63 cells of a task R2 b=8, helper under Prescott kernels": [53.6, 13.2],
            "review: 6 cells of R2 b=8, two processes on two cores (each)": [15.3, 3.8],
            "review: 6 cells of R2 b=8, two processes on the two threads of one core (each)": [27.8, 3.8],
            "full task R2 b=8 (63 cells), Haswell kernels": [158.5, 39.5],
            "full task muon_2b b=32 (63 cells), Haswell kernels": [21.2, 5.5],
            "full task muon_2b b=32 (63 cells), Prescott kernels": [27.5, 5.5],
            "full task muon_b b=8 (63 cells), Prescott kernels": [150.1, 30.9],
            "full task saga_muon b=16 (63 cells), Prescott kernels": [87.9, 19.2],
            "full task saga_euclid b=8 (11 cells), Prescott kernels": [10.0, 2.1],
            "full task R1 b=32 (63 cells), Prescott kernels": [42.7, 8.1],
            "one run muon_2b b=32 q=0.98 lr0=3 seed 27, Prescott": [0.377, 0.077],
            "one run R2 b=8 q=0.99 lr0=0.1 seed 21, Prescott": [2.525, 0.704],
            "one run saga_muon b=16 q=0.8 lr0=0.3 seed 13, Prescott": [1.282, 0.361],
            "one run saga_euclid b=8 c=0.25 seed 21, Prescott": [1.056, 0.333]}
SLOW = 7.5                                        # above the largest measured ratio (7.4, one process per hardware thread;
#                                                   it was 5.5 before that measurement): bound of the cost and of a shard
SHARD_SECONDS = 100.0                             # target of one shard of part (i) at the speed of SEC_PER_RUN: 1.7 min on
#                                                   the node of the main phase, 12.7 min on a machine SLOW times slower
# The run itself, read in its 858 shards (2026-12-10, 19:28:40 to 19:40:04; ten nodes of 16 to 28 cpus, as many
# workers as cpus): seconds of all the shards, the prediction of SEC_PER_RUN for them, the longest shard, and the
# smallest and largest over the nodes of the median ratio (seconds of a shard / its prediction).
RUN = {"date": "2026-12-10 19:28-19:40", "nodes": 10, "shards": 858, "shard_seconds": 99633.0,
       "predicted_seconds": 85477.0, "longest_shard_seconds": 207.0, "node_ratio_min_max": [0.87, 1.95]}
REF_CORE = "Prescott"                             # OpenBLAS kernels of the main phase; every task is computed under them


# ----------------------------------------------------------------------------------------------------------------------
# plan
# ----------------------------------------------------------------------------------------------------------------------
def design(smoke=False):
    if smoke:
        return {"instances": (1, 2), "batches": (8, 32), "select": SELECT[:2], "eval": EVAL[:3], "passes": 3,
                "fresh": FRESH[:6], "talk_shards": 1, "shard_seconds": 6.0}
    return {"instances": INSTANCES, "batches": BATCHES, "select": SELECT, "eval": EVAL, "passes": PASSES,
            "fresh": FRESH, "talk_shards": 3, "shard_seconds": SHARD_SECONDS}


def est_seconds(task):
    """Predicted seconds of a task on one core of a node of the main phase (SEC_PER_RUN, proportional to the number
    of passes and of cells)."""
    part, inst, method, b, seed, passes, cells = task
    return len(cells) * SEC_PER_RUN[(method, b)] * passes / PASSES


def _pack(tasks, target):
    """Balanced shards: tasks by decreasing predicted cost, each to the least loaded shard (deterministic)."""
    cost = [est_seconds(t) for t in tasks]
    nb = max(1, int(math.ceil(sum(cost) / target)))
    load, bins = [0.0] * nb, [[] for _ in range(nb)]
    for i in sorted(range(len(tasks)), key=lambda i: (-cost[i], i)):
        j = min(range(nb), key=lambda j: (load[j], j))
        bins[j].append(i); load[j] += cost[i]
    return [[tasks[i] for i in sorted(bn)] for bn in bins if bn]


def tasks(smoke=False):
    """The shards: part (ii) first, then part (i) instance by instance (a lost shard touches one instance; instances
    appended to or removed from the end of INSTANCES leave the other shards and their indices as they are)."""
    D = design(smoke)
    talk = [("talk", TALK, m, b, s, D["passes"], (TALK_CELLS[(m, b)],))
            for s in D["fresh"] for b in D["batches"] for m in COMPARE]
    per = int(math.ceil(len(D["fresh"]) / D["talk_shards"])) * len(D["batches"]) * len(COMPARE)
    shards = [talk[i:i + per] for i in range(0, len(talk), per)]
    for inst in D["instances"]:
        ts = [("grid", inst, m, b, s, D["passes"], CGRID if m == "saga_euclid" else GRID)
              for b in D["batches"] for m in METHODS for s in D["select"] + D["eval"]]
        shards += _pack(ts, D["shard_seconds"])
    for sh in shards:                              # the main's own streams (instance 0, seeds 10..29) are never planned
        for t in sh:
            assert 0 <= t[4] < 1000 and not (t[1] == TALK and t[4] in T.C_SEEDS), t
    return shards


def algo_seed(inst, seed):
    """Seed given to phaseC_cooldown.run (its stream is SeedSequence([this, method id, b]))."""
    assert 0 <= seed < 1000 and inst >= 0
    return 1000 * inst + seed


def instance_spec(PC, base, inst):
    """Specification of instance `inst`: the main's with its "seed" field replaced (inst = 0: the main's itself)."""
    return dict(base, seed=int(inst))


_BASE_SPEC = None                                  # phaseC_cooldown.SPEC as the module defines it (read once)
_CORE = False                                      # kernel family of this process (False: not read yet)
_THREADS = None                                    # number of threads of its OpenBLAS (None: unknown)
_HELPER = None                                     # helper process under the reference kernels (one per process)


def blas_core():
    """Kernel family of the OpenBLAS loaded by numpy in this process ("Prescott", "Haswell", ...), None if unknown."""
    global _CORE, _THREADS
    if _CORE is False:
        _CORE = None
        try:
            import ctypes
            np.linalg.svd(np.eye(2))                                  # the library is loaded
            with open("/proc/self/maps") as fh:
                libs = sorted({ln.split()[-1] for ln in fh if "openblas" in ln.lower()})
            for lib in libs:
                L = ctypes.CDLL(lib)
                for sym in ("openblas_get_num_threads64_", "openblas_get_num_threads"):
                    if hasattr(L, sym):
                        _THREADS = int(getattr(L, sym)())
                        break
                for sym in ("openblas_get_corename64_", "openblas_get_corename"):
                    if hasattr(L, sym):
                        f = getattr(L, sym); f.restype = ctypes.c_char_p
                        _CORE = f().decode()
                        return _CORE
        except Exception:
            pass
        try:
            import threadpoolctl
            info = [d for d in threadpoolctl.threadpool_info() if d.get("internal_api") == "openblas"]
            if info:
                _CORE, _THREADS = info[0].get("architecture"), info[0].get("num_threads")
        except Exception:
            pass
    return _CORE


def reference_arithmetic():
    """True if this process computes as the main phase did: Prescott kernels, one thread."""
    return blas_core() == REF_CORE and _THREADS == 1


def _compute(task):
    """One stream on one instance, in this process: every cell of `cells` through phaseC_cooldown.run, unchanged."""
    global _BASE_SPEC
    import phaseC_cooldown as PC
    part, inst, method, b, seed, passes, cells = task
    if _BASE_SPEC is None:
        _BASE_SPEC = dict(PC.SPEC)
    t0 = time.time()
    n = len(cells)
    out = {"part": part, "inst": inst, "method": method, "b": b, "seed": seed, "algo_seed": algo_seed(inst, seed),
           "passes": passes, "cells": tuple(cells), "final": np.full(n, np.nan), "min": np.full(n, np.nan),
           "passes_done": np.full(n, np.nan), "at_pass": np.full((n, len(AT_PASS)), np.nan), "errors": 0,
           "blas_core": blas_core(), "blas_threads": _THREADS, "delegated": False}
    PC.SPEC = instance_spec(PC, _BASE_SPEC, inst)
    try:
        prob = PC.C.problem(PC.SPEC)
        out.update(instance=PC.C.spec_tag(PC.SPEC), lam=float(prob.lam), R2=float(prob.R2),
                   D0=float(np.sum(prob.W_star ** 2)))
        for i, (q, lr0) in enumerate(cells):
            try:
                r = PC.run((method, b, q, lr0, out["algo_seed"], passes))
            except np.linalg.LinAlgError:          # an SVD that did not converge: counted, the cell is read as +inf
                out["errors"] += 1
                continue
            out["final"][i], out["min"][i], out["passes_done"][i] = r["final"], r["min"], r["passes_done"]
            for j, p in enumerate(AT_PASS):
                out["at_pass"][i, j] = r["at_pass"].get(str(p), np.nan)
            out["steps"] = r["steps"]
    finally:
        PC.SPEC = _BASE_SPEC                       # the module is left as it was found
    out["seconds"] = time.time() - t0
    return out


def _delegate(task):
    """The task computed by the helper process of this process, which runs under the reference kernels."""
    global _HELPER
    if _HELPER is None or _HELPER.poll() is not None:
        env = dict(os.environ, OPENBLAS_CORETYPE=REF_CORE.upper(), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        _HELPER = subprocess.Popen([sys.executable, os.path.join(HERE, f"x_{NAME}.py"), "--serve"], env=env,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    pickle.dump(tuple(task), _HELPER.stdin, protocol=4)
    _HELPER.stdin.flush()
    r = pickle.load(_HELPER.stdout)
    if isinstance(r, str):                         # the helper raised: its traceback
        raise RuntimeError(r)
    if r["blas_core"] != REF_CORE or r["blas_threads"] != 1:
        raise RuntimeError(f"helper under {r['blas_core']!r} kernels, {r['blas_threads']!r} thread(s)")
    return r


def serve():
    """Helper process (started by _delegate with OPENBLAS_CORETYPE set): tasks in on stdin, results out on stdout."""
    import traceback
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                  # whatever is printed goes to stderr, not into the stream of results
    inp = sys.stdin.buffer
    while True:
        try:
            task = pickle.load(inp)
        except EOFError:                           # the parent has finished or gone
            return
        try:
            r = _compute(task)
        except Exception:
            r = traceback.format_exc()
        pickle.dump(r, out, protocol=4)
        out.flush()


def close_helper():
    global _HELPER
    if _HELPER is not None:
        try:
            _HELPER.stdin.close()
            _HELPER.wait(timeout=30)
        except Exception:
            _HELPER.kill()
        _HELPER = None


def run_one(task):
    """One task, under the reference kernels and one thread whatever the machine and its environment (see
    "Arithmetic" in the module docstring)."""
    if reference_arithmetic():
        return _compute(task)
    core = f"{blas_core()}, {_THREADS} thread(s)"
    t0 = time.time()
    try:
        r = _delegate(task)
    except Exception as ex:                        # no helper on this node: computed in place, and marked
        close_helper()
        r = _compute(task)
        r["delegation_error"] = f"{type(ex).__name__}: {ex}"[-2000:]
        return r
    r["delegated"], r["delegated_from"], r["seconds_with_helper"] = True, core, time.time() - t0
    return r


# ----------------------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------------------
def _fin(v):
    v = np.asarray(v, dtype=float)
    return np.where(np.isfinite(v), v, np.inf)


def summarize(res, select, evals, methods=METHODS):
    """Selection and report of tb_merge.merge_cool on rows {method, b, q, lr0, seed, final}: same cells in the same
    order, same statistics, same rule (smallest median over the selection seeds, first cell on a tie), same edges."""
    by = {}
    for r in res:
        by.setdefault((r["b"], r["method"]), {}).setdefault((r["q"], r["lr0"]), []).append(r)
    summ = []
    for b in sorted({k[0] for k in by}):
        for m in methods:
            if (b, m) not in by:
                continue
            cells = []
            for (q, lr0) in sorted(by[(b, m)]):
                rc = by[(b, m)][(q, lr0)]
                vs = _fin([r["final"] for r in rc if r["seed"] in select])
                v = _fin([r["final"] for r in rc if r["seed"] in evals])
                if len(vs) == 0 or len(v) == 0:                       # as merge_cool: a single set of seeds
                    vs = v = _fin([r["final"] for r in rc])
                cells.append({"q": q, "lr0": lr0, "median": float(np.median(v)), "min": float(v.min()),
                              "max": float(v.max()), "seeds": int(len(v)), "select_median": float(np.median(vs)),
                              "select_seeds": int(len(vs))})
            best = min(cells, key=lambda c: c["select_median"])
            qs = sorted({c["q"] for c in cells}); ls = sorted({c["lr0"] for c in cells})
            best = dict(best, on_edge_q=bool(len(qs) > 1 and best["q"] in (qs[0], qs[-1])),
                        on_edge_lr0=bool(best["lr0"] in (ls[0], ls[-1])))
            summ.append({"method": m, "b": b, "best": best, "grid": cells})
    return summ


def _none_inf(summ):
    """The JSON form of merge_cool: non-finite statistics become None."""
    for e in summ:
        for c in e["grid"] + [e["best"]]:
            for k in ("median", "min", "max", "select_median"):
                c[k] = c[k] if np.isfinite(c[k]) else None
    return summ


def _rng(*tag):
    return np.random.default_rng(np.random.SeedSequence([SEED, 9] + [int(t) for t in tag]))


def boot_ratio(num, den, tag, nboot=NBOOT):
    """Ratio of the medians of two independent samples (final squared errors of two methods over seeds), with a
    bootstrap standard error (of the ratio and of its logarithm) and a 95 % percentile interval."""
    num, den = _fin(num), _fin(den)
    out = {"n_num": int(len(num)), "n_den": int(len(den)), "ratio": None, "se": None, "log_se": None, "lo": None,
           "hi": None, "boot": nboot}
    if len(num) == 0 or len(den) == 0:
        return out
    mn, md = float(np.median(num)), float(np.median(den))
    if not (np.isfinite(mn) and np.isfinite(md) and md > 0):
        return out
    out["ratio"] = mn / md
    if not (np.isfinite(num).all() and np.isfinite(den).all()) or min(len(num), len(den)) < 2:
        return out                                 # a run that overflowed: the median stands, no bootstrap
    rng = _rng(*tag)
    a = np.median(num[rng.integers(0, len(num), (nboot, len(num)))], axis=1)
    c = np.median(den[rng.integers(0, len(den), (nboot, len(den)))], axis=1)
    rb = a / c
    out.update(se=float(rb.std(ddof=1)), log_se=float(np.log(rb).std(ddof=1)),
               lo=float(np.percentile(rb, 2.5)), hi=float(np.percentile(rb, 97.5)))
    return out


def prob_below(num, den):
    """Probability that a run of `num` ends below a run of `den` (Mann-Whitney U / (n m), ties count one half)."""
    num, den = _fin(num), np.sort(_fin(den))
    hi = np.searchsorted(den, num, side="right"); lo = np.searchsorted(den, num, side="left")
    return float(((len(den) - hi).sum() + 0.5 * (hi - lo).sum()) / (len(num) * len(den)))


def boot_prob(num, den, tag, nboot=NBOOT):
    num, den = _fin(num), _fin(den)
    out = {"p": None, "se": None, "lo": None, "hi": None, "n_num": int(len(num)), "n_den": int(len(den)), "boot": nboot}
    if len(num) < 2 or len(den) < 2:
        return out
    rng = _rng(*tag)
    ia = rng.integers(0, len(num), (nboot, len(num))); ic = rng.integers(0, len(den), (nboot, len(den)))
    pb = np.array([prob_below(num[ia[i]], den[ic[i]]) for i in range(nboot)])
    out.update(p=prob_below(num, den), se=float(pb.std(ddof=1)), lo=float(np.percentile(pb, 2.5)),
               hi=float(np.percentile(pb, 97.5)))
    return out


def sign_test(k, n):
    """Exact two-sided sign test: probability, under a fair coin, of a count at least as far from n/2 as k."""
    if n == 0:
        return None
    return float(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2.0 ** n))


PAIR = {"R2": 0, "R1": 1, "best_select": 2}


def instance_report(rows, inst, D, kind=0):
    """Statistics of one instance from its rows {method, b, q, lr0, seed (10..29), final}. Returns (report, grids)."""
    summ = summarize(rows, D["select"], D["eval"])
    S = {(e["method"], e["b"]): e for e in summ}
    at = {}
    for r in rows:
        at[(r["method"], r["b"], r["q"], r["lr0"], r["seed"])] = r["final"]
    seeds_have = {}
    for r in rows:
        seeds_have.setdefault((r["method"], r["b"]), set()).add(r["seed"])
    rep, grids = {}, {}
    for b in D["batches"]:
        rec = {"methods": {}, "complete": True}
        ev = {}
        for m in METHODS:
            want = set(D["select"]) | set(D["eval"])
            ncell = len(CGRID if m == "saga_euclid" else GRID)
            e = S.get((m, b))
            full = bool(e is not None and seeds_have.get((m, b), set()) >= want and len(e["grid"]) == ncell
                        and all(c["seeds"] == len(D["eval"]) and c["select_seeds"] == len(D["select"]) for c in e["grid"]))
            if m in COMPARE and not full:
                rec["complete"] = False
            if e is None:
                rec["methods"][m] = None
                continue
            best = e["best"]
            ev[m] = _fin([at[(m, b, best["q"], best["lr0"], s)] for s in D["eval"] if (m, b, best["q"], best["lr0"], s) in at])
            order = sorted(c["select_median"] for c in e["grid"])
            rec["methods"][m] = dict(best, complete=full, eval=ev[m].tolist(),
                                     runner_up_over_best=(order[1] / order[0] if len(order) > 1 and order[0] > 0 else None))
            grids[f"{m}__b{b}"] = {"cells": [[c["q"], c["lr0"]] for c in e["grid"]],
                                   "select_median": [float(f"{c['select_median']:.6g}") for c in e["grid"]],
                                   "median": [float(f"{c['median']:.6g}") for c in e["grid"]]}
        if all(m in ev for m in COMPARE):
            for key in ("R2", "R1"):
                rec[f"ratio_{key}"] = boot_ratio(ev[key], ev["muon_2b"], (kind, inst, b, PAIR[key]))
                rec[f"prob_{key}_below"] = prob_below(ev[key], ev["muon_2b"]) if len(ev[key]) and len(ev["muon_2b"]) else None
            pick = min(("R1", "R2"), key=lambda m: S[(m, b)]["best"]["select_median"])    # chosen on the selection seeds
            rec["best_select"] = pick
            rec["ratio_best_select"] = boot_ratio(ev[pick], ev["muon_2b"], (kind, inst, b, PAIR["best_select"]))
            r1, r2 = rec["ratio_R1"]["ratio"], rec["ratio_R2"]["ratio"]
            rec["ratio_best_oracle"] = {"ratio": None if r1 is None or r2 is None else min(r1, r2)}
        else:
            rec["complete"] = False
        rep[str(b)] = rec
    return rep, grids


def across(reports, b, key):
    """Statistics over the instances that are complete at batch size b, for the ratio `key` to Muon(2b)."""
    use = [(i, rp[str(b)][f"ratio_{key}"]) for i, rp in sorted(reports.items())
           if rp[str(b)]["complete"] and rp[str(b)].get(f"ratio_{key}", {}).get("ratio") is not None]
    out = {"instances": [i for i, _ in use], "n": len(use), "ratios": [x["ratio"] for _, x in use]}
    if not use:
        return out
    r = np.array(out["ratios"])
    better, worse = int((r < 1).sum()), int((r > 1).sum())
    n_dec = better + worse                          # ties (ratio exactly 1) are left out of the sign test
    out.update(median=float(np.median(r)), min=float(r.min()), max=float(r.max()),
               argmin=int(out["instances"][int(r.argmin())]), argmax=int(out["instances"][int(r.argmax())]),
               better=better, worse=worse, sign_p=sign_test(better, n_dec))
    lg = np.log(r)
    out["geo_mean"] = float(np.exp(lg.mean()))
    if len(r) > 1:
        s = float(lg.std(ddof=1) / np.sqrt(len(r)))
        out["log_mean"], out["log_mean_se"], out["log_sd_over_instances"] = float(lg.mean()), s, float(lg.std(ddof=1))
        try:
            from scipy import stats
            tq = float(stats.t.ppf(0.975, len(r) - 1))
            out["geo_lo"], out["geo_hi"] = float(np.exp(lg.mean() - tq * s)), float(np.exp(lg.mean() + tq * s))
            out["wilcoxon_p"] = float(stats.wilcoxon(lg).pvalue) if np.any(lg != 0) else None
        except Exception as ex:                    # no scipy: the interval and the signed-rank test are left out
            out["scipy"] = repr(ex)
    if key != "best_oracle":                       # counts beyond the seed noise of each instance
        ls = np.array([x["log_se"] if x.get("log_se") is not None else np.nan for _, x in use])
        out["better_2se"] = int(np.sum(lg < -2 * ls)); out["worse_2se"] = int(np.sum(lg > 2 * ls))
        out["undecided_2se"] = int(len(r) - out["better_2se"] - out["worse_2se"])
        out["median_log_se_of_an_instance"] = float(np.nanmedian(ls)) if np.isfinite(ls).any() else None
        # share of the variance over the instances of the log ratio that the seed noise of the instances explains
        # (mean of the squared bootstrap s.e. / sample variance; near or above 1: the spread, hence the minimum and
        # the maximum, is seed noise; the s.e. holds the selected cells fixed, so the share is a lower estimate)
        out["seed_noise_share"] = (float(np.mean(ls ** 2) / lg.var(ddof=1))
                                   if len(r) > 1 and np.isfinite(ls).all() and lg.var(ddof=1) > 0 else None)
    p = out["sign_p"]
    for nm, thr in (("", 0.05 / 3), ("_uncorrected", 0.05)):
        out["consistent_gain" + nm] = bool(p is not None and p < thr and better > worse)
        out["consistent_loss" + nm] = bool(p is not None and p < thr and worse > better)
    return out


def talk_rows():
    """Rows of the talk's instance from the main result file (runs stored with six significant digits)."""
    path = os.path.join(XC.MAIN, "phaseC_cooldown.json")
    with open(path) as fh:
        pc = json.load(fh)
    cols = pc["runs_columns"]
    assert cols[:6] == ["method", "b", "q", "lr0", "seed", "final"], cols
    rows = [{"method": r[0], "b": r[1], "q": r[2], "lr0": r[3], "seed": r[4],
             "final": float("inf") if r[5] is None else r[5]} for r in pc["runs"]]
    return rows, pc


def check_main_file(rows, pc):
    """summarize() on the rounded runs of phaseC_cooldown.json against its "summary" (computed by merge_cool from the
    unrounded runs): same cells, medians within 1e-5 relative; TALK_CELLS against the file; the ratios of the note."""
    mine = {(e["method"], e["b"]): e for e in summarize(rows, tuple(pc["select_seeds"]), tuple(pc["eval_seeds"]))}
    ref = {(e["method"], e["b"]): e for e in pc["summary"]}
    same, worst = True, 0.0
    for k, e in ref.items():
        a, c = mine[k]["best"], e["best"]
        same &= (a["q"], a["lr0"], a["on_edge_q"], a["on_edge_lr0"]) == (c["q"], c["lr0"], c["on_edge_q"], c["on_edge_lr0"])
        for g1, g2 in zip(mine[k]["grid"], e["grid"]):
            same &= (g1["q"], g1["lr0"], g1["seeds"], g1["select_seeds"]) == (g2["q"], g2["lr0"], g2["seeds"], g2["select_seeds"])
            for f in ("median", "min", "max", "select_median"):
                u, v = g1[f], g2[f]
                if v is None or not np.isfinite(u):
                    same &= (v is None) == (not np.isfinite(u))
                else:
                    worst = max(worst, abs(u - v) / abs(v))
    cells = all(tuple(ref[k]["best"][f] for f in ("q", "lr0")) == TALK_CELLS[k] for k in TALK_CELLS)
    note = {f"{m}_b{b}": [f"{mine[(m, b)]['best']['median'] / mine[('muon_2b', b)]['best']['median']:.2f}", v]
            for (m, b), v in NOTE_RATIOS.items()}
    return {"same_cells_edges_counts": bool(same), "worst_relative_difference_of_a_cell_statistic": worst,
            "within_1e-5": bool(worst < 1e-5), "TALK_CELLS_match_file": bool(cells),
            "note_ratios_[mine, note]": note, "note_ratios_match": all(a == c for a, c in note.values()),
            "ok": bool(same and worst < 1e-5 and cells and all(a == c for a, c in note.values()))}


def _clean(o):
    """JSON has no infinity and no NaN: they become None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    return o


def finalize(smoke=False):
    D = design(smoke)
    tag = NAME + ("_smoke" if smoke else "")
    src = f"results/bias_law/two_batch/extra/{tag}.json"
    tks, results, missing, nsh = XP.load(NAME, smoke)
    plan = tasks(smoke)
    print(f"{tag}: {nsh - len(missing)}/{nsh} shards read, {len(results)} tasks"
          + (f"; MISSING shards {missing}: the statistics below use what exists" if missing else "; no shard missing"))
    miss_inst = sorted({t[1] for i in missing for t in plan[i] if t[0] == "grid"})
    miss_talk = sum(1 for i in missing for t in plan[i] if t[0] == "talk")
    if missing:
        print(f"  instances with a missing shard: {miss_inst or 'none'}; missing tasks of part (ii): {miss_talk}")

    # ---- part (i): the instances of this run, and the talk's from the main result file
    rows_by, info = {}, {}
    for r in results:
        if r["part"] != "grid":
            continue
        for (q, lr0), f in zip(r["cells"], r["final"]):
            rows_by.setdefault(r["inst"], []).append({"method": r["method"], "b": r["b"], "q": q, "lr0": lr0,
                                                      "seed": r["seed"], "final": float(f)})
        info.setdefault(r["inst"], {"instance": r["instance"], "lam": r["lam"], "R2": r["R2"], "W_star_norm2": r["D0"]})
    errors = int(sum(r["errors"] for r in results))
    kern = {}
    for r in results:
        kk = f"{r['blas_core']}, {r.get('blas_threads')} thread(s)"
        kern[kk] = kern.get(kk, 0) + 1
    ref = f"{REF_CORE}, 1 thread(s)"
    blas = {"reference": ref, "tasks_per_kernel": kern, "all_under_reference": set(kern) <= {ref},
            "through_helper": int(sum(bool(r["delegated"]) for r in results)),
            "helper_from": sorted({str(r.get("delegated_from")) for r in results if r["delegated"]}),
            "helper_failures": int(sum("delegation_error" in r for r in results)),
            "note": "a task not under the reference kernels is reproducible only on a machine with the same kernels"}
    print(f"  kernels: {kern}, {blas['through_helper']} task(s) through the helper, {blas['helper_failures']} helper failure(s)"
          + ("" if blas["all_under_reference"] else f"  WARNING: tasks not computed under {ref}"))
    trows, pc = talk_rows()
    main_check = check_main_file(trows, pc)
    print(f"  main result file through this code: {main_check}")
    Dt = dict(D, select=tuple(pc["select_seeds"]), eval=tuple(pc["eval_seeds"]), batches=tuple(pc["batches"]))
    reports, grids = {}, {}
    rep0, grids[str(TALK)] = instance_report(trows, TALK, Dt)
    for b in D["batches"]:
        assert str(b) in rep0, b
    reports[TALK] = rep0
    for inst in sorted(rows_by):
        reports[inst], grids[str(inst)] = instance_report(rows_by[inst], inst, D)
    acr = {str(b): {key: across(reports, b, key) for key in ("R2", "R1", "best_select", "best_oracle")}
           for b in D["batches"]}
    incomplete = {str(b): [i for i in sorted(reports) if not reports[i][str(b)]["complete"]] for b in D["batches"]}
    not_run = [i for i in D["instances"] if i not in reports]
    saga, edges = {}, []
    for b in D["batches"]:
        for m in ("saga_muon", "saga_euclid", "muon_b"):
            v = [(i, reports[i][str(b)]["methods"][m]["median"]) for i in sorted(reports)
                 if reports[i][str(b)]["methods"].get(m) and reports[i][str(b)]["methods"][m]["complete"]]
            if v:
                x = _fin([a for _, a in v])
                saga[f"{m}__b{b}"] = {"instances": [i for i, _ in v], "medians": x, "max": float(x.max()),
                                      "median": float(np.median(x)), "argmax": int(v[int(x.argmax())][0])}
        for i in sorted(reports):
            for m in METHODS:
                e = reports[i][str(b)]["methods"].get(m)
                if e and (e["on_edge_q"] or e["on_edge_lr0"]):
                    edges.append({"inst": i, "b": b, "method": m, "q": e["q"], "lr0": e["lr0"],
                                  "edge_q": e["on_edge_q"], "edge_lr0": e["on_edge_lr0"]})

    def verdict_of(A):
        return {key: {f"consistent_{w}_at{u}": [b for b in D["batches"] if A[str(b)][key].get(f"consistent_{w}{u}")]
                      for u in ("", "_uncorrected") for w in ("gain", "loss")}
                for key in ("R2", "R1", "best_select", "best_oracle")}

    verdict = verdict_of(acr)
    # the same over the instances of this run alone: the talk's instance raised the question, it cannot confirm it
    new_reports = {i: rp for i, rp in reports.items() if i != TALK}
    acr_new = {str(b): {key: across(new_reports, b, key) for key in ("R2", "R1", "best_select", "best_oracle")}
               for b in D["batches"]}
    verdict_new = verdict_of(acr_new)

    # ---- part (ii): fresh seeds on the talk's instance
    fresh = {}
    for r in results:
        if r["part"] == "talk":
            assert tuple(r["cells"][0]) == TALK_CELLS[(r["method"], r["b"])]
            fresh.setdefault((r["method"], r["b"]), {})[r["seed"]] = float(r["final"][0])
    talk = {}
    for b in D["batches"]:
        if not all((m, b) in fresh for m in COMPARE):
            talk[str(b)] = None
            continue
        v = {m: _fin([fresh[(m, b)][s] for s in sorted(fresh[(m, b)])]) for m in COMPARE}
        rec = {"cells": {m: list(TALK_CELLS[(m, b)]) for m in COMPARE}, "seeds": {m: sorted(fresh[(m, b)]) for m in COMPARE},
               "planned_seeds": len(D["fresh"]), "final": v,
               "median": {m: float(np.median(v[m])) for m in COMPARE},
               "min": {m: float(v[m].min()) for m in COMPARE}, "max": {m: float(v[m].max()) for m in COMPARE}}
        for key in ("R2", "R1"):
            rr = boot_ratio(v[key], v["muon_2b"], (1, TALK, b, PAIR[key]))
            rr["excludes_one"] = bool(rr["lo"] is not None and (rr["hi"] < 1 or rr["lo"] > 1))
            main10 = rep0[str(b)][f"ratio_{key}"]
            rr["main_ten_seeds"] = {"ratio": main10["ratio"], "se": main10["se"], "lo": main10["lo"], "hi": main10["hi"],
                                    "inside_this_interval": bool(rr["lo"] is not None and rr["lo"] <= main10["ratio"] <= rr["hi"])}
            rec[f"ratio_{key}"] = rr
            rec[f"prob_{key}_below"] = boot_prob(v[key], v["muon_2b"], (2, TALK, b, PAIR[key]))
            (ma, sa), (mb_, sb) = XC.mean_se(v[key]), XC.mean_se(v["muon_2b"])
            ok = bool(np.isfinite(ma) and np.isfinite(mb_) and mb_ > 0)
            rec[f"ratio_of_means_{key}"] = [float(ma / mb_), float(ma / mb_ * np.hypot(sa / ma, sb / mb_))] if ok else None
        talk[str(b)] = rec

    res = {"meta": XC.meta(
        name=NAME, smoke=smoke, instance="phaseC_cooldown.SPEC with seed = k (make_matrix_ls: np.random.default_rng(k)); k = 0 is the talk's",
        instances=list(D["instances"]), talk_instance=TALK, methods=list(METHODS), batches=list(D["batches"]),
        passes=D["passes"], q_grid=list(T.C_QS), lr0_grid=list(T.C_LR0S), saga_c_grid=list(T.C_CS),
        select_seeds=list(D["select"]), eval_seeds=list(D["eval"]), fresh_seeds=list(D["fresh"]),
        streams="phaseC_cooldown.run: SeedSequence([1000 k + seed, method id, b]); bootstrap: SeedSequence([20261210, 9, kind, k, b, pair])",
        rule="cell = smallest median of the final value over the selection seeds (tb_merge.merge_cool); report on the evaluation seeds",
        quantity="||W - W_*||_F^2 / ||W_0 - W_*||_F^2 at the last iterate, medians over seeds; no pooled bias, hence no noise floor",
        decision="consistent gain (loss) at b: better (worse) on more instances than not and exact two-sided sign test < 0.05/3",
        bootstrap=NBOOT, shards=nsh, tasks=len(results), sec_per_run=_clean({f"{m}__b{b}": v for (m, b), v in SEC_PER_RUN.items()}),
        slow=SLOW, measured=MEASURED, run_measured=RUN, reference_kernels=REF_CORE),
        "missing_shards": missing, "shards": nsh, "instances_with_a_missing_shard": miss_inst,
        "missing_tasks_part_ii": miss_talk, "instances_not_run": not_run, "incomplete_instances": incomplete,
        "svd_errors": errors, "blas": blas, "core_seconds": float(sum(r["seconds"] for r in results)),
        "main_file_check": main_check, "instance_info": {str(k): v for k, v in sorted(info.items())},
        "per_instance": {str(k): v for k, v in sorted(reports.items())}, "across_instances": acr, "verdict": verdict,
        "across_new_instances": acr_new, "verdict_new_instances": verdict_new,
        "saga_and_muon_b": saga, "selected_cells_on_an_edge": edges, "talk_fresh_seeds": talk}
    vpath = os.path.join(XC.OUT, f"{NAME}_validation.json")
    if os.path.exists(vpath):
        with open(vpath) as fh:
            res["validation"] = json.load(fh)
    XC.dump(f"{tag}.json", _clean(res))
    XC.dump(f"{tag}_grids.json", _clean({"meta": {"what": "median over the selection seeds and over the evaluation "
                                                          "seeds of every cell, six significant digits; key: instance, then method__b",
                                                  "source": src}, "grids": grids}))

    # ---- macros
    mac = {}

    def put(name, tex, prov):
        assert name.startswith(PREFIX) and name.isalpha(), name
        mac[name] = (tex, prov)

    f2 = lambda x: f"{x:.2f}"
    pv = lambda p: ("1" if p is None else f"{p:.2f}" if p >= 0.095 else f"{p:.3f}" if p >= 0.001 else XC.sci(p))   # None: only ties
    nf = lambda x, fmt=".2f": "n/a" if x is None else format(x, fmt)          # the printed summary: a statistic that is missing
    ns = sorted({acr[str(b)][k]["n"] for b in D["batches"] for k in ("R2", "R1")})
    nn_ = sorted({acr_new[str(b)][k]["n"] for b in D["batches"] for k in ("R2", "R1")})
    put(f"{PREFIX}InstancesNewComplete", str(nn_[0]) if len(nn_) == 1 else f"{nn_[0]}\\text{{--}}{nn_[-1]}",
        f"{src}: across_new_instances.<b>.<R2|R1>.n, instances of this run (seeds {D['instances'][0]}..{D['instances'][-1]}, the talk's "
        f"left out) that are complete and enter the ...New... statistics; one value if equal at every b")
    put(f"{PREFIX}Instances", str(ns[0]) if len(ns) == 1 else f"{ns[0]}\\text{{--}}{ns[-1]}",
        f"{src}: across_instances.<b>.<R2|R1>.n, instances in the statistics (the talk's, seed 0, from phaseC_cooldown.json, "
        f"plus the complete ones among seeds {D['instances'][0]}..{D['instances'][-1]}); one value if equal at every b")
    put(f"{PREFIX}InstancesNew", str(len([i for i in D["instances"] if i in reports])),
        f"{src}: instances of this run with at least one finished task (planned: {len(D['instances'])}); "
        f"incomplete ones per b: incomplete_instances")
    put(f"{PREFIX}EvalSeeds", str(len(D["eval"])), f"{src}: meta.design.eval_seeds (evaluation seeds per instance; selection: {len(D['select'])})")
    NM = {"R2": "Rtwo", "R1": "Rone", "best_select": "Best"}
    for b in D["batches"]:
        W = WORD[b]
        for key, nm in NM.items():
            a = acr[str(b)][key]
            if a["n"] == 0:
                continue
            what = {"R2": "R2", "R1": "R1", "best_select": "the better of R1 and R2 (chosen on the selection seeds)"}[key]
            base = (f"{src}: across_instances.{b}.{key}; ratio = median over the {len(D['eval'])} evaluation seeds of the final "
                    f"relative squared error of {what} at its selected cell / the same for Muon(2b); {a['n']} instances")
            put(f"{PREFIX}{nm}Med{W}", f2(a["median"]), base + "; key median (median over instances)")
            put(f"{PREFIX}{nm}Min{W}", f2(a["min"]), base + f"; key min (instance {a['argmin']})")
            put(f"{PREFIX}{nm}Max{W}", f2(a["max"]), base + f"; key max (instance {a['argmax']})")
            put(f"{PREFIX}{nm}Range{W}", f"[{f2(a['min'])},\\,{f2(a['max'])}]", base + "; keys min, max")
            put(f"{PREFIX}{nm}Better{W}", str(a["better"]), base + f"; key better = number of instances with ratio < 1 (worse: {a['worse']})")
            put(f"{PREFIX}{nm}Sign{W}", pv(a["sign_p"]), base + f"; key sign_p = exact two-sided sign test of {a['better']} against {a['worse']}")
            put(f"{PREFIX}{nm}BetterClear{W}", str(a["better_2se"]), base + "; key better_2se = instances with log ratio below -2 bootstrap s.e. "
                f"(s.e. over the evaluation seeds, selected cells held fixed; worse_2se: {a['worse_2se']}, undecided_2se: {a['undecided_2se']})")
            put(f"{PREFIX}{nm}WorseClear{W}", str(a["worse_2se"]), base + "; key worse_2se = instances with log ratio above +2 bootstrap s.e. "
                "(s.e. over the evaluation seeds, selected cells held fixed)")
            put(f"{PREFIX}{nm}Geo{W}", f2(a["geo_mean"]), base + "; key geo_mean = exp(mean over instances of log ratio)")
            if "geo_lo" in a:
                put(f"{PREFIX}{nm}GeoCI{W}", f"[{f2(a['geo_lo'])},\\,{f2(a['geo_hi'])}]",
                    base + f"; keys geo_lo, geo_hi = exp(mean +- t(0.975, {a['n'] - 1}) s.e. of log ratio over instances)")
            if a.get("seed_noise_share") is not None:
                put(f"{PREFIX}{nm}NoiseShare{W}", f"{100 * a['seed_noise_share']:.0f}", base + "; key seed_noise_share, in percent = mean over "
                    "instances of (bootstrap s.e. of the log ratio)^2 / sample variance over instances of the log ratio: the part of the "
                    "spread over instances (and of min, max) that seed noise explains; cells held fixed, so a lower estimate")
            an = acr_new[str(b)][key]
            if an["n"]:
                basen = (f"{src}: across_new_instances.{b}.{key}; same ratio, over the {an['n']} complete instances of this run alone "
                         f"(the talk's instance, which raised the question, left out)")
                put(f"{PREFIX}{nm}MedNew{W}", f2(an["median"]), basen + "; key median (median over instances)")
                put(f"{PREFIX}{nm}RangeNew{W}", f"[{f2(an['min'])},\\,{f2(an['max'])}]", basen + f"; keys min, max (instances {an['argmin']}, {an['argmax']})")
                put(f"{PREFIX}{nm}BetterNew{W}", str(an["better"]), basen + f"; key better = number of instances with ratio < 1 (worse: {an['worse']})")
                put(f"{PREFIX}{nm}WorseNew{W}", str(an["worse"]), basen + f"; key worse = number of instances with ratio > 1 (better: {an['better']})")
                put(f"{PREFIX}{nm}SignNew{W}", pv(an["sign_p"]), basen + f"; key sign_p = exact two-sided sign test of {an['better']} against {an['worse']}")
        for m, nm in (("saga_muon", "SagaMuon"), ("saga_euclid", "Saga")):
            s = saga.get(f"{m}__b{b}")
            if s:
                put(f"{PREFIX}{nm}Worst{W}", XC.sci(s["max"]) if np.isfinite(s["max"]) else r"\infty",
                    f"{src}: saga_and_muon_b.{m}__b{b}.max = largest over the {len(s['instances'])} complete instances of the evaluation "
                    f"median of {m} at its selected cell (instance {s['argmax']}); median over instances {s['median']:.1e}")
        t = talk.get(str(b))
        if t:
            for key, nm in (("R2", "Rtwo"), ("R1", "Rone")):
                rr, pp = t[f"ratio_{key}"], t[f"prob_{key}_below"]
                nn = f"{rr['n_num']} seeds of {key}, {rr['n_den']} of Muon(2b) (seeds {D['fresh'][0]}..{D['fresh'][-1]}, planned {len(D['fresh'])} each)"
                base = f"{src}: talk_fresh_seeds.{b}.ratio_{key}; talk's instance, cells of phaseC_cooldown.json, {nn}"
                if rr["ratio"] is not None and rr["lo"] is not None:
                    put(f"{PREFIX}Talk{nm}{W}", f2(rr["ratio"]), base + "; key ratio = median of the final relative squared error of "
                        f"{key} / median of Muon(2b)")
                    put(f"{PREFIX}Talk{nm}CI{W}", f"[{f2(rr['lo'])},\\,{f2(rr['hi'])}]", base + f"; keys lo, hi = 2.5 and 97.5 % points of "
                        f"{NBOOT} bootstrap ratios (seeds of the two methods resampled independently)")
                if pp["p"] is not None:
                    basep = f"{src}: talk_fresh_seeds.{b}.prob_{key}_below; talk's instance, {nn}"
                    put(f"{PREFIX}Talk{nm}Prob{W}", f2(pp["p"]), basep + f"; key p = share of the pairs (run of {key}, run of Muon(2b)) "
                        f"where {key} ends lower (ties one half)")
                    put(f"{PREFIX}Talk{nm}ProbCI{W}", f"[{f2(pp['lo'])},\\,{f2(pp['hi'])}]", basep + f"; keys lo, hi = 2.5 and 97.5 % points of {NBOOT} bootstrap values")
    seeds_talk = sorted({len(talk[str(b)]["seeds"][m]) for b in D["batches"] if talk.get(str(b)) for m in COMPARE})
    if seeds_talk:
        put(f"{PREFIX}TalkSeeds", str(seeds_talk[0]) if len(seeds_talk) == 1 else f"{seeds_talk[0]}\\text{{--}}{seeds_talk[-1]}",
            f"{src}: talk_fresh_seeds.<b>.seeds, fresh seeds per method and b actually read (planned {len(D['fresh'])})")
    for key, nm in NM.items():
        v = verdict[key]
        lst = lambda L: ",\\,".join(str(b) for b in L) or r"\text{none}"
        put(f"{PREFIX}{nm}GainAt", lst(v["consistent_gain_at"]), f"{src}: verdict.{key}.consistent_gain_at = batch sizes where it is better than "
            f"Muon(2b) on more instances than not and the exact two-sided sign test is below 0.05/3")
        put(f"{PREFIX}{nm}LossAt", lst(v["consistent_loss_at"]), f"{src}: verdict.{key}.consistent_loss_at = batch sizes where it is worse than "
            f"Muon(2b) on more instances than not and the exact two-sided sign test is below 0.05/3")
        vn = verdict_new[key]
        put(f"{PREFIX}{nm}GainAtNew", lst(vn["consistent_gain_at"]), f"{src}: verdict_new_instances.{key}.consistent_gain_at = the same rule as "
            f"verdict.{key}.consistent_gain_at over the instances of this run alone (the talk's left out)")
        put(f"{PREFIX}{nm}LossAtNew", lst(vn["consistent_loss_at"]), f"{src}: verdict_new_instances.{key}.consistent_loss_at = the same rule as "
            f"verdict.{key}.consistent_loss_at over the instances of this run alone (the talk's left out)")
    put(f"{PREFIX}Edges", str(sum(1 for e in edges if e["method"] in COMPARE)),
        f"{src}: selected_cells_on_an_edge, number of (instance, b, method in muon_2b, R1, R2) whose selected cell is on an edge of the grid")
    put(f"{PREFIX}MissingShards", str(len(missing)), f"{src}: missing_shards (of {nsh})")
    XC.write_macros(tag, mac)

    # ---- printed summary
    for b in D["batches"]:
        print(f"\nb = {b}: ratio to Muon(2b) of the evaluation medians, per instance (bootstrap s.e.); selected cells (q, lr0)")
        for i in sorted(reports):
            rp = reports[i][str(b)]
            if "ratio_R2" not in rp:
                print(f"  instance {i:2d}: no result"); continue
            cell = lambda m: "(%g, %g)%s" % (rp["methods"][m]["q"], rp["methods"][m]["lr0"],
                                             "*" if rp["methods"][m]["on_edge_q"] or rp["methods"][m]["on_edge_lr0"] else "")
            fr = lambda x: "   n/a      " if x["ratio"] is None else f"{x['ratio']:5.2f} ({x['se'] if x['se'] is not None else float('nan'):4.2f})"
            sg = lambda m: (rp["methods"][m]["median"] if rp["methods"].get(m) else float("nan"))
            print(f"  instance {i:2d}{'' if rp['complete'] else ' (INCOMPLETE, left out)'}: R2 {fr(rp['ratio_R2'])}  R1 {fr(rp['ratio_R1'])}  "
                  f"Muon(2b) {sg('muon_2b'):.2e}  cells M2b {cell('muon_2b')} R1 {cell('R1')} R2 {cell('R2')}  "
                  f"SAGA+Muon {sg('saga_muon'):.1e}  SAGA {sg('saga_euclid'):.1e}")
        for key in ("R2", "R1", "best_select", "best_oracle"):
            a = acr[str(b)][key]
            if a["n"]:
                print(f"  {key:11s} over {a['n']} instances: median {a['median']:.2f} [{a['min']:.2f}, {a['max']:.2f}], geometric mean "
                      f"{a['geo_mean']:.2f}" + (f" [{a['geo_lo']:.2f}, {a['geo_hi']:.2f}]" if "geo_lo" in a else "")
                      + f", better on {a['better']}, worse on {a['worse']}, sign test {nf(a['sign_p'], '.3g')}"
                      + (f", beyond 2 s.e.: {a['better_2se']} better, {a['worse_2se']} worse" if "better_2se" in a else "")
                      + (f", seed noise {100 * a['seed_noise_share']:.0f} % of the spread" if a.get("seed_noise_share") is not None else ""))
        for key in ("R2", "R1", "best_select"):
            a = acr_new[str(b)][key]
            if a["n"]:
                print(f"  {key:11s} over the {a['n']} instances of this run alone: median {a['median']:.2f} [{a['min']:.2f}, {a['max']:.2f}], "
                      f"better on {a['better']}, worse on {a['worse']}, sign test {nf(a['sign_p'], '.3g')}")
        t = talk.get(str(b))
        if t:
            for key in ("R2", "R1"):
                rr, pp = t[f"ratio_{key}"], t[f"prob_{key}_below"]
                print(f"  talk's instance, {rr['n_num']} fresh seeds: {key} / Muon(2b) = {nf(rr['ratio'])} [{nf(rr['lo'])}, {nf(rr['hi'])}] "
                      f"(ten seeds of the main phase: {nf(rr['main_ten_seeds']['ratio'])}); P({key} run below Muon(2b) run) = "
                      f"{nf(pp['p'])} [{nf(pp['lo'])}, {nf(pp['hi'])}]")
        else:
            print("  talk's instance, fresh seeds: no result yet")
    print("\nverdict (sign test < 0.05/3): " + "; ".join(
        f"{k}: gain at {v['consistent_gain_at'] or 'no b'}, loss at {v['consistent_loss_at'] or 'no b'}" for k, v in verdict.items()))
    print("verdict over the instances of this run alone: " + "; ".join(
        f"{k}: gain at {v['consistent_gain_at'] or 'no b'}, loss at {v['consistent_loss_at'] or 'no b'}" for k, v in verdict_new.items()))
    print(f"SVD errors: {errors}; core-seconds read: {res['core_seconds']:.0f}; written {tag}.json, {tag}_grids.json, "
          f"{tag}_macros.json ({len(mac)} macros)" + (f"; {len(missing)} SHARD(S) MISSING" if missing else ""))
    return res


# ----------------------------------------------------------------------------------------------------------------------
# validation, plan, measurements
# ----------------------------------------------------------------------------------------------------------------------
def _same(x, y):
    return bool(x == y or (np.isnan(x) and np.isnan(y)))


def validate():
    import resource
    import phaseC_cooldown as PC
    assert not T.SM, "unset TB_SMOKE: the replay reads the shards of the main phase"
    core = blas_core()
    direct = reference_arithmetic()
    out, ok = {"kernels_of_this_process": core, "threads_of_its_openblas": _THREADS, "reference": f"{REF_CORE}, 1 thread",
               "path_of_run_one": "in place" if direct else "helper process under the reference kernels"}, True
    print(f"kernels of this process: {core}, {_THREADS} thread(s); reference: {REF_CORE}, 1 thread; run_one computes "
          f"{out['path_of_run_one']}")
    t0 = time.time()
    base = dict(PC.SPEC)
    a = instance_spec(PC, base, 0) == base and base == PC.C.spec("ls", 200, 40, 8, 1e4, 2.0)
    c = all(instance_spec(PC, base, k) == PC.C.spec("ls", 200, 40, 8, 1e4, 2.0, seed=k) for k in INSTANCES)
    p0, p1 = PC.C.problem(instance_spec(PC, base, 0)), PC.C.problem(instance_spec(PC, base, 1))
    out["a_instance"] = {"spec_0_is_main": bool(a), "spec_k_is_common_spec_seed_k": bool(c), "tag_0": PC.C.spec_tag(base),
                         "tag_1": PC.C.spec_tag(instance_spec(PC, base, 1)),
                         "inputs_of_instance_1_differ": bool(np.abs(p0.X - p1.X).max() > 1e-3),
                         "lam_0_1": [float(p0.lam), float(p1.lam)]}
    ok &= a and c and out["a_instance"]["inputs_of_instance_1_differ"]
    print(f"(a) instance: {out['a_instance']}")

    # (b) replay of runs of the main plan
    res, missing, n = T.load("Ccool2")
    stored = {(r["method"], r["b"], r["q"], r["lr0"], r["seed"]): r for r in res}
    have_shards = len(res) > 0
    rows_json, pc = talk_rows()
    stored6 = {(r["method"], r["b"], r["q"], r["lr0"], r["seed"]): r["final"] for r in rows_json}
    g6 = lambda v: float(f"{v:.6g}") if np.isfinite(v) else float("inf")
    other = run_one(("grid", 3, "R2", 32, 10, PASSES, ((0.9, 0.3),)))          # another instance first
    plan = []
    for m, b, seed in (("muon_b", 16, 13), ("muon_2b", 32, 27), ("R1", 16, 24), ("R2", 8, 21), ("saga_muon", 32, 18),
                       ("saga_euclid", 16, 13), ("R2", 32, 10), ("muon_2b", 8, 29)):
        if m == "saga_euclid":
            cells = ((1.0, 0.25), (1.0, 16.0), (1.0, 64.0))
        else:                                       # the selected cell, a cell that freezes early, steps that do not die out
            cells = tuple(dict.fromkeys((TALK_CELLS.get((m, b), (0.95, 1.0)), (0.8, 0.3), (1.0, 10.0))))
        plan.append(("grid", TALK, m, b, seed, PASSES, cells))
    nrun, nexact, n6, detail, kern_rows = 0, 0, 0, [], []
    for t in plan:
        r = run_one(t)
        rin = r if direct else _compute(t)                                      # in place, kernels of this process
        for i, (q, lr0) in enumerate(t[6]):
            k = (t[2], t[3], q, lr0, t[4])
            nrun += 1
            if have_shards:
                sv = stored[k]
                same = _same(r["final"][i], sv["final"]) and _same(r["min"][i], sv["min"])
                nexact += same
                if not same:
                    detail.append([list(map(str, k)), float(r["final"][i]), float(sv["final"])])
                if not direct:
                    kern_rows.append({"run": list(map(str, k)), "stored": float(sv["final"]), "in_place": float(rin["final"][i]),
                                      "relative_difference": float(abs(rin["final"][i] - sv["final"]) / abs(sv["final"]))})
            e6 = stored6[k]
            n6 += bool(g6(r["final"][i]) == e6)
    okb = (nexact == nrun) if have_shards else (n6 == nrun)
    out["b_replay_runs"] = {"main_shards_found": have_shards, "main_shards_missing": len(missing), "runs_replayed": nrun,
                            "equal_to_the_last_bit_final_and_min": int(nexact) if have_shards else None,
                            "equal_to_the_json_after_rounding_to_6_digits": int(n6), "differences": detail,
                            "computed_under": sorted({str(x) for x in (r["blas_core"], other["blas_core"])}),
                            "through_helper": bool(r["delegated"]), "task_on_instance_3_before": float(other["final"][0])}
    ok &= okb and r["blas_core"] == REF_CORE and r["blas_threads"] == 1
    print(f"(b) replay of {nrun} runs of the main plan (8 tasks, 6 methods, 3 batch sizes) through run_one: {out['b_replay_runs']}")

    # (b') the default path of the main code, in this process, after tasks on other instances
    _compute(("grid", 5, "muon_2b", 32, 11, PASSES, ((0.9, 0.3),)))
    t_def = ("R2", 16, 0.99, 1.0, 24, PASSES)
    d = T.run_cool(t_def)
    mine = _compute(("grid", TALK, t_def[0], t_def[1], t_def[4], PASSES, ((t_def[2], t_def[3]),)))
    same_proc = _same(d["final"], mine["final"][0]) and _same(d["min"], mine["min"][0])
    vs_store = _same(d["final"], stored[t_def[:5]]["final"]) if have_shards else (g6(d["final"]) == stored6[t_def[:5]])
    out["b_default_path"] = {"tb_slurm_run_cool_equals_in_place_computation_bitwise": bool(same_proc),
                             "SPEC_restored": bool(PC.SPEC == base), "run_cool_equals_stored_value": bool(vs_store),
                             "expected_equal_to_stored": bool(direct)}
    ok &= same_proc and PC.SPEC == base and (vs_store or not direct)
    print(f"(b') default path: {out['b_default_path']}")
    if kern_rows:
        d_ = np.array([x["relative_difference"] for x in kern_rows])
        out["b_kernel_effect"] = {
            "what": f"the same runs computed in place under the {core} kernels of this process, against the stored values "
                    f"(computed under {REF_CORE})", "runs": len(kern_rows), "bitwise_equal": int((d_ == 0).sum()),
            "below_1e-9": int((d_ < 1e-9).sum()), "above_1e-3": int((d_ > 1e-3).sum()),
            "largest_below_1e-9": float(d_[d_ < 1e-9].max()) if (d_ < 1e-9).any() else None,
            "runs_above_1e-3": [x for x in kern_rows if x["relative_difference"] > 1e-3], "all": kern_rows}
        print(f"(b'') kernel effect, {core} in place against stored ({REF_CORE}): {len(kern_rows)} runs, {int((d_ == 0).sum())} "
              f"bitwise equal, {int((d_ < 1e-9).sum())} below 1e-9 (largest {out['b_kernel_effect']['largest_below_1e-9']}), "
              f"{int((d_ > 1e-3).sum())} above 1e-3: "
              + "; ".join(f"{'/'.join(x['run'])}: {x['in_place']:.4g} vs {x['stored']:.4g}" for x in out["b_kernel_effect"]["runs_above_1e-3"]))

    # (c) replay of the statistics
    if have_shards:
        exact = _none_inf(summarize(res, T.C_SELECT, T.C_EVAL)) == pc["summary"]
        out["c_summary_from_shards_equals_json_exactly"] = bool(exact)
        ok &= exact
    else:
        out["c_summary_from_shards_equals_json_exactly"] = None
    out["c_summary_from_json_runs"] = check_main_file(rows_json, pc)
    ok &= out["c_summary_from_json_runs"]["ok"]
    print(f"(c) summarize(main shards) == summary of phaseC_cooldown.json ({len(pc['summary'])} method x b, {len(res)} runs): "
          f"{out['c_summary_from_shards_equals_json_exactly']}; from the rounded runs of the file: {out['c_summary_from_json_runs']}")

    # (d) determinism, plan, memory
    t = ("grid", 2, "R1", 32, 15, PASSES, ((0.98, 1.0), (0.99, 0.3)))
    r1, r2, r3 = run_one(t), run_one(t), _compute(t)
    keys = ("final", "min", "passes_done", "at_pass")
    det = all(np.array_equal(r1[k], r2[k], equal_nan=True) for k in keys)
    inplace = all(np.array_equal(r1[k], r3[k], equal_nan=True) for k in keys)
    pl, pl2 = tasks(), tasks()
    flat = [x for sh in pl for x in sh]
    streams = {(algo_seed(x[1], x[4]), x[2], x[3]) for x in flat}
    main_streams = {(sd, m, b) for m in METHODS for b in T.C_BATCHES for sd in T.C_SEEDS}
    close_helper()
    out["d"] = {"same_task_twice_identical": bool(det), "run_one_equals_in_place_computation_of_this_process": bool(inplace),
                "expected_equal": bool(direct), "plan_identical_at_two_calls": pl == pl2, "shards": len(pl),
                "tasks": len(flat), "distinct_streams": len(streams),
                "streams_shared_with_the_main_phase": len(streams & main_streams),
                "peak_rss_MB_this_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                "peak_rss_MB_helper": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0}
    ok &= det and pl == pl2 and len(streams) == len(flat) and not (streams & main_streams) and (inplace or not direct)
    print(f"(d) {out['d']}")
    out["ok"] = bool(ok)
    out["seconds"] = time.time() - t0
    out["meta"] = XC.meta(name=NAME, what="replay validation, see validate()")
    vname = f"{NAME}_validation.json"
    allv = {}
    if os.path.exists(os.path.join(XC.OUT, vname)):
        with open(os.path.join(XC.OUT, vname)) as fh:
            allv = json.load(fh)
    allv[f"process_under_{core}_{_THREADS}_thread"] = _clean(out)     # one entry per arithmetic of the validating process
    XC.dump(vname, allv)
    print(f"VALIDATION {'PASSED' if ok else 'FAILED'} in {out['seconds']:.0f} s (process under {core} kernels, {_THREADS} thread(s)); written {vname}")
    return ok


def plan_report(smoke=False):
    pl = tasks(smoke)
    cost = [sum(est_seconds(t) for t in sh) for sh in pl]
    flat = [t for sh in pl for t in sh]
    runs = sum(len(t[6]) for t in flat)
    grid = [c for c, sh in zip(cost, pl) if sh[0][0] == "grid"]
    talk = [c for c, sh in zip(cost, pl) if sh[0][0] == "talk"]
    print(f"{NAME}{' (smoke)' if smoke else ''}: {len(pl)} shards, {len(flat)} tasks ({runs} runs of {flat[0][5]} passes)")
    print(f"  estimated cost: {sum(cost) / 3600:.1f} core-hours at the speed of the node of the main phase (SEC_PER_RUN, measured "
          f"2026-12-10 on 19560 runs), {SLOW * sum(cost) / 3600:.0f} core-hours on machines {SLOW:g} times slower (the login machine "
          f"with one process per hardware thread, measured 2026-12-10 19:38)")
    print(f"  part (i): {len(grid)} shards of {min(grid) / 60:.2f} to {max(grid) / 60:.2f} min ({SLOW * max(grid) / 60:.1f} min at the slow "
          f"bound), longest task {max(est_seconds(t) for t in flat):.0f} s; part (ii): {len(talk)} shard(s) of "
          f"{max(talk) / 60:.2f} min ({SLOW * max(talk) / 60:.1f} min at the slow bound)")
    print(f"  longest shard: {max(cost) / 60:.2f} min, {SLOW * max(cost) / 60:.1f} min at the slow bound; memory: about 70 MB per "
          f"process, 125 MB with the validation's tables (measured), twice with the helper process")
    if not smoke:
        print(f"  measured in the run itself ({RUN['date']}, {RUN['nodes']} nodes, {RUN['shards']} shards): {RUN['shard_seconds'] / 3600:.1f} "
              f"core-hours, {RUN['shard_seconds'] / RUN['predicted_seconds']:.2f} times the estimate; longest shard "
              f"{RUN['longest_shard_seconds'] / 60:.1f} min; median ratio of a node {RUN['node_ratio_min_max'][0]:g} to "
              f"{RUN['node_ratio_min_max'][1]:g}")
    return pl, cost


def measure(method, b, inst=1, seed=10):
    """Time one full-size task of part (i) in this process, against the prediction of SEC_PER_RUN."""
    import resource
    t = ("grid", inst, method, b, seed, PASSES, CGRID if method == "saga_euclid" else GRID)
    r = _compute(t)
    pred = est_seconds(t)
    print(f"measure {method} b={b} instance {inst} under {r['blas_core']} kernels: {len(t[6])} cells in {r['seconds']:.1f} s; "
          f"SEC_PER_RUN predicts {pred:.1f} s; ratio {r['seconds'] / pred:.2f}; peak RSS "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0:.0f} MB; errors {r['errors']}; finite cells "
          f"{int(np.isfinite(r['final']).sum())}")
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", action="store_true", help="shards, tasks and estimated cost")
    ap.add_argument("--finalize", action="store_true", help="statistics from the finished shards")
    ap.add_argument("--validate", action="store_true", help="replay of the main phase through this code")
    ap.add_argument("--smoke", action="store_true", help="with --plan or --finalize: the tiny version")
    ap.add_argument("--measure", nargs=2, metavar=("METHOD", "B"), help="time one full-size task of part (i)")
    ap.add_argument("--serve", action="store_true", help="internal: helper process of run_one")
    a = ap.parse_args()
    if a.serve:
        serve()
    elif a.plan:
        plan_report(a.smoke)
    elif a.validate:
        sys.exit(0 if validate() else 1)
    elif a.measure:
        measure(a.measure[0], int(a.measure[1]))
    elif a.finalize:
        finalize(a.smoke)
    else:
        ap.print_help()
