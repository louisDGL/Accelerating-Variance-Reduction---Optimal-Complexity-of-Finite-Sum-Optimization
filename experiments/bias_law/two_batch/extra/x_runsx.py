"""Complementary run "runsx" of the two-batch study (10 December 2026, evening): are the runs of Table 1 typical?

Question. The note compares the methods on runs with decaying step lengths on ONE finite sum (Table 1: the instance of
the paper's Figure 3, ls_problem(n=2000, seed=4), T = 240000 steps): one run of R2 has on average 6.4 % of the excess
loss of Muon(2b) and 0.56 of its distance to the minimizer at b = 8, 3.2 % and 0.25 at b = 32. Is that typical of the
problem class, that is of the same generator with other seeds?

Design, fixed before any result. The tasks of the main phase "Bruns" (tb_slurm.plan_Bruns -> run_brun ->
phaseB_dynamics.run_task), unchanged, on other instances ls_problem(n=2000, seed=inst):
    b = 8    64 instances, inst = 100, ..., 163; every method of tb_slurm.B_NTASK with its number of tasks:
             muon_b 2, muon_2b 2, naive 2, R1 8, R2 8 tasks of 128 chains; saga_muon_fixed, saga_muon_nuc, saga_euclid
             1 task of 64 chains;
    b = 32   24 instances, inst = 100, ..., 123; muon_2b (2 tasks), R1 (8), R2 (8) only.
Same step lengths eta_t = 0.3 (1 + t/200)^(-3/4), T = 240000, checkpoints T/8, T/4, T/2, T, tail average over (t/2, t],
W_0 = 0, and the seeds SEED + j of the main phase (SEED = tb_slurm.SEED, j the index of the task of a method).
A task is (inst, method, b, T, chains, seed, checkpoints); run_one sets the instance (pin_instance: PB.set_instance(inst),
then the data pinned as explained below) and calls phaseB_dynamics.run_task, the function of the main phase.

Instance data, pinned. ls_problem computes Y = X W0^T + noise with a BLAS product, and the result depends on the
OpenBLAS kernel chosen at run time for the CPU. Status of each statement (10 December 2026, development machine, whose
default kernel is Haswell):
  measured   under the Haswell kernel 996 of the 4000 entries of Y of instance 4 differ by at most 4.4e-16 from the Y
             obtained with OPENBLAS_CORETYPE=Sandybridge (same Y hash under Nehalem and Prescott on instance 4);
  measured   without any pin the two full replay tasks (muon_2b and R2, instance 4, b = 8, seed SEED) differ from the
             main shards by at most 4.6e-15 to 4.0e-14 (muon_2b) and 8.7e-15 to 6.6e-13 (R2) over the four checkpoints,
             for chain-to-chain standard deviations of 1e-3;
  measured   with OPENBLAS_CORETYPE=Sandybridge, and with the pin below under the default kernel, the same two tasks
             are bit for bit the main shards at T/8 (and at T/4 with the pin). Later checkpoints, the other methods
             and b = 32 were not replayed (a full task takes more than three minutes on this machine);
  measured   (x_0 w_0 + x_1 w_1) + x_2 w_2 + noise, elementwise, equals ls_problem's Y under the Sandybridge kernel on
             the 65 instances 4, 100, ..., 163, and under the Haswell kernel on none;
  inferred   the Y of the nodes of the main phase is the Sandybridge one. The kernel those nodes ran was not observed;
  measured   (review, during the run of 10 December 2026) eight tasks finished on cluster nodes whose own Y the pin
             did not change were recomputed up to the first checkpoint T/8 on the development machine, where the pin
             changed 645 to 1102 of the 4000 entries of Y (instances 100, 101, 103, 105). Tail averages and last
             iterates are identical bit for bit for muon_b, naive, R1, saga_muon_fixed, saga_euclid at b = 8 and for
             muon_2b, R2 at b = 32. saga_muon_nuc (an SVD of LAPACK at every step) differs by 1.1e-16 (tail average)
             and 8.9e-16 (last iterate), on iterates that are 7e-13 and 2e-15 away from W_LS: the rounding level,
             which is where this method is read. On the run itself the pin changed Y for 205 of the 2032 tasks,
             all on 4 of the 26 nodes (16-core ones; y_entries_pinned of each result);
  expected, not tested   that a pinned task gives the same bits on every CPU model beyond those two families and
             beyond T/8 for the methods other than muon_2b and R2 at b = 8 (T/4); it assumes that no numpy operation
             of run_task depends on the CPU. Known exceptions: saga_muon_nuc (above), and tb_lib.polar2 sends
             ill-conditioned gradients to an SVD (how often was not counted).
pin_instance recomputes Y by the elementwise formula above. Each result records how many entries of Y the pin changed
on its node. The minimizer W_LS is a LAPACK solve: it differs by a few 1e-16 from one machine to another (3e-16 to
1.3e-15 between a node and the development machine); the statistics use the W_LS of the machine of the finalize, so
the digits of the quantities at rounding level (the exact methods saga_muon_nuc and saga_euclid, about 1e-11 from
W_LS) depend on that machine.
Observation that motivates the pin (instances 4, 100, 101 only; b = 8, 128 chains, seed SEED, T = 4000, the same
task with and without the pin): the last iterates of the chains of R1 and R2 are apart by up to 0.34 to 0.51 at
t = 500 and 0.18 to 0.29 at t = 1000, 78 to 101 of the 128 chains are still apart by more than 1e-6 at t = 2000 (up
to 0.09), and all are back within 3e-9 at t = 4000; Muon(b) and Muon(2b) stay within 2e-12 at the four times. So a
last-bit difference of the data is amplified by R1 and R2 early in a run and has disappeared at t = 4000. A possible
reading, not tested here, is that the iteration with common sampling noise expands while the steps are long and
contracts afterwards; no expansion rate was measured, and other seeds, batch sizes and instances were not tried.
Consequence checked: a smoke run (T = 400) of R1 or R2 gives different numbers with and without the pin.

Random streams. run_task seeds its generator with SeedSequence([seed, 2, method id, b]): the instance is NOT in the
tag. Inside one instance two tasks never share a stream (they differ by the seed, the method or b). Across instances
the tasks (seed, method, b) draw the SAME sampling indices, on different data: common random numbers across instances,
and the same indices as the main phase on instance 4. This is accepted here because no statistic pools chains of two
instances: every chain statistic is computed inside one instance, and the statistics across instances are quantiles of
per-instance values. Consequence to keep in mind: the chain noise of the per-instance values is not independent from
one instance to the next (and to instance 4); the quantiles describe the spread over the data (X, Y) at a common
sampling noise. The chain noise of each per-instance ratio is given next to it (its standard error) and is to be
compared with the spread.

Statistics. Per instance and b (function merged_records, the loop of tb_merge.merge_bruns on the tasks of one
instance; tb_merge.chain_stats, signed_along, dist_ratio, gap_ratio are imported, not rewritten), at each checkpoint:
pooled bias in the three metrics (nuclear norm of the gradient, excess loss, distance to the minimizer at the mean over
chains of the tail averages) with their noise floors and jackknife standard errors, ratios to Muon(2b), one-run means
(mean over chains of the metric of each chain's tail average), medians of the last iterate with their bootstrap
standard errors. At T, for a method m and a reference r (every method against Muon(2b); at b = 8 the three SAGA
methods against R2), function pair:
    one     ratio of the one-run means (excess loss, distance, gradient norm), s.e. by the delta method (independent
            chains; the formula of analyze.py);
    pool    ratio of the pooled values, a ratio of BIASES (gradient norm: tb_merge.kept_ratio with the nuclear norm;
            excess loss: tb_merge.gap_ratio; distance: tb_merge.dist_ratio; delete-one jackknife over the chains of
            both), the numerator in units of its noise floor and "resolved" when it is above three floors (nine for
            the excess loss, a squared quantity: the rules of analyze.py, resolved, gap_resolved, dist_resolved); an
            unresolved ratio is an upper limit, value + 2 s.e.; and the signed fraction of the bias of Muon(2b)
            (tb_merge.signed_along), which has no positive floor;
    last    ratio of the medians over chains of the last iterate (excess loss, distance), s.e. from the bootstrap
            s.e. of the two medians.
Across the instances where both methods have all their tasks, at T (function summary): number of instances, minimum,
10 %, 25 %, 50 %, 75 %, 90 % quantiles (numpy.quantile, linear interpolation) and maximum of each ratio; the number
of instances where the ratio is below 1 (the method is better than its reference) and where it is so by more than two
standard errors; for the pooled ratios, the number of instances under their floors, and a second summary in which
each unresolved value is replaced by its upper limit; a quantile of that second summary is flagged as a limit (and
printed with "<") when an instance that entered by its upper limit lies at or above it, because the true value of
that instance can only lower the quantile (limits strictly below a quantile leave it unchanged). The pooled values are
not debiased: the norm or the excess loss of a noisy mean is positive at its noise floor even without bias, which is
what the floors measure. The number of instances whose DENOMINATOR is under its floors is stored too
(n_ref_unresolved): there a ratio is not a limit of anything. Then the rank of instance 4 (values recomputed from results/bias_law/two_batch/phaseB_runs.json by the same function) among
the n + 1 values (rank 1 = smallest ratio). The one-run ratios of R1 and R2 are also summarized at every checkpoint.
Exact methods (saga_muon_nuc, saga_euclid; b = 8): their distance to W_LS is at the error of the computed W_LS (a solve
of the normal equations, 4e-12 to 3e-11 depending on the instance), so next to the count of instances under the
threshold 1e-11 of analyze.py the finalize stores the count under 1e-9 (analyze.lim) and the distance between the
limits of the two exact methods, which does not involve W_LS (keys abs.<method>.n_minimizer_level and exact).

Validation (--validate, results in runsx_validation.json):
  replay  this file's task builder and run_one with inst = 4, b = 8, seed SEED, for muon_2b and R2, must reproduce
          bit for bit the per-chain arrays (tail averages and last iterates) of the main shards
          (results/bias_law/two_batch/shards/Bruns). run_task draws its stream step by step, whatever T and the
          checkpoints, so a task with the horizon T' = T/8 and the checkpoint T/8 is the beginning of the main
          task: the default replay (--replay-T 30000) checks the first checkpoint, --replay-T 60000 the first two,
          --replay-T 240000 all four (it is the full task). The same two tasks are also run up to T/8 without the pin
          (PB.set_instance alone; --no-control skips them), to show what the pin changes on the machine of the
          validation.
  merge   merged_records applied to the main shards of instance 4 (with the minimizer and the second-moment matrix
          stored in phaseB_runs.json) must reproduce every number of phaseB_runs.json
          (all batch sizes, methods and checkpoints, exact equality); the function pair applied to instance 4,
          formatted as analyze.py does, must give the macros of the note (report_numbers.json: 6.4 %, 0.56, ...); pair
          from the JSON alone (the path used for the rank of instance 4) must agree with pair from the arrays; the
          three floor rules must agree with the functions of analyze.py on every row.

Usage (from the study directory):
    python3 extra/x_pool.py pool --names runsx --workers W [--smoke]     the tasks (one process per shard)
    python3 extra/x_runsx.py --plan                                      shards, tasks, estimated core-hours
    python3 extra/x_runsx.py --finalize [--smoke] [--workers 1]          statistics of the finished shards (full run:
                                                                         about 10 minutes of one core on the development
                                                                         machine, 5 minutes with --workers 2)
    python3 extra/x_runsx.py --validate [replay|merge|all] [--replay-T 30000] [--no-control] [--workers 2]
Outputs (results/bias_law/two_batch/extra/): runsx_parts/ (one file per shard: the per-chain arrays), runsx.json
(design, missing shards, per-instance ratios at T, summaries across instances), runsx_instances.json (the records of
the main merge for every instance, method and checkpoint; a few MB), runsx_macros.json, runsx_validation.json; with
--smoke: runsx_parts_smoke/, runsx_smoke.json, runsx_smoke_instances.json, runsx_smoke_macros.json.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x_common as XC  # noqa: E402

import tb_slurm as TS  # noqa: E402
import tb_merge as TM  # noqa: E402

NAME = "runsx"
PREFIX = "Xrunsx"
SEED = TS.SEED                                   # 20261210: seeds SEED + j, as tb_slurm.plan_Bruns
MAIN_INST = 4                                    # the instance of the note (paper's Figure 3)
N_SAMPLES = 2000
INSTS = {8: tuple(range(100, 164)), 32: tuple(range(100, 124))}
METHODS = {8: tuple(TS.B_NTASK), 32: ("muon_2b", "R1", "R2")}
SAGA = ("saga_muon_fixed", "saga_muon_nuc", "saga_euclid")
# Shards of one instance: (methods, tasks per shard). Durations of the shards: see DUR below and --plan.
# A task of 128 chains cannot be cut without changing its random stream: at b = 32 a shard is one task.
LAYOUT = {8: ((("muon_b",), 2), (SAGA, 3), (("muon_2b",), 2), (("naive",), 2), (("R1",), 2), (("R2",), 2)),
          32: ((("muon_2b",), 1), (("R1",), 1), (("R2",), 1))}
SMOKE = {"T": 400, "chains": 4, "ntask": 2, "insts": {8: (100, 101, 102), 32: (100, 101)}}
# Pairs (method, reference) whose ratios are computed at T.
PAIRS = {8: tuple((m, "muon_2b") for m in TS.B_NTASK if m != "muon_2b") + tuple((m, "R2") for m in SAGA),
         32: (("R1", "muon_2b"), ("R2", "muon_2b"))}

# Seconds of one task at T = 240000 (128 chains; 64 with a table), one core.
# DUR_MAIN: mean of the "seconds" stored by the main phase in shards/Bruns (10 December 2026, morning: nodes of 28
# cores, every core busy, nice 19; full-size tasks). DUR_HERE: measured on 10 December 2026 (evening) on the development
# machine (16 threads, nice 19, two processes at a time, other users' load; its cores reported 1.2 GHz of 3.8 during
# the runs, cause not established): tasks of T/8 steps at b = 8 and of T/16 steps at b = 32, times 8 and 16 (linear
# extrapolation; the two full-size tasks of the replay gave 322 s for muon_2b and 411 s for R2 at b = 8, against 338
# and 448 extrapolated). Peak memory: 79 MB (76 to 79 MB measured again by the review, every kind of task).
# DUR_RUN (review): median of the "seconds" of the 2032 tasks of the run itself, 10 December 2026, 19:35 to 19:52, on
# 26 nodes (16 pools of 16 workers, 3 of 24, 7 of 28; 524 workers): the 28-core nodes follow DUR_MAIN, the 16-core
# ones are about 1.2 times slower; the development machine was four times slower than any of them that evening.
# RUN_MEASURED: the sum of the "seconds" of the 1200 shards and their extremes (no failed shard).
DUR_RUN = {("muon_b", 8): 58, ("muon_2b", 8): 100, ("naive", 8): 112, ("R1", 8): 111, ("R2", 8): 128,
           ("saga_muon_fixed", 8): 54, ("saga_muon_nuc", 8): 84, ("saga_euclid", 8): 39,
           ("muon_2b", 32): 287, ("R1", 32): 316, ("R2", 32): 326}
RUN_MEASURED = {"core_hours": 88.3, "longest_shard_min": 9.7, "median_shard_min": 4.2, "shortest_shard_min": 1.3}
DUR_MAIN = {("muon_b", 8): 50, ("muon_2b", 8): 83, ("naive", 8): 108, ("R1", 8): 101, ("R2", 8): 112,
            ("saga_muon_fixed", 8): 42, ("saga_muon_nuc", 8): 65, ("saga_euclid", 8): 30,
            ("muon_2b", 32): 282, ("R1", 32): 289, ("R2", 32): 319}
DUR_HERE = {("muon_b", 8): 191, ("muon_2b", 8): 338, ("naive", 8): 397, ("R1", 8): 392, ("R2", 8): 448,
            ("saga_muon_fixed", 8): 199, ("saga_muon_nuc", 8): 285, ("saga_euclid", 8): 140,
            ("muon_2b", 32): 1177, ("R1", 32): 1249, ("R2", 32): 1298}
ROUNDING = 1e-11                                 # analyze.py: tail averages below this are rounding of the running sum
# analyze.lim: a pooled gradient norm below 1e-9 is "the rounding error of the computed minimizer". ROUNDING was set on
# instance 4, whose W_LS (normal equations) is 8e-12 from the common limit of the exact methods; on the other instances
# that error is often above 1e-11 (review, on the 64 instances of the run, W_LS of the development machine: 4e-12 to
# 3.1e-11; the two exact methods are under ROUNDING on 12 instances of 64, under MINIMIZER on 64 of 64, and within
# 1.6e-13 of each other on every instance), so the count under ROUNDING says little about the methods. Two statements
# that do not depend on that threshold are stored next to it: the count under MINIMIZER, and the distance between the
# limits of the two exact methods EXACT, which does not involve W_LS.
MINIMIZER = 1e-9
EXACT = ("saga_muon_nuc", "saga_euclid")

ONE = {"gap": ("tail_gap_mean", "tail_gap_se"), "dist": ("tail_dist_mean", "tail_dist_se"),
       "grad": ("tail_gnorm_mean", "tail_gnorm_se")}
LAST = {"gap": ("last_gap_median", "last_gap_median_se"), "dist": ("last_dist_median", "last_dist_median_se")}
ABS = ("bias", "pooled_gap", "pooled_dist", "tail_gap_mean", "tail_dist_mean", "tail_gnorm_mean", "last_gap_median",
       "last_dist_median")
QUANT = (("q10", 0.10), ("q25", 0.25), ("median", 0.50), ("q75", 0.75), ("q90", 0.90))


# ----------------------------------------------------------------------------------------------------------------------
# plan and task
# ----------------------------------------------------------------------------------------------------------------------
def chains_of(method, smoke=False):
    return SMOKE["chains"] if smoke else (64 if method.startswith("saga") else 128)      # as tb_slurm.plan_Bruns


def ntask_of(method, smoke=False):
    return min(TS.B_NTASK[method], SMOKE["ntask"]) if smoke else TS.B_NTASK[method]


def make_task(inst, method, b, j, T=TS.B_T, smoke=False):
    """Task j of a method on an instance: the tuple of tb_slurm.plan_Bruns with the instance in front."""
    return (inst, method, b, T, chains_of(method, smoke), SEED + j, (T // 8, T // 4, T // 2, T))


def tasks(smoke=False):
    """The shards: a pure function of the constants above."""
    T = SMOKE["T"] if smoke else TS.B_T
    insts = SMOKE["insts"] if smoke else INSTS
    shards = []
    for b in (8, 32):
        for inst in insts[b]:
            for methods, per in LAYOUT[b]:
                ts = [make_task(inst, m, b, j, T, smoke) for m in methods for j in range(ntask_of(m, smoke))]
                shards.extend(TS.cut(ts, per))
    return shards


def pin_instance(inst, pin=True):
    """PB.set_instance(inst), then Y recomputed with elementwise operations in a fixed order (see the docstring): the
    same bits on any machine, those of the nodes of the main phase. The generator calls are those of ls_problem
    (muon/theory_checks/make_paper_figures.py): X must come out identical and Y within rounding, or the function
    stops. W_LS is solved again from the pinned Y. Returns the module and the number of entries of Y that changed."""
    import phaseB_dynamics as PB
    PB.set_instance(inst, N_SAMPLES)
    if not pin:
        return PB, None
    rng = np.random.default_rng(inst)
    X = rng.standard_normal((N_SAMPLES, 3)) * np.array([1.0, 0.6, 0.3])
    X[:, 0] = 1.0
    W0 = rng.standard_normal((2, 3))
    noise = 0.5 * (rng.standard_exponential((N_SAMPLES, 2)) - 1.0)
    P = [X[:, None, j] * W0[None, :, j] for j in range(3)]
    Y = ((P[0] + P[1]) + P[2]) + noise
    assert np.array_equal(X, PB.X), f"instance {inst}: ls_problem no longer draws X as pin_instance does"
    dev = float(np.abs(Y - PB.Y).max())
    assert dev < 1e-13, f"instance {inst}: pinned Y at {dev:.1e} of ls_problem's Y"
    changed = int((Y != PB.Y).sum())
    PB.Y = Y
    PB.W_LS = np.linalg.solve(X.T @ X, X.T @ Y).T
    return PB, changed


def run_one(task, pin=True):
    """One task of the main phase on the instance carried by the task (pin=False: validation only)."""
    inst, method, b, T, C, seed, cps = task
    PB, changed = pin_instance(inst, pin)            # the pool starts a fresh process per shard: nothing is inherited
    r = PB.run_task((method, b, T, C, seed, list(cps)))
    r.update(seed=seed, inst=inst, W_ls=PB.W_LS.copy(), y_entries_pinned=changed)
    return r


# ----------------------------------------------------------------------------------------------------------------------
# statistics of one instance
# ----------------------------------------------------------------------------------------------------------------------
def merged_records(res, W_ls, Sig):
    """The loop of tb_merge.merge_bruns on the results `res` of ONE instance (any batch sizes): the records of
    phaseB_runs.json["runs"], and the per-chain arrays {(method, b): (tail, last)} of shape (checkpoints, chains, K, d).
    """
    arrays, recs = {}, []
    for m in TS.B_NTASK:
        for b in sorted({r["b"] for r in res if r["method"] == m}):
            rb = sorted([r for r in res if r["method"] == m and r["b"] == b], key=lambda r: r["seed"])
            assert len({r["seed"] for r in rb}) == len(rb), (m, b)
            tail = np.concatenate([r["tail"] for r in rb], axis=1); last = np.concatenate([r["last"] for r in rb], axis=1)
            arrays[(m, b)] = (tail, last)
            recs.append({"method": m, "b": b, "tasks": len(rb), "seconds": float(sum(r["seconds"] for r in rb)),
                         "checkpoints": [TM.chain_stats(tail[j], last[j], W_ls, Sig) for j in range(tail.shape[0])]})
    for rec in recs:                                         # ratios to Muon(2b), same b and checkpoint
        m, b = rec["method"], rec["b"]
        if m == "muon_2b" or ("muon_2b", b) not in arrays:
            continue
        for j, e in enumerate(rec["checkpoints"]):
            tm, tr = arrays[(m, b)][0][j], arrays[("muon_2b", b)][0][j]
            e["signed_fraction_of_muon_2b"], e["signed_fraction_of_muon_2b_se"] = TM.signed_along(tm, tr, W_ls, Sig)
            e["dist_ratio_to_muon_2b"], e["dist_ratio_to_muon_2b_se"] = TM.dist_ratio(tm, tr, W_ls)
            e["gap_ratio_to_muon_2b"], e["gap_ratio_to_muon_2b_se"] = TM.gap_ratio(tm, tr, W_ls, Sig)
    return recs, arrays


def floors(e):
    """Pooled values of one (method, b, checkpoint) with their noise floors, and whether each is resolved: above three
    floors for a norm, nine for the excess loss (analyze.py: resolved, gap_resolved, dist_resolved)."""
    fl = {"grad": (e["bias"], e["bias_noise_floor"], 3.0), "gap": (e["pooled_gap"], e["pooled_gap_floor"], 9.0),
          "dist": (e["pooled_dist"], float(np.sqrt(e["tail_var_trace"] / e["chains"])), 3.0)}
    return {k: {"value": v, "floor": f, "floors": (v / f if f > 0 else None), "resolved": bool(v > c * f)}
            for k, (v, f, c) in fl.items()}


def delta_ratio(a, sa, b, sb):
    """a / b for two independent estimates and its s.e. by the delta method (the formula of analyze.py)."""
    if not b > 0:
        return None, None
    r = a / b
    se = r * float(np.hypot(sa / a, sb / b)) if (a > 0 and sa is not None and sb is not None) else None
    return float(r), se


def pair(em, er, ref, arr=None, W_ls=None, Sig=None):
    """Ratios of a method to a reference at one checkpoint. em, er: their records (dicts of tb_merge.chain_stats, with
    the ratios to Muon(2b) added by the merge). arr = (tail of the method, tail of the reference), (chains, K, d): the
    pooled ratios get a jackknife s.e.; without arr (instance 4, read from phaseB_runs.json) they use what the JSON
    holds."""
    out = {"one": {}, "last": {}, "pool": {}}
    for k, (a, s) in ONE.items():
        out["one"][k] = dict(zip(("ratio", "se"), delta_ratio(em[a], em[s], er[a], er[s])))
    for k, (a, s) in LAST.items():
        out["last"][k] = dict(zip(("ratio", "se"), delta_ratio(em[a], em.get(s), er[a], er.get(s))))
    fm, fr = floors(em), floors(er)
    to_m2b = ref == "muon_2b" and "gap_ratio_to_muon_2b" in em
    for k in ("grad", "gap", "dist"):
        if k == "grad":
            if arr is not None:
                r, se = TM.kept_ratio(lambda d: TM.nuc(d @ Sig), arr[0], arr[1], W_ls)
                kind = "jackknife"
            else:
                r, se = delta_ratio(em["bias"], em["bias_se"], er["bias"], er["bias_se"])
                kind = "delta"
        elif to_m2b:                                         # computed by the merge (jackknife)
            key = "gap_ratio_to_muon_2b" if k == "gap" else "dist_ratio_to_muon_2b"
            r, se, kind = em[key], em[key + "_se"], "jackknife"
        elif arr is not None:
            r, se = TM.gap_ratio(arr[0], arr[1], W_ls, Sig) if k == "gap" else TM.dist_ratio(arr[0], arr[1], W_ls)
            kind = "jackknife"
        else:
            r, se, kind = fm[k]["value"] / fr[k]["value"], None, "none"
        out["pool"][k] = {"ratio": float(r), "se": (None if se is None else float(se)), "se_kind": kind,
                          "floors": fm[k]["floors"], "resolved": fm[k]["resolved"], "ref_resolved": fr[k]["resolved"],
                          "limit": (None if se is None else float(r + 2.0 * se))}
    if to_m2b:
        out["pool"]["signed_grad"] = {"ratio": em["signed_fraction_of_muon_2b"],
                                      "se": em["signed_fraction_of_muon_2b_se"], "se_kind": "jackknife"}
    return out


def instance_stats(job):
    """Everything about one (b, instance): job = (b, inst, results of its finished tasks, {method: planned tasks})."""
    b, inst, res, planned = job
    PB, _ = pin_instance(inst)
    W_ls, Sig = PB.W_LS.copy(), PB.SIG.copy()
    dev = max(float(np.abs(r["W_ls"] - W_ls).max()) for r in res)        # the solve is LAPACK: last bits vary with the node
    assert dev < 1e-9, f"instance {inst}: the minimizer stored by a task is at {dev:.1e} of ls_problem's"
    assert all(r["inst"] == inst and r["b"] == b for r in res)
    recs, arrays = merged_records(res, W_ls, Sig)
    R = {rec["method"]: rec for rec in recs}
    have = {m: (R[m]["tasks"] if m in R else 0) for m in planned}
    complete = {m: have[m] == planned[m] for m in planned}
    lam = np.linalg.eigvalsh(Sig)
    out = {"b": b, "inst": inst, "tasks": {m: [have[m], planned[m]] for m in planned}, "complete": complete,
           "core_seconds": float(sum(r["seconds"] for r in res)), "W_ls_deviation": dev,
           "tasks_on_nodes_where_the_pin_changed_Y": int(sum(bool(r.get("y_entries_pinned")) for r in res)),
           "W_ls": W_ls.tolist(), "sigma": Sig.tolist(),
           "sigma_eigenvalues": [float(v) for v in lam], "sigma_cond": float(lam[-1] / lam[0]),
           "W_ls_norm": float(np.linalg.norm(W_ls)), "pairs": {}, "one_by_checkpoint": {}, "abs": {}}
    for m, rec in R.items():
        e = rec["checkpoints"][-1]
        out["abs"][m] = {k: e[k] for k in ABS}
        out["abs"][m].update(chains=e["chains"], floors=floors(e),
                             rounding=bool(max(e["bias"], e["tail_dist_mean"]) < ROUNDING),
                             minimizer_level=bool(max(e["bias"], e["tail_dist_mean"]) < MINIMIZER))
    if EXACT[0] in R and EXACT[1] in R:      # two exact methods: the distance between their limits does not involve W_LS
        ta, tb = arrays[(EXACT[0], b)][0][-1].mean(0), arrays[(EXACT[1], b)][0][-1].mean(0)
        out["exact_apart"] = float(np.linalg.norm(ta - tb))
        out["exact_to_W_ls"] = float(np.linalg.norm(0.5 * (ta + tb) - W_ls))
    for m, ref in PAIRS[b]:
        if m in R and ref in R:
            cm, cr = R[m]["checkpoints"], R[ref]["checkpoints"]
            out["pairs"][f"{m}/{ref}"] = pair(cm[-1], cr[-1], ref, (arrays[(m, b)][0][-1], arrays[(ref, b)][0][-1]),
                                             W_ls, Sig)
            if m in ("R1", "R2"):
                out["one_by_checkpoint"][f"{m}/{ref}"] = {
                    k: [delta_ratio(cm[j][a], cm[j][s], cr[j][a], cr[j][s])[0] for j in range(len(cm))]
                    for k, (a, s) in ONE.items()}
    return out, recs


# ----------------------------------------------------------------------------------------------------------------------
# statistics across instances
# ----------------------------------------------------------------------------------------------------------------------
def summary(values, limit=None, ref=None, se=None):
    """Summary across instances of {inst: value}: n, min, quantiles (numpy.quantile, linear interpolation), max, the
    number of values below 1. limit = {inst: True when the value is an upper limit}: a quantile is flagged as a limit
    (key q_is_limit) when an instance that entered by its upper limit lies at or above the lower of the two order
    statistics the quantile interpolates: the true value of that instance may be anywhere below its limit, which can
    only lower the quantile; limits that lie strictly below the quantile do not change it. (q_rests_on_limit is the
    narrower statement that one of the two interpolated order statistics is itself a limit.) ref: the value of instance
    4, ranked among the n + 1 values (rank 1 = smallest). se = {inst: s.e. of the value}: counts of values away from 1
    by more than two s.e."""
    items = sorted((float(v), i) for i, v in values.items() if v is not None and np.isfinite(v))
    n = len(items)
    out = {"n": n, "not_finite": len(values) - n}
    if n == 0:
        return out
    v = np.array([x for x, _ in items]); ids = [i for _, i in items]
    out.update({"min": float(v[0]), "max": float(v[-1]), "inst_min": ids[0], "inst_max": ids[-1],
                "mean": float(v.mean()), "n_below_one": int((v < 1.0).sum())})
    for name, q in QUANT:
        out[name] = float(np.quantile(v, q))
    if limit is not None:
        lim = [bool(limit[i]) for i in ids]
        top = max((j for j, x in enumerate(lim) if x), default=-1)           # highest rank held by an upper limit
        out.update({"n_limits": int(sum(lim)), "min_is_limit": top >= 0, "max_is_limit": lim[-1],
                    "min_rests_on_limit": lim[0], "max_rests_on_limit": lim[-1]})
        for name, q in QUANT:
            h = (n - 1) * q
            out[name + "_is_limit"] = bool(top >= int(np.floor(h)))
            out[name + "_rests_on_limit"] = bool(lim[int(np.floor(h))] or lim[int(np.ceil(h))])
    if se is not None:
        s = np.array([se[i] if se.get(i) is not None else np.nan for i in ids], float)
        out.update({"n_below_one_2se": int((v + 2.0 * s < 1.0).sum()), "n_above_one_2se": int((v - 2.0 * s > 1.0).sum()),
                    "median_se": (float(np.nanmedian(s)) if np.isfinite(s).any() else None)})
    if ref is not None and np.isfinite(ref):
        out["instance4"] = {"value": float(ref), "rank": 1 + int((v < ref).sum()), "of": n + 1,
                            "n_below": int((v < ref).sum()), "n_above": int((v > ref).sum())}
    return out


def across_pair(P, P4):
    """Summaries of one pair across instances. P = {inst: pair dict}, P4 = pair dict of instance 4 or None."""
    out = {"one": {}, "last": {}, "pool": {}, "pool_with_limits": {}}
    g4 = (lambda *ks: None) if P4 is None else (lambda *ks: _get(P4, ks))
    for stat in ("one", "last"):
        for k in (ONE if stat == "one" else LAST):
            out[stat][k] = summary({i: p[stat][k]["ratio"] for i, p in P.items()}, ref=g4(stat, k, "ratio"),
                                   se={i: p[stat][k]["se"] for i, p in P.items()})
    for k in ("grad", "gap", "dist"):
        unres = {i: not p["pool"][k]["resolved"] for i, p in P.items()}
        out["pool"][k] = summary({i: p["pool"][k]["ratio"] for i, p in P.items()}, ref=g4("pool", k, "ratio"),
                                 se={i: p["pool"][k]["se"] for i, p in P.items()})
        out["pool"][k].update({"n_unresolved": int(sum(unres.values())),
                               "n_ref_unresolved": int(sum(not p["pool"][k]["ref_resolved"] for p in P.values())),
                               "instance4_resolved": (None if P4 is None else P4["pool"][k]["resolved"])})
        out["pool_with_limits"][k] = summary(
            {i: (p["pool"][k]["limit"] if unres[i] else p["pool"][k]["ratio"]) for i, p in P.items()}, limit=unres)
    if P and all("signed_grad" in p["pool"] for p in P.values()):
        out["pool"]["signed_grad"] = summary({i: p["pool"]["signed_grad"]["ratio"] for i, p in P.items()},
                                             ref=g4("pool", "signed_grad", "ratio"))
        out["pool"]["signed_grad"]["median_se"] = float(np.median([p["pool"]["signed_grad"]["se"] for p in P.values()]))
    return out


def _get(d, keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def main_instance():
    """Instance 4 from results/bias_law/two_batch/phaseB_runs.json: {b: {"pairs": ..., "abs": ..., "one_by_checkpoint"}}
    by the functions used for the other instances (no per-chain array: see pair)."""
    path = os.path.join(XC.MAIN, "phaseB_runs.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        J = json.load(fh)
    R = {(r["method"], r["b"]): r for r in J["runs"]}
    out = {"T": J["T"], "checkpoints": J["checkpoints"]}
    for b in PAIRS:
        ent = {"pairs": {}, "abs": {}, "one_by_checkpoint": {}}
        for m in METHODS[b]:
            if (m, b) in R:
                e = R[(m, b)]["checkpoints"][-1]
                ent["abs"][m] = {k: e[k] for k in ABS}
                ent["abs"][m].update(chains=e["chains"], floors=floors(e))
        for m, ref in PAIRS[b]:
            if (m, b) in R and (ref, b) in R:
                cm, cr = R[(m, b)]["checkpoints"], R[(ref, b)]["checkpoints"]
                ent["pairs"][f"{m}/{ref}"] = pair(cm[-1], cr[-1], ref)
                if m in ("R1", "R2"):
                    ent["one_by_checkpoint"][f"{m}/{ref}"] = {
                        k: [delta_ratio(cm[j][a], cm[j][s], cr[j][a], cr[j][s])[0] for j in range(len(cm))]
                        for k, (a, s) in ONE.items()}
        out[str(b)] = ent
    return out


def clean(o):
    """Plain Python for JSON: numpy scalars and arrays converted, non-finite numbers replaced by None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def dump_compact(name, obj):
    """One-line JSON for the large file of records (atomic, in the directory of x_common.dump)."""
    path = os.path.join(XC.OUT, name)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, separators=(",", ":"))
    os.replace(tmp, path)
    return path


# ----------------------------------------------------------------------------------------------------------------------
# finalize
# ----------------------------------------------------------------------------------------------------------------------
def finalize(smoke=False, workers=1):
    import x_pool as XP
    t0 = time.time()
    tag = NAME + ("_smoke" if smoke else "")
    plan = tasks(smoke)
    done_tasks, results, missing, nshards = XP.load(NAME, smoke)
    planned = defaultdict(Counter)                           # (b, inst) -> {method: number of tasks}
    for shard in plan:
        for t in shard:
            planned[(t[2], t[0])][t[1]] += 1
    by = defaultdict(list)
    for t, r in zip(done_tasks, results):
        assert (r["inst"], r["method"], r["b"], r["seed"], r["T"]) == (t[0], t[1], t[2], t[5], t[3]), t
        by[(t[2], t[0])].append(r)
    T = plan[0][0][3]; cps = list(plan[0][0][6])
    print(f"{NAME}{' (smoke)' if smoke else ''}: {nshards - len(missing)}/{nshards} shards finished, "
          f"{len(done_tasks)}/{sum(len(s) for s in plan)} tasks, {len(by)}/{len(planned)} (b, instance) with data")
    if missing:
        head = ",".join(map(str, missing[:20])) + ("..." if len(missing) > 20 else "")
        print(f"MISSING SHARDS: {len(missing)} of {nshards} ({head}); the statistics below use, for each ratio, the "
              f"instances where both methods have all their tasks")
    jobs = [(b, inst, by[(b, inst)], dict(planned[(b, inst)])) for (b, inst) in sorted(by)]
    if workers > 1 and len(jobs) > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            outs = pool.map(instance_stats, jobs, chunksize=1)
    else:
        outs = [instance_stats(j) for j in jobs]
    inst_out = defaultdict(dict); records = defaultdict(dict)
    for (b, inst, _, _), (st, recs) in zip(jobs, outs):
        inst_out[b][inst] = st; records[b][inst] = recs
    main4 = main_instance()
    across = {}
    for b in PAIRS:
        S = inst_out.get(b, {})
        m4 = main4.get(str(b)) if main4 else None
        ent = {"instances_planned": len({i for (bb, i) in planned if bb == b}), "instances_with_data": len(S),
               "instances_complete": int(sum(all(s["complete"].values()) for s in S.values())),
               "complete_per_method": {m: int(sum(s["complete"].get(m, False) for s in S.values())) for m in METHODS[b]},
               "pairs": {}, "abs": {}, "one_by_checkpoint": {}}
        for m, ref in PAIRS[b]:
            key = f"{m}/{ref}"
            P = {i: s["pairs"][key] for i, s in S.items() if key in s["pairs"] and s["complete"][m] and s["complete"][ref]}
            ent["pairs"][key] = across_pair(P, m4["pairs"].get(key) if m4 else None)
            ent["pairs"][key]["instances"] = sorted(P)
            if m in ("R1", "R2"):
                ent["one_by_checkpoint"][key] = {
                    k: [summary({i: S[i]["one_by_checkpoint"][key][k][j] for i in P},
                                ref=((_get(m4, ("one_by_checkpoint", key, k)) or [None] * len(cps))[j]
                                     if m4 and not smoke else None))
                        for j in range(len(cps))] for k in ONE}
        for m in METHODS[b]:
            A = {i: s["abs"][m] for i, s in S.items() if m in s["abs"] and s["complete"][m]}
            ent["abs"][m] = {k: summary({i: a[k] for i, a in A.items()}, ref=_get(m4, ("abs", m, k))) for k in ABS}
            for k in ABS:
                ent["abs"][m][k].pop("n_below_one", None)
            ent["abs"][m]["n_rounding"] = int(sum(a["rounding"] for a in A.values()))
            ent["abs"][m]["n_minimizer_level"] = int(sum(a["minimizer_level"] for a in A.values()))
            ent["abs"][m]["chains"] = sorted({a["chains"] for a in A.values()})
        if all(x in METHODS[b] for x in EXACT):
            ok = {i: s for i, s in S.items() if "exact_apart" in s and all(s["complete"][x] for x in EXACT)}
            ent["exact"] = {k: summary({i: s[k] for i, s in ok.items()}) for k in ("exact_apart", "exact_to_W_ls")}
            for k in ent["exact"]:
                ent["exact"][k].pop("n_below_one", None)
        across[str(b)] = ent
    val_path = os.path.join(XC.OUT, f"{NAME}_validation.json")
    validation = None
    if os.path.exists(val_path):
        with open(val_path) as fh:
            validation = json.load(fh)
    design = dict(name=NAME, smoke=smoke, T=T, checkpoints=cps, seed=SEED, n=N_SAMPLES,
                  instances={str(b): sorted({i for (bb, i) in planned if bb == b}) for b in PAIRS},
                  methods={str(b): list(METHODS[b]) for b in METHODS},
                  tasks_per_method={m: ntask_of(m, smoke) for m in TS.B_NTASK},
                  chains_per_task={m: chains_of(m, smoke) for m in TS.B_NTASK},
                  seeds=("phaseB_dynamics.run_task: SeedSequence([SEED + j, 2, method id, b]), j the task of the method; "
                         "the instance is not in the tag: same sampling indices on every instance (and as the main "
                         "phase on instance 4), common random numbers across instances"),
                  lengths="eta_t = 0.3 (1 + t/200)^(-3/4)", tail="average of the iterates over (t/2, t]",
                  quantiles="numpy.quantile, linear interpolation",
                  floors="resolved = pooled value above 3 noise floors (9 for the excess loss); else upper limit = ratio + 2 s.e.",
                  main_instance=("ls_problem(n=2000, seed=4), values recomputed from phaseB_runs.json; in a smoke run "
                                 "its horizon differs from the smoke horizon: its ranks are then meaningless"))
    res = {"meta": XC.meta(**design), "shards": nshards, "shards_done": nshards - len(missing),
           "missing_shards": missing, "tasks_done": len(done_tasks), "tasks_planned": sum(len(s) for s in plan),
           "core_seconds": float(sum(r["seconds"] for r in results)), "finalize_seconds": None,
           "instance4": main4, "across": across,
           "instances": {str(b): {str(i): inst_out[b][i] for i in sorted(inst_out[b])} for b in sorted(inst_out)},
           "validation": validation}
    res = clean(res)
    res["finalize_seconds"] = time.time() - t0
    XC.dump(f"{tag}.json", res)
    dump_compact(f"{tag}_instances.json", clean({
        "meta": res["meta"], "missing_shards": missing, "format": "records of tb_merge.merge_bruns (phaseB_runs.json['runs'])",
        "instances": {str(b): {str(i): records[b][i] for i in sorted(records[b])} for b in sorted(records)}}))
    mac = macros(res, tag)
    XC.write_macros(tag, mac)
    report(res, mac, tag)
    return res


# ----------------------------------------------------------------------------------------------------------------------
# macros
# ----------------------------------------------------------------------------------------------------------------------
WORD = {8: "Eight", 32: "Thirtytwo"}
MM = {"R2/muon_2b": "", "R1/muon_2b": "Rone", "saga_muon_fixed/R2": "SagaMuon", "saga_muon_nuc/R2": "SagaNuc",
      "saga_euclid/R2": "Saga"}
LABEL = {"muon_b": "Muon(b)", "muon_2b": "Muon(2b)", "naive": "naive (weight 2)", "R1": "R1", "R2": "R2",
         "saga_muon_fixed": "SAGA+Muon with the lengths eta_t", "saga_muon_nuc": "SAGA+Muon with the paper's scaled length",
         "saga_euclid": "Euclidean SAGA"}
METRIC = {"gap": ("Loss", "excess loss F - F(W_LS)"), "dist": ("Dist", "distance to the minimizer |. - W_LS|_F"),
          "grad": ("Grad", "nuclear norm of grad F")}
QNAME = (("Med", "median", "median"), ("Lo", "q10", "10 % quantile"), ("Hi", "q90", "90 % quantile"),
         ("Qa", "q25", "25 % quantile"), ("Qb", "q75", "75 % quantile"), ("Min", "min", "minimum"),
         ("Max", "max", "maximum"))


def fmt(x, percent, up=False):
    """A ratio as the note prints it: in percent (two decimals below 1, one below 10, none above, as analyze.rng_str)
    or as a fraction with two decimals; in both cases three decimals below 0.1 and scientific notation below 0.01, so
    that a nonzero value never prints as 0.00; up: rounded upwards (upper limits)."""
    if x is None or not np.isfinite(x):
        return "--"
    v = 100.0 * x if percent else x
    if v == 0:
        return "0"
    if 0 < v < 0.0095:
        if not up:
            return XC.sci(v)
        e = int(np.floor(np.log10(v)))                       # as analyze.sci_up: mantissa rounded upwards
        m = np.ceil(v / 10.0 ** e * 10 - 1e-9) / 10
        if m >= 10.0:
            m, e = m / 10.0, e + 1
        return f"{m:.1f}\\cdot10^{{{e}}}"
    d = (3 if v < 0.095 else 2 if v < 0.995 else 1 if v < 9.95 else 0) if percent else (2 if v >= 0.095 else 3)
    if up:
        v = np.ceil(v * 10 ** d - 1e-9) / 10 ** d
    return f"{v:.{d}f}"


def macros(res, tag):
    src = f"results/bias_law/two_batch/extra/{tag}.json"
    T = res["meta"]["design"]["T"]
    mac = {}

    def put(name, tex, prov):
        name = PREFIX + name
        assert name.isalpha() and name not in mac, name
        mac[name] = (str(tex), prov)

    put("Shards", str(res["shards"]), f"{src}: shards (planned)")
    put("ShardsMissing", str(len(res["missing_shards"])), f"{src}: len(missing_shards), of {res['shards']} planned")
    put("Steps", str(T), f"{src}: meta.design.T")
    for b, w in WORD.items():
        A = res["across"][str(b)]
        chains = {m: A["abs"][m]["chains"] for m in METHODS[b]}
        put(f"InstPlanned{w}", str(A["instances_planned"]), f"{src}: across.{b}.instances_planned "
            f"(ls_problem(n={N_SAMPLES}, seed) for the seeds of meta.design.instances.{b})")
        put(f"InstComplete{w}", str(A["instances_complete"]), f"{src}: across.{b}.instances_complete, instances where "
            f"every method has all its tasks")
        for key in [f"{m}/{ref}" for m, ref in PAIRS[b]]:
            if key not in MM:
                continue
            m, ref = key.split("/")
            E = A["pairs"][key]; mm = MM[key]
            n = E["one"]["gap"]["n"]
            base = (f"b = {b}, T = {T}, {LABEL[m]} ({'/'.join(map(str, chains[m]))} chains per instance) over "
                    f"{LABEL[ref]} ({'/'.join(map(str, chains[ref]))} chains), across the {n} instances where both have "
                    f"all their tasks")
            if mm == "":
                put(f"Inst{w}", str(n), f"{src}: across.{b}.pairs.{key}.one.gap.n, instances where R2 and Muon(2b) have "
                    f"all their tasks (the sample of every R2 / Muon(2b) distribution at b = {b})")
            if n == 0:
                continue
            quants = QNAME if mm in ("", "Rone") else QNAME[:3]
            for stat, sname, what in (("one", "One", "ratio of the means over chains of the {} of one chain's tail average"),
                                      ("last", "Last", "ratio of the medians over chains of the {} of the last iterate")):
                for k in E[stat]:
                    short, long_ = METRIC[k]
                    percent = k == "gap"
                    S = E[stat][k]
                    unit = "percent" if percent else "fraction"
                    for qn, qk, ql in quants:
                        put(f"{mm}{sname}{short}{qn}{w}", fmt(S[qk], percent),
                            f"{src}: across.{b}.pairs.{key}.{stat}.{k}.{qk}; {ql} of the {what.format(long_)}; {base}; "
                            f"{unit}; median s.e. of one instance's ratio {fmt(S.get('median_se'), percent)}")
                    put(f"{mm}{sname}Better{short}{w}", str(S["n_below_one"]),
                        f"{src}: across.{b}.pairs.{key}.{stat}.{k}.n_below_one; number of the {n} instances where the "
                        f"{what.format(long_)} is below 1 ({LABEL[m]} better than {LABEL[ref]}); {base}; "
                        f"{S['n_below_one_2se']} by more than two s.e., {S['n_above_one_2se']} above 1 by more than two s.e.")
                    if "instance4" in S:
                        i4 = S["instance4"]
                        put(f"{mm}{sname}{short}Rank{w}", str(i4["rank"]),
                            f"{src}: across.{b}.pairs.{key}.{stat}.{k}.instance4.rank; rank of instance 4 (value "
                            f"{fmt(i4['value'], percent)} {unit}, from phaseB_runs.json) among the {i4['of']} values, "
                            f"1 = smallest ratio; {i4['n_below']} instances below, {i4['n_above']} above; {base}")
                        put(f"{mm}{sname}{short}Four{w}", fmt(i4["value"], percent),
                            f"{src}: across.{b}.pairs.{key}.{stat}.{k}.instance4.value; the same ratio on instance 4 "
                            f"(ls_problem(n=2000, seed=4)) from phaseB_runs.json; {unit}")
            for k in ("grad", "gap", "dist"):
                short, long_ = METRIC[k]
                S, L = E["pool"][k], E["pool_with_limits"][k]
                thr = "nine" if k == "gap" else "three"
                for qn, qk, ql in quants:
                    lim = L[qk + "_is_limit"]
                    put(f"{mm}Pool{short}{qn}{w}", ("<" if lim else "") + fmt(L[qk], True, up=lim),
                        f"{src}: across.{b}.pairs.{key}.pool_with_limits.{k}.{qk} (flag {qk}_is_limit); {ql} of the ratio "
                        f"of the {long_} at the mean over chains of the tail averages (a ratio of biases; neither term is "
                        f"debiased: each is positive at its noise floor even without bias); an instance whose numerator "
                        f"is under {thr} noise floors ({S['n_unresolved']} of {n}) enters by its upper limit ratio + 2 "
                        f"jackknife s.e., and the quantile is printed with '<' when such an instance lies at or above it "
                        f"(its true value can only lower the quantile; {L['n_limits']} limits, the quantile rests on one: "
                        f"{L[qk + '_rests_on_limit']}); denominator under its floors in {S['n_ref_unresolved']} of {n} "
                        f"instances (there the ratio is not a limit of anything); raw estimate of this quantile "
                        f"{fmt(S[qk], True)}; {base}; percent")
                put(f"{mm}Pool{short}Unres{w}", str(S["n_unresolved"]),
                    f"{src}: across.{b}.pairs.{key}.pool.{k}.n_unresolved; number of the {n} instances where the pooled "
                    f"{long_} of {LABEL[m]} is under {thr} noise floors (reference under its floors: "
                    f"{S['n_ref_unresolved']}); {base}")
                if "instance4" in S:
                    i4 = S["instance4"]
                    put(f"{mm}Pool{short}Rank{w}", str(i4["rank"]),
                        f"{src}: across.{b}.pairs.{key}.pool.{k}.instance4.rank; rank of instance 4 (raw estimate "
                        f"{fmt(i4['value'], True)} percent, resolved: {S['instance4_resolved']}) among the {i4['of']} raw "
                        f"estimates, 1 = smallest; {i4['n_below']} instances below, {i4['n_above']} above; {base}")
            if "signed_grad" in E["pool"]:
                S = E["pool"]["signed_grad"]
                for qn, qk, ql in quants[:3]:
                    put(f"{mm}PoolSigned{qn}{w}", f"{100 * S[qk]:.1f}" if abs(100 * S[qk]) < 9.95 else f"{100 * S[qk]:.0f}",
                        f"{src}: across.{b}.pairs.{key}.pool.signed_grad.{qk}; {ql} of the signed fraction of the bias of "
                        f"Muon(2b) kept by {LABEL[m]} (tb_merge.signed_along; no positive floor); median jackknife s.e. "
                        f"of one instance {100 * S['median_se']:.2f}; {base}; percent")
        for m, mm in (("saga_muon_fixed", "SagaMuon"), ("saga_muon_nuc", "SagaNuc"), ("saga_euclid", "Saga")):
            if m in A["abs"] and A["abs"][m]["tail_dist_mean"]["n"] > 0:
                S = A["abs"][m]
                n = S["tail_dist_mean"]["n"]
                put(f"{mm}DistMax{w}", XC.sci(S["tail_dist_mean"]["max"]),
                    f"{src}: across.{b}.abs.{m}.tail_dist_mean.max; largest over the {n} instances of the mean over "
                    f"{'/'.join(map(str, S['chains']))} chains of the distance to W_LS of one chain's tail average, at T = {T} "
                    f"(median over instances {XC.sci(S['tail_dist_mean']['median'])}); W_LS is the solution of the normal "
                    f"equations computed on the machine of the finalize: below about 1e-10 this distance is the rounding "
                    f"error of that solve (8e-12 on instance 4) and its digits depend on the machine")
                put(f"{mm}Rounding{w}", str(S["n_rounding"]),
                    f"{src}: across.{b}.abs.{m}.n_rounding; number of the {n} instances where the pooled gradient norm "
                    f"and the one-run distance of {LABEL[m]} are both below {ROUNDING:g} (the rounding rule of analyze.py, "
                    f"set on instance 4 where the computed W_LS is 8e-12 from the limit of the exact methods; elsewhere "
                    f"the error of the computed W_LS can exceed it: read {PREFIX}{mm}Minimizer{w} and "
                    f"{PREFIX}ExactApartMax{w} with it)")
                put(f"{mm}Minimizer{w}", str(S["n_minimizer_level"]),
                    f"{src}: across.{b}.abs.{m}.n_minimizer_level; number of the {n} instances where the pooled gradient "
                    f"norm and the one-run distance of {LABEL[m]} are both below {MINIMIZER:g} (analyze.lim: below "
                    f"{MINIMIZER:g} a pooled gradient norm is the rounding error of the computed minimizer)")
        if A.get("exact", {}).get("exact_apart", {}).get("n", 0) > 0:
            S = A["exact"]
            n = S["exact_apart"]["n"]
            put(f"ExactApartMax{w}", XC.sci(S["exact_apart"]["max"]),
                f"{src}: across.{b}.exact.exact_apart.max; largest over the {n} instances of the Frobenius distance "
                f"between the mean over chains of the tail averages of {LABEL[EXACT[0]]} and that of {LABEL[EXACT[1]]}, at "
                f"T = {T} (median {XC.sci(S['exact_apart']['median'])}); it does not involve W_LS")
            put(f"ExactToMinimizerMax{w}", XC.sci(S["exact_to_W_ls"]["max"]),
                f"{src}: across.{b}.exact.exact_to_W_ls.max; largest over the {n} instances of the Frobenius distance "
                f"between the midpoint of those two means and the W_LS computed by the finalize (normal equations): the "
                f"error of the computed minimizer, the level under which no distance to W_LS can be read (median "
                f"{XC.sci(S['exact_to_W_ls']['median'])}; 8e-12 on instance 4)")
    return mac


def report(res, mac, tag):
    """Printed summary of a finalize."""
    for b in PAIRS:
        A = res["across"][str(b)]
        print(f"b = {b}: {A['instances_complete']}/{A['instances_planned']} instances complete "
              f"({A['instances_with_data']} with data)")
        for key, E in A["pairs"].items():
            n = E["one"]["gap"]["n"]
            if n == 0:
                print(f"  {key:26s} no instance with all the tasks of both methods")
                continue
            line = f"  {key:26s} n={n:2d}"
            for stat, k, pc in (("one", "gap", True), ("one", "dist", False), ("pool", "grad", True), ("pool", "gap", True),
                                ("pool", "dist", True), ("last", "gap", True), ("last", "dist", False)):
                S = E[stat][k]
                r4 = f" r4={S['instance4']['rank']}/{S['instance4']['of']}" if "instance4" in S else ""
                extra = f" unres={S['n_unresolved']}" if stat == "pool" else f" <1:{S['n_below_one']}"
                line += (f" | {stat}.{k}{' %' if pc else ''} {fmt(S.get('median'), pc)} [{fmt(S.get('q10'), pc)}, "
                         f"{fmt(S.get('q90'), pc)}]{extra}{r4}")
            print(line)
    print(f"written {tag}.json, {tag}_instances.json, {tag}_macros.json ({len(mac)} macros) in "
          f"results/bias_law/two_batch/extra/; core-seconds of the finished tasks {res['core_seconds']:.0f}; "
          f"finalize {res['finalize_seconds']:.0f} s")
    if res["missing_shards"]:
        print(f"INCOMPLETE: {len(res['missing_shards'])} of {res['shards']} shards are missing (listed in {tag}.json)")
    else:
        print("all shards present")


# ----------------------------------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------------------------------
def _leaves(a, b, path=""):
    """Pairs of leaves of two JSON structures that must be identical: (path, a, b) where they differ; count of leaves."""
    if isinstance(a, dict) and isinstance(b, dict):
        bad, n = ([(path, "keys", sorted(set(a) ^ set(b)))] if set(a) != set(b) else []), 0
        for k in a:
            if k in b:
                d, c = _leaves(a[k], b[k], f"{path}.{k}")
                bad += d; n += c
        return bad, n
    if isinstance(a, list) and isinstance(b, list):
        bad, n = ([(path, "len", (len(a), len(b)))] if len(a) != len(b) else []), 0
        for i, (x, y) in enumerate(zip(a, b)):
            d, c = _leaves(x, y, f"{path}[{i}]")
            bad += d; n += c
        return bad, n
    return ([] if a == b else [(path, a, b)]), 1


def _replay_job(job):
    task, pin = job
    return run_one(task, pin=pin)


def validate_replay(T_replay, workers=2, control=True):
    """This file's make_task and run_one on instance 4 against the per-chain arrays of the main shards; then the same
    tasks without the pin of the instance data (what the BLAS kernel of this machine changes)."""
    assert not TS.SM, "TB_SMOKE is set: the main shards are not the smoke shards"
    main, missing, _ = TS.load("Bruns")
    full = TS.B_T
    assert T_replay in (full // 8, full // 4, full // 2, full), "the replay horizon must be a checkpoint of the main run"
    out = {"T_replay": T_replay, "tasks": []}
    todo = []
    for m in ("muon_2b", "R2"):
        t = make_task(MAIN_INST, m, 8, 0)                    # the main task: seed SEED, 128 chains, T = 240000
        cps = tuple(c for c in t[6] if c <= T_replay)
        todo.append(t[:3] + (T_replay,) + t[4:6] + (cps,))   # its beginning (the full task when T_replay = T)
    ok = True
    first = [t[:3] + (full // 8,) + t[4:6] + ((full // 8,),) for t in todo]      # the control stops at the first checkpoint
    for pin in ((True, False) if control else (True,)):
        todo = todo if pin else first
        jobs = [(t, pin) for t in todo]
        if workers > 1:
            from multiprocessing import Pool
            with Pool(2) as pool:
                got = pool.map(_replay_job, jobs, chunksize=1)
        else:
            got = [_replay_job(j) for j in jobs]
        for t, r in zip(todo, got):
            ref = [x for x in main if (x["method"], x["b"], x["seed"]) == (t[1], t[2], t[5])]
            assert len(ref) == 1, f"main shard of {t[1]} b={t[2]} seed={t[5]} not found ({len(missing)} main shards missing)"
            ref = ref[0]
            idx = [ref["checkpoints"].index(c) for c in t[6]]
            row = {"method": t[1], "b": t[2], "seed": t[5], "inst": t[0], "chains": t[4], "checkpoints": list(t[6]),
                   "pinned": pin, "y_entries_pinned": r["y_entries_pinned"], "seconds": r["seconds"],
                   "main_seconds": ref["seconds"]}
            for k in ("tail", "last"):
                a, c = r[k], ref[k][idx]
                row[k + "_identical"] = bool(a.shape == c.shape and np.array_equal(a, c))
                row[k + "_max_abs_diff"] = float(np.abs(a - c).max()) if a.shape == c.shape else None
                row[k + "_numbers"] = int(a.size)
                if pin:
                    ok &= row[k + "_identical"]
            out["tasks"].append(row)
            how = (f"run_one (Y pinned; the pin changed {r['y_entries_pinned']} of {2 * N_SAMPLES} entries of Y here)" if pin
                   else "without the pin (Y from the BLAS kernel of this machine)")
            print(f"replay {t[1]:8s} b={t[2]} inst={t[0]} seed={t[5]} T'={t[3]} checkpoints {list(t[6])}, {how}: "
                  f"tail identical to the main shard: {row['tail_identical']} ({row['tail_numbers']} numbers, max |diff| "
                  f"{row['tail_max_abs_diff']:.1e}), last iterate identical: {row['last_identical']} (max |diff| "
                  f"{row['last_max_abs_diff']:.1e}); {r['seconds']:.0f} s here, {ref['seconds']:.0f} s for the full task "
                  f"in the main phase")
    out["ok"] = bool(ok)
    print(f"REPLAY {'OK: run_one reproduces the main shards bit for bit' if ok else 'FAILED'}")
    return out


def validate_merge():
    """merged_records, pair and floors on the main shards of instance 4 against phaseB_runs.json, the macros of the
    note and the rules of analyze.py."""
    import phaseB_dynamics as PB
    assert not TS.SM, "TB_SMOKE is set: the main shards are not the smoke shards"
    t0 = time.time()
    out = {}
    main, missing, _ = TS.load("Bruns")
    with open(os.path.join(XC.MAIN, "phaseB_runs.json")) as fh:
        J = json.load(fh)
    PB.set_instance(MAIN_INST, N_SAMPLES)
    W_ls, Sig = np.array(J["W_ls"]), np.array(J["sigma"])    # those of the main merge (a LAPACK solve: node-dependent bits)
    out["W_ls_of_this_machine"] = {"identical_to_phaseB_runs": bool(np.array_equal(W_ls, PB.W_LS)),
                                   "max_abs_diff": float(np.abs(W_ls - PB.W_LS).max()),
                                   "sigma_identical": bool(np.array_equal(Sig, PB.SIG))}
    recs, arrays = merged_records(main, W_ls, Sig)
    mine = json.loads(json.dumps(recs))
    bad, n = _leaves(mine, J["runs"])
    out["merge"] = {"records": len(mine), "numbers_compared": n, "different": len(bad), "first_differences": bad[:5],
                    "main_shards_missing": len(missing), "ok": not bad and len(mine) == len(J["runs"])}
    print(f"merge: merged_records on the main shards of instance 4 vs phaseB_runs.json: {len(mine)} records "
          f"(method, b), {n} numbers compared, {len(bad)} different -> {'OK: identical' if out['merge']['ok'] else 'FAILED'}")
    for d in bad[:5]:
        print("   ", d)
    # pair: from the arrays and from the JSON alone
    R = {(r["method"], r["b"]): r for r in recs}
    main4 = main_instance()
    worst, npair = 0.0, 0
    for b in PAIRS:
        for m, ref in PAIRS[b]:
            pa = pair(R[(m, b)]["checkpoints"][-1], R[(ref, b)]["checkpoints"][-1], ref,
                      (arrays[(m, b)][0][-1], arrays[(ref, b)][0][-1]), W_ls, Sig)
            pj = main4[str(b)]["pairs"][f"{m}/{ref}"]
            for stat in ("one", "last", "pool"):
                for k in pa[stat]:
                    x, y = pa[stat][k]["ratio"], pj[stat][k]["ratio"]
                    worst = max(worst, abs(x - y) / abs(y)); npair += 1
                    if stat == "pool" and k != "signed_grad":
                        assert pa[stat][k]["resolved"] == pj[stat][k]["resolved"]
    out["pair_json_vs_arrays"] = {"ratios": npair, "max_relative_difference": worst, "ok": worst < 1e-9}
    print(f"pair: instance 4 from phaseB_runs.json alone vs from the per-chain arrays: {npair} ratios, largest relative "
          f"difference {worst:.1e} -> {'OK' if worst < 1e-9 else 'FAILED'}")
    # the macros of the note
    rep_path = os.path.join(XC.MAIN, "report_numbers.json")
    checks = []
    try:
        import analyze as AN
        with open(rep_path) as fh:
            REP = json.load(fh)
        for b, w in WORD.items():
            for m, mm in (("R1", "Rone"), ("R2", "Rtwo")):
                p = pair(R[(m, b)]["checkpoints"][-1], R[("muon_2b", b)]["checkpoints"][-1], "muon_2b",
                         (arrays[(m, b)][0][-1], arrays[("muon_2b", b)][0][-1]), W_ls, Sig)
                mine_ = {f"BtailGapRatio{mm}{w}": f"{100 * p['one']['gap']['ratio']:.1f}",
                         f"BtailRatio{mm}{w}": f"{p['one']['dist']['ratio']:.2f}",
                         f"BrunGapKept{mm}{w}": AN.pct(p["pool"]["gap"]["ratio"], p["pool"]["gap"]["se"]),
                         f"BrunDistKept{mm}{w}": AN.pct(p["pool"]["dist"]["ratio"], p["pool"]["dist"]["se"]),
                         f"BrunFrac{mm}{w}": AN.pct(p["pool"]["signed_grad"]["ratio"], p["pool"]["signed_grad"]["se"]),
                         f"BgainRun{mm}{w}": f"{1.0 / p['pool']['grad']['ratio']:.1f}",
                         f"BlastGapRatioPm{mm}{w}": f"{100 * p['last']['gap']['ratio']:.0f}\\pm{100 * p['last']['gap']['se']:.0f}"}
                if m == "R2":
                    mine_[f"BlastRatioPmRtwo{w}"] = f"{p['last']['dist']['ratio']:.2f}\\pm{p['last']['dist']['se']:.2f}"
                for k, v in mine_.items():
                    checks.append({"macro": k, "mine": v, "note": REP.get(k, {}).get("tex"), "ok": REP.get(k, {}).get("tex") == v})
        nflag = 0
        for rec in recs:
            for e in rec["checkpoints"]:
                f = floors(e)
                assert f["grad"]["resolved"] == bool(AN.resolved(e)) and f["gap"]["resolved"] == bool(AN.gap_resolved(e)) \
                    and f["dist"]["resolved"] == bool(AN.dist_resolved(e)), (rec["method"], rec["b"])
                nflag += 3
        assert ROUNDING == AN.ROUNDING
        out["note_macros"] = {"checks": checks, "ok": all(c["ok"] for c in checks)}
        out["floor_rules"] = {"flags_compared": nflag, "ok": True}
        print(f"note: {sum(c['ok'] for c in checks)}/{len(checks)} macros of report_numbers.json reproduced by pair on "
              f"instance 4 -> {'OK' if out['note_macros']['ok'] else 'FAILED'}")
        for c in checks:
            if not c["ok"] or c["macro"] in ("BtailGapRatioRtwoEight", "BtailRatioRtwoEight", "BtailGapRatioRtwoThirtytwo",
                                             "BtailRatioRtwoThirtytwo"):
                print(f"    {c['macro']:30s} mine {c['mine']:14s} note {c['note']}")
        print(f"floors: {nflag} resolved flags identical to analyze.resolved, gap_resolved, dist_resolved -> OK")
    except ImportError as exc:                               # analyze.py needs matplotlib
        out["note_macros"] = {"skipped": f"analyze.py could not be imported ({exc})"}
        print(f"note and floor rules: SKIPPED, analyze.py could not be imported ({exc})")
    out["seconds"] = time.time() - t0
    out["ok"] = bool(out["merge"]["ok"] and out["pair_json_vs_arrays"]["ok"] and out.get("note_macros", {}).get("ok", True))
    print(f"MERGE VALIDATION {'OK' if out['ok'] else 'FAILED'} ({out['seconds']:.0f} s)")
    return out


def validate(which="all", T_replay=TS.B_T // 8, workers=2, control=True):
    path = os.path.join(XC.OUT, f"{NAME}_validation.json")
    val = {}
    if os.path.exists(path):
        with open(path) as fh:
            val = json.load(fh)
    stamp = XC.meta(what="validation of x_runsx.py")
    if which in ("all", "replay"):
        val[f"replay_T{T_replay}"] = dict(validate_replay(T_replay, workers, control), meta=stamp)
    if which in ("all", "merge"):
        val["merge"] = dict(validate_merge(), meta=stamp)
    XC.dump(f"{NAME}_validation.json", clean(val))
    return val


# ----------------------------------------------------------------------------------------------------------------------
def print_plan():
    for smoke in (False, True):
        plan = tasks(smoke)
        nt = sum(len(s) for s in plan)
        print(f"{'smoke' if smoke else 'full '} plan: {len(plan)} shards, {nt} tasks")
        if smoke:
            continue
        print(f"  measured on the run itself (10 December 2026): {RUN_MEASURED['core_hours']:.0f} core-hours; shard: median "
              f"{RUN_MEASURED['median_shard_min']:.1f} min, shortest {RUN_MEASURED['shortest_shard_min']:.1f} min, longest "
              f"{RUN_MEASURED['longest_shard_min']:.1f} min")
        for label, dur in (("median task durations of the run (26 cluster nodes)", DUR_RUN),
                           ("main-phase durations (28-core nodes)", DUR_MAIN),
                           ("durations measured on the development machine", DUR_HERE)):
            if not all((t[1], t[2]) in dur for s in plan for t in s):
                print(f"  {label}: not available")
                continue
            sh = np.array([sum(dur[(t[1], t[2])] for t in s) for s in plan], float)
            print(f"  {label}: {sh.sum() / 3600:.0f} core-hours; shard: median {np.median(sh) / 60:.1f} min, "
                  f"shortest {sh.min() / 60:.1f} min, longest {sh.max() / 60:.1f} min")
            for b in PAIRS:
                sb = sum(dur[(t[1], t[2])] for s in plan for t in s if t[2] == b)
                print(f"    b = {b:2d}: {len(INSTS[b])} instances, {sum(1 for s in plan if s[0][2] == b)} shards, "
                      f"{sum(len(s) for s in plan if s[0][2] == b)} tasks, {sb / 3600:.1f} core-hours "
                      f"({sb / 3600 / len(INSTS[b]):.2f} per instance)")
        print("  ceiling given for this run: 200 core-hours. To cut, before any shard is started (the plan must be the "
              "same on every node): first the instances at b = 32 (INSTS[32]), then the instances at b = 8 (INSTS[8])")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--validate", nargs="?", const="all", choices=("all", "replay", "merge"))
    ap.add_argument("--replay-T", type=int, default=TS.B_T // 8, help="horizon of the replay (a checkpoint of the main run)")
    ap.add_argument("--no-control", action="store_true", help="replay: skip the two tasks without the pin of Y")
    ap.add_argument("--workers", type=int, default=None, help="processes of --finalize (default 1) and of the replay (default 2)")
    a = ap.parse_args()
    if a.plan:
        print_plan()
    elif a.validate:
        validate(a.validate, a.replay_T, 2 if a.workers is None else a.workers, not a.no_control)
    elif a.finalize:
        finalize(a.smoke, 1 if a.workers is None else a.workers)
    else:
        ap.print_help()
