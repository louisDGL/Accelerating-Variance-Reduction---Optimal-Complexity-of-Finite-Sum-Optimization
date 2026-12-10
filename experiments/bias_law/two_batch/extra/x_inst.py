"""Complementary run "inst" of the two-batch study (10 December 2026, evening): is instance 4 typical?

Question. The verdict of the note rests on ONE finite sum (the paper's Figure 3, ls_problem(n=2000, seed=4)): the
zero of the corrected mean field sqrt2 Phi_2b - Phi_b keeps, of the zero of Muon at batch 2b, 11 % of the gradient
norm, 5.9 % of the excess loss and 56 % of the distance to the minimizer at b = 8. Are these kept fractions typical of
the problem class, or a property of that instance?

Design, fixed before any result. The zeros of the four mean fields (Muon(b), Muon(2b), corrected with the weight
sqrt2, "naive" with the weight 2) exactly as the main phases "Bzeros"/"Bzeros2" compute them for the instances 4, 5, 6:
a task is (inst, b, rep, S, seed) and run_one calls tb_slurm.run_bzero on it unchanged (phaseB_dynamics.set_instance,
then phaseB_dynamics.zero_task: S nested pairs of half-batches drawn with replacement, common random numbers, root
finder started at W_LS). Sizes: 64 fresh instances ls_problem(n=2000, seed) with seed = 100, ..., 163 (same generating
law as instance 4: only the draw of the inputs, of the true matrix and of the residuals changes; the scales of the
inputs, n and the size 2 x 3 do not), b in (1, 2, 4, 8, 16, 32, 64), S = 500000 pairs per replication, 16 replications
per (instance, b) for b <= 8 and 64 for b >= 16 (the budget of instance 4): 16384 tasks.
Seeds: the stream of a task is SeedSequence([20261210 + 1000 inst, 1, b, rep]) (zero_task through run_bzero). The
first tag is 20361210, ..., 20424210 here, against 20265210, 20266210, 20267210 for the zeros of the main phases and
20261209, ..., 20261218 or small integers for every other stream of the study: no stream is shared (checked by
--validate on the full lists of tags).
Shards: one task per shard for b <= 2 (3 to 5 minutes), four for b >= 4 (about 5 minutes). The list is ordered in four
tiers, so that a cut is a truncation that keeps the shards already written valid (KEEP_TIERS):
  0  b = 2, ..., 64, replications 0-15       1  b >= 16, replications 16-31
  2  b >= 16, replications 32-63             3  b = 1 (the most expensive, outside the range 2 <= b <= 64 of the note)

Statistics (finalize). Per instance and b: the summary of tb_merge.merge_bzeros itself, run on the results of this
pool instead of the shards of the main phases (its two readers are redirected for the time of the call; no formula
is copied): gradient norm, excess loss and distance of the mean root of each field with their jackknife standard
errors, ratios to Muon(2b) in excess loss and distance and signed fraction (paired jackknife), share of the squared
distance along the flattest eigenvector of Sigma, eigenvalues of Sigma, exact batch-one zero. Added per cell, with
functions of tb_merge: the ratio of the gradient norms with a paired jackknife (tb_merge.kept_ratio; the main merge
stores the two norms, analyze.py combines them by the delta method: also stored); the noise floors of the mean root
(tb_merge.chain_stats applied to the replications: sign-flip floor of the nuclear norm, sqrt(tr Cov / R) for the
distance, tr(Sigma Cov) / (2 R) for the excess loss), "resolved" = numerator and denominator above three floors (nine
for the excess loss), and the upper limit value + 2 s.e. (the conventions of analyze.py).
Convention for a noisy mean root. The main merge does NOT debias the excess loss nor the distance (it stores a
debiased gradient norm, "gnorm_debiased"). The kept fractions reported here follow the main merge (not debiased), and
a debiased version is stored next to each: excess loss minus tr(Sigma Cov)/(2 R), which is exactly the delete-one
jackknife estimate of the noise contribution of a quadratic function of a mean; squared distance minus tr Cov / R;
gradient norm: the main merge's own "gnorm_debiased".
Across the instances (a cell (instance, b) enters with at least half of its planned replications, MIN_REPS_FRACTION;
the others are listed), for each b, each weight (sqrt2, 2) and each metric (gradient norm, excess loss, its square root,
distance, signed fraction): median, quartiles, 10 % and 90 % quantiles (numpy, linear interpolation), minimum,
maximum of the kept fraction, for the three versions (as merged, debiased, with the unresolved cells replaced by their
upper limits); number of instances below 1 (a gain) and below 1 by two standard errors; number of resolved cells;
value and rank of instance 4 (and of 5, 6) taken from results/bias_law/two_batch/phaseB_zeros.json. The same pooled
over the cells with 2 <= b <= 64. Spearman rank correlations across instances, at each b, between the kept fraction
and (a) lambda_min / lambda_max of Sigma, (b) the flat-direction share of the corrected zero and of Muon(2b)'s zero.

Validation (--validate, about two minutes, two processes).
  1. Replay: run_one on instance 5, b = 8, replications 0 and 1 with the seeds of the main phase, compared with
     results/bias_law/two_batch/shards/Bzeros/: the roots, gradient norms, distances, residuals and success flags of
     the four fields must be IDENTICAL BIT FOR BIT. The replay runs in fresh processes with
     OPENBLAS_CORETYPE=Prescott: W @ A of zero_task goes through the matrix product of OpenBLAS, whose kernel depends
     on the processor, and the nodes that wrote the stored shards ran the kernel "Prescott" (the fallback of OpenBLAS
     0.3.18, the library of this numpy, for a processor it does not know). Proof (review of 2026-12-10): with that
     kernel forced the stored task is reproduced bit for bit on a machine whose own kernel is Haswell; with Haswell
     the roots differ by at most 2.4e-15 (entries of W of order one), with Sandybridge by 1.8e-15, with Nehalem by
     1e-16 to 3e-14 on a small task; two runs with the same kernel are identical. Every task of this run stores the
     kernel of its node ("blas_kernel"; finalize counts them): a result is reproduced on any machine by forcing it.
  2. The summary of this script on all stored replications of the instances 4, 5, 6 against phaseB_zeros.json, number
     by number (same replications, so the difference must be zero or the rounding of another machine).
  3. Identities between the two code paths on those cells: tb_merge.chain_stats and merge_bzeros give the same norm,
     distance, excess loss and flat share; this script's delete-one jackknife equals tb_merge.kept_ratio; the debiased
     excess loss equals the jackknife bias correction R est - (R - 1) mean(leave-one-out).
  4. Rerun determinism (bit for bit with the same BLAS kernel) and the size of the kernel effect (small task).
  5. Streams: the tags of the 16384 tasks are distinct and disjoint from those of the main zeros.
  6. The removal of failed roots (see "Root finder" below): on a copy of the stored replications of instance 5, b = 8
     with one corrected root put back at W_LS and one root of Muon(b) marked as failed, the summary must be identical
     to the summary computed without those replications.

Macros (inst_macros.json; every value in percent unless it is a count, a rank or a correlation). Name =
Xinst + weight ("" for sqrt2, "Naive" for 2) + metric (Grad, Gap, GapRoot, Dist, Signed) + statistic + batch size in
words (One, ..., SixtyFour) or "Range" (cells with 2 <= b <= 64). Statistics: Med, Qten, Qninety, Qlow, Qhigh, Min,
Max (as merged); MedDeb (debiased), DebShift (largest change by debiasing), MedLim, QninetyLim, MaxLim (unresolved
cells at their upper limit), Unres (unresolved cells), Gain / GainSure (cells below 1 / below 1 by two s.e.), Count;
RankFour, RankOf, Four (rank and value of instance 4); for Range also MedLo, MedHi (extreme medians over b).
XinstRho<metric><Eig|Flat|FlatMuon><b> and XinstRhoP...: rank correlations and p-values. Xinst[Naive]Nonconv<b>,
Xinst[Naive]Resid<b>: instances with a root that missed the tolerance of the root finder, largest field residual.
XinstN, XinstPlanned, XinstPairs, XinstMissingShards, XinstEigRatioMin, XinstEigRatioMax. The provenance of every
statistic gives the number of instances, of replications, of resolved numerators and of roots that missed the tolerance.

Root finder. hybr does not converge to its tolerance where the empirical field is discontinuous (batches of one or
two samples: fields with Phi_2b at b = 1, Phi_b at b = 2; residual of the field up to 1e-4, as in phaseB_zeros.json):
these roots are kept and the summary keeps "all_success" and "max_residual". On the 64 instances it also FAILED
outright for 56 roots at b = 1 and b = 2 (residual of the field from 1e-3 to 0.13, once the starting point W_LS itself,
which made tb_merge.merge_bzeros divide by zero). A root with a residual above RESID_WARN = 1e-3 is not used: the
replication is removed whole if the root is one of Muon(2b), corrected or weight 2 (32 replications at b = 1, none at
b >= 2), only the root of Muon(b) otherwise (13 at b = 2). Everything removed is listed in inst.json (root_finder) and
counted in the provenance of every macro; --validate checks the rule on a corrupted copy of stored replications.
Known limits. The 64 instances share the input scales
(1, 0.6, 0.3): lambda_min / lambda_max of Sigma varies by a few percent only, so correlation (a) has little range.

Usage (from the study directory):
    python3 extra/x_inst.py --plan                         shards, tasks, estimated core-hours
    python3 extra/x_pool.py pool --names inst --workers W  one node of the pool (add --smoke for the tiny version)
    python3 extra/x_inst.py --finalize [--smoke]           statistics from the shards that exist
    python3 extra/x_inst.py --validate
Outputs (results/bias_law/two_batch/extra/): inst_parts/ (one file per shard), inst.json (design, conventions,
across-instance statistics, per-instance table, missing shards), inst_cells.json (per instance and b: the summary in
the format of phaseB_zeros.json plus the floors; compact), inst_macros.json; with --smoke: inst_parts_smoke/,
inst_smoke.json, inst_smoke_cells.json, inst_smoke_macros.json.
"""
import argparse
import contextlib
import io
import json
import os
import pickle
import resource
import subprocess
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import x_common as XC  # noqa: E402

import tb_slurm as T  # noqa: E402
import tb_merge as TM  # noqa: E402
import phaseB_dynamics as PB  # noqa: E402

NAME = "inst"
SEED = 20261210                                  # the seed of the main phases (tb_slurm.SEED); the instance shifts it
INSTANCES = tuple(range(100, 164))               # 64 fresh instances ls_problem(n=2000, seed)
BATCHES = (1, 2, 4, 8, 16, 32, 64)
S_PAIRS = 500_000
REPS = {1: 16, 2: 16, 4: 16, 8: 16, 16: 64, 32: 64, 64: 64}      # the budget of instance 4 in the main phases
PER_SHARD = {1: 1, 2: 1, 4: 4, 8: 4, 16: 4, 32: 4, 64: 4}        # tasks per shard
# Priority tiers: (b, first replication, one past the last). To cut the cost, lower KEEP_TIERS: the list of shards is
# truncated, the indices of the kept shards do not move. First cut: b = 1 (tier 3), then replications 32-63 (tier 2).
TIERS = (((2, 0, 16), (4, 0, 16), (8, 0, 16), (16, 0, 16), (32, 0, 16), (64, 0, 16)),
         ((16, 16, 32), (32, 16, 32), (64, 16, 32)),
         ((16, 32, 64), (32, 32, 64), (64, 32, 64)),
         ((1, 0, 16),))
KEEP_TIERS = 4
RANGE_B = (2, 4, 8, 16, 32, 64)                  # the range of batch sizes of the note's verdict
# A cell (instance, b) enters the across-instance statistics only with at least this fraction of its planned
# replications (and at least two): when shards are missing, a cell left with 4 replications of 64 has twice to four
# times the noise of the others and would set the minimum, the maximum and the rank of instance 4.
MIN_REPS_FRACTION = 0.5
# Residual of a field at a "root" above which the root is a failure of the root finder and is not used. The empirical
# field of a batch of one or two samples is discontinuous (jumps of order 1 / S): residuals up to 1.1e-4 at S = 500000
# in the main phases (b = 1, 2), up to 6e-4 in the smoke test (S = 8000). Above 1e-3 a residual is not explained by
# that (threshold fixed before the results of this run were read). In the run of 2026-12-10 the root finder returned
# 56 such roots at b = 1 and b = 2 (residuals up to 0.13, the size of the field itself; one root left at its starting
# point W_LS), none at b >= 4, none in the main phases. Rule (summarize): a replication with such a root for Muon(2b),
# the corrected field or the weight 2 is removed whole (the fields of a replication are paired); a failed root of
# Muon(b) alone removes only the Muon(b) root (Muon(b) enters no kept fraction). Everything removed is listed.
RESID_WARN = 1e-3
RATIO_FIELDS = ("muon_2b", "corrected", "naive")   # the fields of the kept fractions
# The kernel of OpenBLAS on the nodes that computed the stored shards of the main phases (its fallback for a processor
# that OpenBLAS 0.3.18 does not know): the replay of --validate forces it and is then exact (see the docstring).
REPLAY_KERNEL = "Prescott"
SMOKE_INSTANCES, SMOKE_BATCHES, SMOKE_REPS, SMOKE_S = (100, 101, 102), (1, 8, 16), 2, 8000

# Durations of one task, seconds of one core (measured 2026-12-10).
# SEC_HERE: this script's author's machine (8 cores / 16 threads, AVX2, two processes running), one task each on
#   instance 100 (b = 8: instance 5). b = 1 and b = 2 measured at S = 250000 and doubled (the cost is linear in S for a
#   given number of field evaluations): b = 1: 126.4 s (instance 100), 152.5 s (163), 118.2 s (131), mean 132.4;
#   b = 2: 97.2 s (instance 100), 109.4 s (163), mean 103.3. The number of field evaluations of the root finder
#   varies with the instance and the replication at b <= 2 (discontinuous fields). SEC_HERE_MAX: the slowest of them.
#   Review of the same day: b = 64 on instance 163 80.3 s and 1.28 GB; b = 8 (replay) 65 to 67 s.
# SEC_MAIN: mean over the 28 shards per b of the main phase "Bzeros" (instances 4, 5, 6; 28-core nodes under a full
#   pool), read from the "seconds" of the shards; SEC_MAIN_MAX their maximum.
SEC_HERE = {1: 264.7, 2: 206.6, 4: 69.3, 8: 65.8, 16: 66.4, 32: 73.9, 64: 80.8}
SEC_HERE_MAX = {1: 305.0, 2: 218.8, 4: 69.3, 8: 67.4, 16: 66.4, 32: 73.9, 64: 80.8}
SEC_MAIN = {1: 181.4, 2: 158.6, 4: 77.7, 8: 75.9, 16: 68.8, 32: 72.8, 64: 72.1}
SEC_MAIN_MAX = {1: 257.4, 2: 243.7, 4: 121.7, 8: 116.8, 16: 111.4, 32: 116.8, 64: 120.4}
PEAK_GB = {1: 0.3, 2: 0.3, 4: 0.38, 8: 0.42, 16: 0.49, 32: 0.73, 64: 1.28}   # peak RSS of one task (b <= 2: 0.21 at S/2)
# The run itself (cluster, evening of 2026-12-10, 5632 shards, none missing), read from its shards: mean and largest
# seconds of a task per b; 409.3 core-hours in all; longest shards 804 s (b = 2, one task), 608 s (b = 64, four tasks),
# 577 s (b = 1), none above 15 minutes; peak RSS 1.27 GB (b = 64).
SEC_RUN = {1: 235.2, 2: 193.1, 4: 74.0, 8: 69.8, 16: 69.5, 32: 70.8, 64: 76.4}
SEC_RUN_MAX = {1: 576.6, 2: 803.7, 4: 150.1, 8: 116.1, 16: 135.6, 32: 142.6, 64: 155.4}
CEILING_CORE_HOURS = 450.0

KINDS = ("muon_b", "muon_2b", "corrected", "naive")
WEIGHTS = ("corrected", "naive")                 # corrected: weight sqrt2; naive: weight 2
METRICS = ("gnorm", "gap", "gaproot", "dist", "signed")
WORD = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "ThirtyTwo", 64: "SixtyFour"}
MAIN_JSON = "phaseB_zeros.json"


# ----------------------------------------------------------------------------------------------------------------------
# plan and task
# ----------------------------------------------------------------------------------------------------------------------
def _cut(tasks, per):
    return [tasks[i:i + per] for i in range(0, len(tasks), per)]


def tasks(smoke=False):
    """The list of shards (a pure function of the constants above)."""
    if smoke:
        return [sh for inst in SMOKE_INSTANCES for b in SMOKE_BATCHES
                for sh in _cut([(inst, b, rep, SMOKE_S, SEED) for rep in range(SMOKE_REPS)], min(PER_SHARD[b], 2))]
    shards = []
    for tier in TIERS[:KEEP_TIERS]:
        for inst in INSTANCES:
            for b, r0, r1 in tier:
                shards += _cut([(inst, b, rep, S_PAIRS, SEED) for rep in range(r0, r1)], PER_SHARD[b])
    return shards


def planned_reps(smoke=False):
    """{(inst, b): number of replications in the plan}."""
    n = {}
    for sh in tasks(smoke):
        for t in sh:
            n[(t[0], t[1])] = n.get((t[0], t[1]), 0) + 1
    return n


_KERNEL = None


def blas_kernel():
    """Name of the kernel that numpy's OpenBLAS selected on this processor ("Haswell", "Prescott", ...), or "unknown".
    The matrix product W @ A of phaseB_dynamics.zero_task goes through it and its last bits depend on it (see the
    validation): a task rerun with OPENBLAS_CORETYPE=<this name> gives the same bits on any machine. Read-only and
    wrapped: it can never make a task fail."""
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = "unknown"
        try:
            import ctypes
            with open("/proc/self/maps") as fh:
                libs = {ln.split()[-1] for ln in fh if "openblas" in ln.lower() and "/" in ln}
            for path in sorted(libs, key=lambda p: (0 if "numpy" in p else 1, p)):      # numpy's library first
                try:
                    lib = ctypes.CDLL(path)
                    for sym in ("openblas_get_corename64_", "openblas_get_corename"):
                        if hasattr(lib, sym):
                            f = getattr(lib, sym)
                            f.restype = ctypes.c_char_p
                            _KERNEL = str(f().decode())
                            break
                except Exception:
                    continue
                if _KERNEL != "unknown":
                    break
        except Exception:
            _KERNEL = "unknown"
    return _KERNEL


def run_one(task):
    """One replication of the zeros of the four mean fields: tb_slurm.run_bzero unchanged (it sets the instance)."""
    t0 = time.time()
    inst, b, rep, S, seed = task
    r = T.run_bzero((inst, b, rep, S, seed))
    assert r["inst"] == inst and r["b"] == b and r["rep"] == rep
    r["S"] = S
    r["seconds"] = time.time() - t0
    r["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    r["blas_kernel"] = blas_kernel()
    return r


def stream_tag(task):
    """The SeedSequence tags of a task (phaseB_dynamics.zero_task called by tb_slurm.run_bzero)."""
    inst, b, rep, S, seed = task
    return (seed + 1000 * inst, 1, b, rep)


def plan_report(smoke=False):
    sh = tasks(smoke)
    nt = sum(len(s) for s in sh)
    print(f"run {NAME}{' (smoke)' if smoke else ''}: {len(sh)} shards, {nt} tasks")
    if smoke:
        return
    sec = {b: max(SEC_HERE[b], SEC_MAIN[b]) for b in BATCHES}
    tot = {"plan": 0.0, "here": 0.0, "main": 0.0}
    full = sum(len(INSTANCES) * (r1 - r0) for tier in TIERS for (b, r0, r1) in tier)
    for i, tier in enumerate(TIERS):
        n = {b: len(INSTANCES) * (r1 - r0) for b, r0, r1 in tier}
        h = sum(n[b] * sec[b] for b in n) / 3600.0
        kept = i < KEEP_TIERS
        print(f"  tier {i} ({'kept' if kept else 'CUT '}): " + ", ".join(f"b={b} reps {r0}-{r1 - 1}" for b, r0, r1 in tier)
              + f": {sum(n.values())} tasks, {h:.0f} core-hours")
        if kept:
            tot["plan"] += h
            tot["here"] += sum(n[b] * SEC_HERE[b] for b in n) / 3600.0
            tot["main"] += sum(n[b] * SEC_MAIN[b] for b in n) / 3600.0
    dur = {b: PER_SHARD[b] * sec[b] / 60.0 for b in BATCHES}
    worst = {b: PER_SHARD[b] * max(SEC_MAIN_MAX[b], SEC_HERE_MAX[b]) / 60.0 for b in BATCHES}
    print(f"  tasks of the full design: {full}; kept: {nt}")
    print(f"  estimated cost: {tot['plan']:.0f} core-hours (per b the larger of the two measured durations of "
          f"2026-12-10; {tot['here']:.0f} with the durations measured here, {tot['main']:.0f} with the means of the "
          f"main phase); ceiling {CEILING_CORE_HOURS:.0f}")
    print("  minutes of one core per shard, expected (from the slowest task seen, here or in the main phase): "
          + ", ".join(f"b={b}: {dur[b]:.1f} ({worst[b]:.1f})" for b in BATCHES))
    print(f"  longest shard: {max(dur.values()):.1f} minutes expected, {max(worst.values()):.1f} from the slowest task "
          f"seen; peak memory {max(PEAK_GB.values()):.2f} GB per process (b = 64)")
    run = sum(len(INSTANCES) * (r1 - r0) * SEC_RUN[b] for tier in TIERS[:KEEP_TIERS] for (b, r0, r1) in tier) / 3600.0
    print(f"  the run of 2026-12-10 (mean seconds of a task per b, read from its shards): {run:.0f} core-hours for this "
          f"plan; its slowest tasks: " + ", ".join(f"b={b}: {SEC_RUN_MAX[b] / 60:.1f} min" for b in BATCHES)
          + "; longest shard 13.4 minutes (b = 2, one task), 10.1 minutes for a shard of four tasks (b = 64)")
    return tot["plan"]


# ----------------------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------------------
def main_summary(results):
    """tb_merge.merge_bzeros run on `results` (dicts of tb_slurm.run_bzero) instead of the shards of the main phases:
    its two readers (T.load of "Bzeros", "Bzeros2") and its writer are redirected for the time of the call. Returns
    the "instances" entry of what it would write to phaseB_zeros.json. Leaves phaseB_dynamics on instance 4."""
    captured = {}

    def fake_load(phase):
        assert phase in ("Bzeros", "Bzeros2"), phase
        return (list(results), [], 0) if phase == "Bzeros" else ([], [], 0)

    def fake_dump(name, obj, compact=False):
        assert name == MAIN_JSON, name
        captured["out"] = obj

    old_load, old_dump = TM.T.load, TM.dump
    TM.T.load, TM.dump = fake_load, fake_dump
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            TM.merge_bzeros()
    finally:
        TM.T.load, TM.dump = old_load, old_dump
    assert "out" in captured, "tb_merge.merge_bzeros wrote nothing: has it changed?"
    return captured["out"]["instances"]


def gap_debiased(dev, Sig):
    """Excess loss at the mean of the deviations (R, K, d) minus its noise contribution tr(Sig Cov) / (2 R), Cov the
    covariance of one replication (R - 1 in the denominator): exactly the jackknife bias correction of a quadratic
    function of a mean, and the "pooled_gap" minus the "pooled_gap_floor" of tb_merge.chain_stats."""
    R = len(dev)
    m = dev.mean(0)
    c = dev - m
    return TM.gap(m, Sig) - float(0.5 * np.einsum("cij,jk,cik->", c, Sig, c) / max(R - 1, 1) / R)


def dist_debiased(dev):
    """sqrt(max(|mean|^2 - tr Cov / R, 0)): the distance of the mean root without the noise of the mean."""
    R = len(dev)
    m = dev.mean(0)
    return float(np.sqrt(max(float((m ** 2).sum()) - float(((dev - m) ** 2).sum()) / max(R - 1, 1) / R, 0.0)))


def jk_paired(stat, A, B):
    """stat(A, B) and its delete-one jackknife s.e., the replications of A and B deleted together (the formula of
    tb_merge.kept_ratio with paired=True, for a statistic that is not a function of the two means only)."""
    R = len(A)
    est = float(stat(A, B))
    if R < 3:
        return est, float("nan")
    keep = ~np.eye(R, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = np.array([stat(A[keep[i]], B[keep[i]]) for i in range(R)], dtype=float)
    return est, float(np.sqrt((R - 1) / R * ((loo - loo.mean()) ** 2).sum()))


def _div(a, b):
    return float(a / b) if b != 0 else float("nan")


def cell_extra(rb, row, W_ls, Sig, rb_b=None):
    """What this run adds to a row of the main summary (one instance, one b): floors of the mean root of every field
    and, for the two weights, the kept fractions of Muon(2b) in every metric with s.e., floor, resolution, upper limit
    and debiased version. rb: the replications; row: the row of tb_merge.merge_bzeros for the same replications;
    rb_b: the replications used for Muon(b) when some of its roots were removed (default: rb)."""
    R = len(rb)
    W = {k: np.array([r[k]["W"] for r in (rb_b if (k == "muon_b" and rb_b is not None) else rb)]) for k in KINDS}
    pts = {}
    for k in KINDS:
        st = TM.chain_stats(W[k], W[k], W_ls, Sig)                 # the replications in the place of the chains
        dfl = float(np.sqrt(st["tail_var_trace"] / st["chains"]))
        pts[k] = {"gnorm": st["bias"], "gnorm_jk_se": st["bias_se"], "gnorm_floor": st["bias_noise_floor"],
                  "gnorm_resolved": bool(st["bias"] > 3 * st["bias_noise_floor"]),                # analyze.resolved
                  "dist": st["pooled_dist"], "dist_floor": dfl,
                  "dist_resolved": bool(st["pooled_dist"] > 3 * dfl),                           # analyze.dist_resolved
                  "gap": st["pooled_gap"], "gap_floor": st["pooled_gap_floor"],
                  "gap_resolved": bool(st["pooled_gap"] > 9 * st["pooled_gap_floor"]),          # analyze.gap_resolved
                  "flat_share": st["flat_share"], "mean_minus_W_ls": st["pooled_mean_minus_W_ls"],
                  "gnorm_debiased": row[k]["gnorm_debiased"], "dist_debiased": dist_debiased(W[k] - W_ls),
                  "gap_debiased": gap_debiased(W[k] - W_ls, Sig)}
    den = pts["muon_2b"]
    ratios = {}
    for k in WEIGHTS:
        num = pts[k]
        gr, gse = TM.kept_ratio(lambda d: TM.nuc(d @ Sig), W[k], W["muon_2b"], W_ls, paired=True)
        c, m = row[k], row["muon_2b"]
        delta = gr * float(np.hypot(c["gnorm_of_mean_root_jk_se"] / c["gnorm_of_mean_root"],
                                    m["gnorm_of_mean_root_jk_se"] / m["gnorm_of_mean_root"]))    # as analyze.py
        pr, pse = c["gap_ratio_to_muon_2b"], c["gap_ratio_to_muon_2b_se"]
        dr, dse = c["dist_ratio_to_muon_2b"], c["dist_ratio_to_muon_2b_se"]
        _, pdse = jk_paired(lambda A, B: _div(gap_debiased(A - W_ls, Sig), gap_debiased(B - W_ls, Sig)), W[k], W["muon_2b"])
        _, ddse = jk_paired(lambda A, B: _div(dist_debiased(A - W_ls), dist_debiased(B - W_ls)), W[k], W["muon_2b"])
        pdeb = _div(num["gap_debiased"], den["gap_debiased"])
        rt = float(np.sqrt(pr))

        def entry(value, se, floor, floors, ok, deb, deb_se):
            return {"value": float(value), "se": float(se), "floor": float(floor), "floors": float(floors),
                    "resolved": bool(ok), "upper_limit": float(value + 2 * se), "debiased": float(deb),
                    "debiased_se": float(deb_se)}

        ratios[k] = {
            "gnorm": dict(entry(gr, gse, _div(num["gnorm_floor"], den["gnorm"]), _div(num["gnorm"], num["gnorm_floor"]),
                                num["gnorm_resolved"] and den["gnorm_resolved"],
                                _div(num["gnorm_debiased"], den["gnorm_debiased"]), gse), se_delta=delta),
            "gap": entry(pr, pse, _div(num["gap_floor"], den["gap"]), _div(num["gap"], num["gap_floor"]),
                         num["gap_resolved"] and den["gap_resolved"], pdeb, pdse),
            "gaproot": entry(rt, pse / (2 * rt), np.sqrt(_div(num["gap_floor"], den["gap"])),
                             np.sqrt(_div(num["gap"], num["gap_floor"])), num["gap_resolved"] and den["gap_resolved"],
                             np.sqrt(max(pdeb, 0.0)) if np.isfinite(pdeb) else float("nan"),
                             pdse / (2 * np.sqrt(pdeb)) if np.isfinite(pdeb) and pdeb > 0 else float("nan")),
            "dist": entry(dr, dse, _div(num["dist_floor"], den["dist"]), _div(num["dist"], num["dist_floor"]),
                          num["dist_resolved"] and den["dist_resolved"],
                          _div(num["dist_debiased"], den["dist_debiased"]), ddse),
            # a signed fraction has no positive floor (tb_merge.signed_along): always "resolved", nothing to debias
            "signed": {"value": c["signed_fraction_of_muon_2b"], "se": c["signed_fraction_of_muon_2b_se"],
                       "floor": 0.0, "floors": float("inf"), "resolved": True,
                       "upper_limit": c["signed_fraction_of_muon_2b"] + 2 * c["signed_fraction_of_muon_2b_se"],
                       "debiased": c["signed_fraction_of_muon_2b"], "debiased_se": c["signed_fraction_of_muon_2b_se"]}}
        ratios[k]["gaproot"]["upper_limit"] = float(np.sqrt(max(ratios[k]["gap"]["upper_limit"], 0.0)))
    return {"reps": R, "points": pts, "ratios": ratios}


def root_failures(r):
    """{field: residual} of the roots of a replication that are not roots: residual of the field above RESID_WARN (or
    not finite)."""
    return {k: float(r[k]["residual"]) for k in KINDS if not r[k]["residual"] <= RESID_WARN}


def summarize(results):
    """Per instance: the entry of tb_merge.merge_bzeros, each row of its summary extended by cell_extra ("xinst").
    Roots that the root finder failed to find are not used (rule: see RESID_WARN). Returns the instances and a record:
      "removed"         replications removed whole: [inst, b, rep, {field: residual}]
      "muon_b_removed"  replications kept without their Muon(b) root: [inst, b, rep, residual]
      "dropped"         cells (inst, b) left with fewer than two replications (no jackknife), dropped."""
    by, removed, part = {}, [], {}
    for r in results:
        bad = root_failures(r)
        cell = (r["inst"], r["b"])
        if any(k in bad for k in RATIO_FIELDS):
            removed.append([r["inst"], r["b"], r["rep"], bad])
            continue
        by.setdefault(cell, []).append(r)
        if bad:                                                # the root of Muon(b) only
            part.setdefault(cell, []).append(r["rep"])
    rec = {"removed": sorted(removed, key=lambda x: x[:3]), "dropped": sorted(k for k, v in by.items() if len(v) < 2),
           "muon_b_removed": sorted([r["inst"], r["b"], r["rep"], float(r["muon_b"]["residual"])]
                                    for cell, reps in part.items() for r in by[cell] if r["rep"] in reps)}
    kept = []
    for k, v in sorted(by.items()):
        assert len({r["rep"] for r in v}) == len(v), f"replication stored twice in cell {k}"
        if len(v) >= 2:
            kept += sorted(v, key=lambda r: r["rep"])
    if not kept:
        return {}, rec
    inst = main_summary(kept)
    # Muon(b) in the cells where some of its roots failed: the same summary on the replications where it has a root
    sub = {cell: sorted([r for r in by[cell] if r["rep"] not in reps], key=lambda r: r["rep"])
           for cell, reps in part.items() if len(by[cell]) >= 2}
    flat = [r for v in sub.values() if len(v) >= 2 for r in v]
    inst_b = main_summary(flat) if flat else {}
    for key, ent in inst.items():
        PB.set_instance(int(key))
        for row in ent["summary"]:
            cell = (int(key), row["b"])
            rb = sorted(by[cell], key=lambda r: r["rep"])
            assert len(rb) == row["reps"]
            rb_b = None
            if cell in sub:
                rows_b = [x for x in inst_b.get(key, {}).get("summary", []) if x["b"] == row["b"]]
                if rows_b:                                     # at least two replications with a root of Muon(b)
                    rb_b = sub[cell]
                    assert rows_b[0]["reps"] == len(rb_b)
                    row["muon_b"] = rows_b[0]["muon_b"]
            row["xinst"] = cell_extra(rb, row, PB.W_LS, PB.SIG, rb_b)
            row["xinst"]["reps_muon_b"] = len(rb_b) if rb_b is not None else len(rb)
            # True: fewer than two replications have a root of Muon(b); its entry then averages failed roots
            row["xinst"]["muon_b_includes_failed_roots"] = bool(cell in sub and rb_b is None)
        lam = ent["sigma_eigenvalues"]
        ent["eig_ratio"] = lam[0] / lam[-1]
    PB.set_instance(4)
    return inst, rec


def dstats(v, ids):
    """Distribution of a list of values over instances (or cells)."""
    v = np.asarray(v, dtype=float)
    ok = np.isfinite(v)
    if not ok.any():
        return None
    w = v[ok]
    idv = [i for i, o in zip(ids, ok) if o]
    q = np.quantile(w, [0.1, 0.25, 0.5, 0.75, 0.9])
    return {"n": int(len(w)), "median": float(q[2]), "q25": float(q[1]), "q75": float(q[3]), "q10": float(q[0]),
            "q90": float(q[4]), "min": float(w.min()), "max": float(w.max()), "mean": float(w.mean()),
            "argmin": idv[int(np.argmin(w))], "argmax": idv[int(np.argmax(w))]}


def reference_values(main, inst, b, weight):
    """Kept fractions of an instance of the main phases, from phaseB_zeros.json: {metric: (value, s.e.)}."""
    rows = [r for r in main.get("instances", {}).get(str(inst), {}).get("summary", []) if r["b"] == b]
    if not rows:
        return None
    c, m = rows[0][weight], rows[0]["muon_2b"]
    g = c["gnorm_of_mean_root"] / m["gnorm_of_mean_root"]
    gse = g * float(np.hypot(c["gnorm_of_mean_root_jk_se"] / c["gnorm_of_mean_root"],
                             m["gnorm_of_mean_root_jk_se"] / m["gnorm_of_mean_root"]))
    out = {"gnorm": (g, gse), "reps": rows[0]["reps"]}
    if "gap_ratio_to_muon_2b" in c:
        out["gap"] = (c["gap_ratio_to_muon_2b"], c["gap_ratio_to_muon_2b_se"])
        rt = float(np.sqrt(c["gap_ratio_to_muon_2b"]))
        out["gaproot"] = (rt, c["gap_ratio_to_muon_2b_se"] / (2 * rt))
    if "dist_ratio_to_muon_2b" in c:
        out["dist"] = (c["dist_ratio_to_muon_2b"], c["dist_ratio_to_muon_2b_se"])
    if "signed_fraction_of_muon_2b" in c:
        out["signed"] = (c["signed_fraction_of_muon_2b"], c["signed_fraction_of_muon_2b_se"])
    return out


def cell_info(row, weight, planned, removed=0):
    """What the provenance of a statistic must say about a cell: replications used, planned and removed (failed roots),
    and whether a root of the numerator field or of Muon(2b) missed the tolerance of the root finder in some of the
    replications used."""
    return {"reps": int(row["reps"]), "planned": int(planned), "removed": int(removed),
            "not_converged": not (row[weight]["all_success"] and row["muon_2b"]["all_success"]),
            "residual": float(max(row[weight]["max_residual"], row["muon_2b"]["max_residual"]))}


def block(cells, ids, main, b=None, weight=None, metric=None, info=None):
    """Across-instance statistics of one (weight, metric): cells = the ratio entries, ids = their labels, info = the
    cell_info of each cell."""
    val = np.array([c["value"] for c in cells]); se = np.array([c["se"] for c in cells])
    deb = np.array([c["debiased"] for c in cells]); ok = np.array([c["resolved"] for c in cells], dtype=bool)
    up = np.array([c["upper_limit"] for c in cells])
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # a statistic of values that are all NaN is NaN
        out = {"n": int(len(val)), "labels": list(ids), "value": val, "se": se, "debiased": deb, "resolved": ok,
               "upper_limit": up, "raw": dstats(val, ids), "debiased_stats": dstats(deb, ids),
               "with_limits": dstats(np.where(ok, val, up), ids),
               "n_below_one": int((val < 1).sum()), "n_below_one_2se": int((up < 1).sum()), "n_resolved": int(ok.sum()),
               "median_se": float(np.nanmedian(se)), "max_se": float(np.nanmax(se)),
               "largest_debias_shift": float(np.nanmax(np.abs(val - deb))),
               # a debiased numerator that is not positive (norm and distance: clipped at zero): the kept fraction of
               # that instance cannot be told from the noise of its mean root
               "n_debiased_not_positive": int((deb <= 0).sum())}
    if info is not None:
        out.update({"reps_min": min(c["reps"] for c in info), "reps_max": max(c["reps"] for c in info),
                    "n_fewer_reps_than_planned": int(sum(c["reps"] < c["planned"] for c in info)),
                    "reps_removed": int(sum(c["removed"] for c in info)),
                    "n_with_reps_removed": int(sum(c["removed"] > 0 for c in info)),
                    "n_root_not_converged": int(sum(c["not_converged"] for c in info)),
                    "max_root_residual": float(max(c["residual"] for c in info))})
    if b is not None and main is not None:
        out["reference"] = {}
        for ref in (4, 5, 6):
            rv = reference_values(main, ref, b, weight)
            if rv and metric in rv:
                nb = int((val < rv[metric][0]).sum())
                out["reference"][str(ref)] = {"value": rv[metric][0], "se": rv[metric][1], "reps": rv["reps"],
                                              "n_below": nb, "rank": nb + 1, "of": int(len(val)) + 1}
    return out


def across(inst, main, batches, plan, skip=(), removed=None):
    """{weight: {metric: {b: block}}}, the same pooled over the cells with b in RANGE_B, and the rank correlations.
    plan: {(inst, b): planned replications}; skip: the cells (inst, b) kept out of these statistics (too few
    replications, see MIN_REPS_FRACTION); removed: {(inst, b): replications removed for a failed root}."""
    removed = removed or {}
    from scipy.stats import spearmanr
    rows = {(int(k), row["b"]): row for k, ent in inst.items() for row in ent["summary"] if (int(k), row["b"]) not in skip}
    out = {"by_b": {}, "range": {}, "correlations": {}}
    for w in WEIGHTS:
        out["by_b"][w] = {}; out["range"][w] = {}
        for met in METRICS:
            out["by_b"][w][met] = {}
            for b in batches:
                ids = sorted(i for (i, bb) in rows if bb == b)
                if ids:
                    out["by_b"][w][met][str(b)] = block([rows[(i, b)]["xinst"]["ratios"][w][met] for i in ids], ids,
                                                        main, b, w, met,
                                                        info=[cell_info(rows[(i, b)], w, plan.get((i, b), 0),
                                                                        removed.get((i, b), 0)) for i in ids])
            rb = [b for b in RANGE_B if str(b) in out["by_b"][w][met]]
            keys = sorted((i, b) for (i, b) in rows if b in rb)
            if keys:
                blk = block([rows[k]["xinst"]["ratios"][w][met] for k in keys], [f"{i}:b{b}" for i, b in keys], None,
                            info=[cell_info(rows[k], w, plan.get(k, 0), removed.get(k, 0)) for k in keys])
                for k in ("labels", "value", "se", "debiased", "resolved", "upper_limit"):
                    blk.pop(k)                               # the per-cell arrays are in by_b
                med = {str(b): out["by_b"][w][met][str(b)]["raw"]["median"] for b in rb}
                blk.update({"batches": rb, "median_by_b": med, "median_min": min(med.values()),
                            "median_max": max(med.values()),
                            "q10_min": min(out["by_b"][w][met][str(b)]["raw"]["q10"] for b in rb),
                            "q90_max": max(out["by_b"][w][met][str(b)]["raw"]["q90"] for b in rb)})
                refs = [reference_values(main, 4, b, w) for b in rb] if main is not None else []
                refs = [r[met][0] for r in refs if r and met in r]
                if refs:
                    blk["reference_4"] = {"min": min(refs), "max": max(refs), "batches": len(refs)}
                out["range"][w][met] = blk
    for b in batches:                                        # rank correlations across instances (corrected field)
        ids = sorted(i for (i, bb) in rows if bb == b)
        if len(ids) < 3:
            continue
        xs = {"eig_ratio": [inst[str(i)]["eig_ratio"] for i in ids],
              "flat_share_corrected": [rows[(i, b)]["corrected"]["flat_share"] for i in ids],
              "flat_share_muon_2b": [rows[(i, b)]["muon_2b"]["flat_share"] for i in ids]}
        ent = {}
        for met in ("dist", "gnorm", "gap"):
            y = [rows[(i, b)]["xinst"]["ratios"]["corrected"][met]["value"] for i in ids]
            for name, x in xs.items():
                rho, p = spearmanr(x, y)
                ent[f"{met}__{name}"] = {"rho": float(rho), "p": float(p), "n": len(ids)}
        out["correlations"][str(b)] = ent
    return out


# ----------------------------------------------------------------------------------------------------------------------
# macros
# ----------------------------------------------------------------------------------------------------------------------
def fp(v):
    """A fraction in percent, the convention of analyze.rng_str: two decimals below 1, one below 10, none above."""
    v = 100.0 * v
    return f"{v:.2f}" if abs(v) < 0.995 else (f"{v:.1f}" if abs(v) < 9.95 else f"{v:.0f}")


def fp_up(v):
    """The same rounded upwards (upper limits, as analyze.pct_or_lim)."""
    v = 100.0 * v
    d = 2 if abs(v) < 0.995 else (1 if abs(v) < 9.95 else 0)
    return f"{np.ceil(v * 10 ** d - 1e-9) / 10 ** d:.{d}f}"


def macros(res, tag):
    src = f"results/bias_law/two_batch/extra/{tag}.json"
    A, des = res["across"], res["design"]
    mac = {}
    what = {"gnorm": "nuclear norm of grad F", "gap": "excess loss F - F(W_LS)", "gaproot": "square root of the excess loss",
            "dist": "distance to W_LS", "signed": "signed fraction <G, G_ref> / |G_ref|^2"}
    mname = {"gnorm": "Grad", "gap": "Gap", "gaproot": "GapRoot", "dist": "Dist", "signed": "Signed"}
    wname = {"corrected": "", "naive": "Naive"}
    wtxt = {"corrected": "corrected field (weight sqrt2)", "naive": "field with the weight 2"}
    base = ("kept fraction per instance = metric at the mean root of the FIELD / metric at the mean root of Muon(2b), "
            "same replications (REPS), not debiased (convention of tb_merge.merge_bzeros); in percent")

    def reps_txt(blk):
        r = (f"{blk['reps_min']}" if blk["reps_min"] == blk["reps_max"] else f"{blk['reps_min']} to {blk['reps_max']}")
        k = blk["n_fewer_reps_than_planned"]
        return (f"{r} replications of {des['S_pairs']} pairs per instance and batch size"
                + (f"; {k} of the {blk['n']} have fewer replications than planned" if k else ""))

    def root_txt(blk):
        k, mr = blk["n_root_not_converged"], blk["max_root_residual"]
        rm = (f"; {blk['reps_removed']} replications removed in {blk['n_with_reps_removed']} of the {blk['n']} (the "
              f"root finder failed for Muon(2b), the corrected field or the weight 2: residual of the field above "
              f"{RESID_WARN:g}; listed in root_finder.replications_removed)" if blk["reps_removed"] else
              "; no replication removed for a failed root")
        if not k:
            return rm + f"; root finder converged in every replication used (largest residual of a field {mr:.1e})"
        return (rm + f"; in {k} of {blk['n']} a replication used missed the tolerance of the root finder for the "
                f"numerator field or Muon(2b), largest residual of a field {mr:.1e} "
                + ("(the size of the jumps of the discontinuous empirical field)" if mr <= RESID_WARN else
                   f"(ABOVE the threshold {RESID_WARN:g}: see root_finder.large_residual)"))

    def put(name, tex, prov):
        assert name.isalpha() and name.startswith("Xinst"), name
        assert name not in mac, name
        mac[name] = (str(tex), prov)

    ids = res["instances_in_statistics"]
    put("XinstN", len(ids), f"{src}: instances_in_statistics (number of instances with at least one batch size in the "
        f"across-instance statistics, that is with at least {100 * MIN_REPS_FRACTION:.0f} % of the planned replications "
        f"and at least two; seeds {min(ids)}..{max(ids)} of ls_problem(n=2000, seed); the number at each batch size is "
        f"the macro ...Count<b>)" if ids else f"{src}: no instance")
    put("XinstPlanned", len(des["instances"]), f"{src}: design.instances (planned)")
    put("XinstPairs", XC.sci(des["S_pairs"], 0), f"{src}: design.S_pairs (pairs per replication)")
    put("XinstMissingShards", len(res["missing_shards"]), f"{src}: missing_shards (count, of {res['shards']} shards)")
    stats = (("Med", "median", "median"), ("Qten", "q10", "10 % quantile"), ("Qninety", "q90", "90 % quantile"),
             ("Qlow", "q25", "lower quartile"), ("Qhigh", "q75", "upper quartile"), ("Min", "min", "minimum"),
             ("Max", "max", "maximum"))
    for w in WEIGHTS:
        for met in METRICS:
            pre = f"Xinst{wname[w]}{mname[met]}"
            desc = base.replace("FIELD", wtxt[w]).replace("metric", what[met], 2) if met != "signed" else (
                f"signed fraction of the zero of Muon(2b) kept by the zero of the {wtxt[w]} (tb_merge.signed_along, "
                "paired; REPS), in percent")
            for b, blk in A["by_b"][w][met].items():
                wd = WORD[int(b)]
                n = blk["n"]
                if blk["raw"] is None:                       # no finite value at this batch size: no macro
                    continue
                dsc = desc.replace("REPS", reps_txt(blk)) + root_txt(blk)
                for sn, key, txt in stats:
                    put(f"{pre}{sn}{wd}", fp(blk["raw"][key]), f"{src}: across.by_b.{w}.{met}.{b}.raw.{key} x 100: {txt} "
                        f"over {n} instances at b = {b}; {dsc}; {blk['n_resolved']} of {n} numerators resolved "
                        f"(three noise floors, nine for the excess loss); median jackknife s.e. of one instance "
                        f"{100 * blk['median_se']:.2g}")
                if met != "signed" and blk["debiased_stats"] is not None and blk["with_limits"] is not None:
                    put(f"{pre}MedDeb{wd}", fp(blk["debiased_stats"]["median"]), f"{src}: across.by_b.{w}.{met}.{b}."
                        f"debiased_stats.median x 100: median over {n} instances of the DEBIASED kept fraction (noise of "
                        f"the mean root subtracted in numerator and denominator; see conventions.debiased); b = {b}; "
                        f"{blk['n_debiased_not_positive']} of {n} debiased fractions are not positive (norm and distance "
                        f"are clipped at zero: such an instance cannot be told from the noise of its mean root)")
                    for sn, key, txt in (("MedLim", "median", "median"), ("QninetyLim", "q90", "90 % quantile")):
                        put(f"{pre}{sn}{wd}", fp_up(blk["with_limits"][key]), f"{src}: across.by_b.{w}.{met}.{b}."
                            f"with_limits.{key} x 100, rounded upwards: {txt} over {n} instances at b = {b}, each of the "
                            f"{n - blk['n_resolved']} unresolved instances counted at its upper limit value + 2 s.e.")
                    put(f"{pre}DebShift{wd}", fp_up(blk["largest_debias_shift"]), f"{src}: across.by_b.{w}.{met}.{b}."
                        f"largest_debias_shift x 100, rounded upwards: largest |kept fraction as merged - debiased| over "
                        f"the {n} instances at b = {b}, in percent of the denominator (percentage points)")
                    put(f"{pre}MaxLim{wd}", fp_up(blk["with_limits"]["max"]), f"{src}: across.by_b.{w}.{met}.{b}."
                        f"with_limits.max x 100, rounded upwards: maximum over {n} instances, an unresolved instance "
                        f"counted at its upper limit value + 2 s.e.; b = {b}")
                    put(f"{pre}Unres{wd}", n - blk["n_resolved"], f"{src}: across.by_b.{w}.{met}.{b}: n - n_resolved, "
                        f"instances (of {n}) whose numerator is within three noise floors (nine for the excess loss)")
                put(f"{pre}Gain{wd}", blk["n_below_one"], f"{src}: across.by_b.{w}.{met}.{b}.n_below_one: instances "
                    f"(of {n}) whose kept fraction is below 1 at b = {b}")
                put(f"{pre}GainSure{wd}", blk["n_below_one_2se"], f"{src}: across.by_b.{w}.{met}.{b}.n_below_one_2se: "
                    f"instances (of {n}) whose kept fraction plus two jackknife s.e. is below 1 at b = {b}")
                put(f"{pre}Count{wd}", n, f"{src}: across.by_b.{w}.{met}.{b}.n (instances with data at b = {b})")
                ref = blk.get("reference", {}).get("4")
                if ref:
                    put(f"{pre}RankFour{wd}", ref["rank"], f"{src}: across.by_b.{w}.{met}.{b}.reference.4.rank = 1 + "
                        f"number of the {n} instances whose kept fraction is below that of instance 4 "
                        f"({fp(ref['value'])} %, results/bias_law/two_batch/{MAIN_JSON}, {ref['reps']} replications); "
                        f"rank 1 = smallest, out of {ref['of']}")
                    put(f"{pre}RankOf{wd}", ref["of"], f"{src}: across.by_b.{w}.{met}.{b}.reference.4.of (instances + 1)")
                    put(f"{pre}Four{wd}", fp(ref["value"]), f"results/bias_law/two_batch/{MAIN_JSON}: instance 4, "
                        f"b = {b}, {w} / muon_2b in {met} (copied in {src}: across.by_b.{w}.{met}.{b}.reference.4.value)")
            blk = A["range"][w].get(met)
            if blk and blk["raw"] is not None:
                n, rb = blk["n"], blk["batches"]
                rtxt = f"the {n} cells (instance, b) with b in {rb}"
                dsc = desc.replace("REPS", reps_txt(blk)) + root_txt(blk)
                for sn, key, txt in stats:
                    put(f"{pre}{sn}Range", fp(blk["raw"][key]), f"{src}: across.range.{w}.{met}.raw.{key} x 100: {txt} "
                        f"over {rtxt}; {dsc}; {blk['n_resolved']} of {n} numerators resolved")
                if met != "signed" and blk["debiased_stats"] is not None and blk["with_limits"] is not None:
                    put(f"{pre}MedDebRange", fp(blk["debiased_stats"]["median"]), f"{src}: across.range.{w}.{met}."
                        f"debiased_stats.median x 100: median of the debiased kept fraction over {rtxt}; "
                        f"{blk['n_debiased_not_positive']} of {n} debiased fractions are not positive (clipped at zero "
                        f"for a norm or a distance)")
                    for sn, key, txt in (("MedLim", "median", "median"), ("QninetyLim", "q90", "90 % quantile")):
                        put(f"{pre}{sn}Range", fp_up(blk["with_limits"][key]), f"{src}: across.range.{w}.{met}."
                            f"with_limits.{key} x 100, rounded upwards: {txt} over {rtxt}, each of the "
                            f"{n - blk['n_resolved']} unresolved cells counted at its upper limit value + 2 s.e.")
                    put(f"{pre}DebShiftRange", fp_up(blk["largest_debias_shift"]), f"{src}: across.range.{w}.{met}."
                        f"largest_debias_shift x 100, rounded upwards: largest |as merged - debiased| over {rtxt}, "
                        f"percentage points")
                    put(f"{pre}MaxLimRange", fp_up(blk["with_limits"]["max"]), f"{src}: across.range.{w}.{met}.with_limits.max "
                        f"x 100, rounded upwards: maximum over {rtxt}, unresolved cells at value + 2 s.e.")
                    put(f"{pre}UnresRange", n - blk["n_resolved"], f"{src}: across.range.{w}.{met}: n - n_resolved among {rtxt}")
                put(f"{pre}MedLoRange", fp(blk["median_min"]), f"{src}: across.range.{w}.{met}.median_min x 100: smallest "
                    f"over b in {rb} of the across-instance median (across.range.{w}.{met}.median_by_b)")
                put(f"{pre}MedHiRange", fp(blk["median_max"]), f"{src}: across.range.{w}.{met}.median_max x 100: largest "
                    f"over b in {rb} of the across-instance median")
                put(f"{pre}GainRange", blk["n_below_one"], f"{src}: across.range.{w}.{met}.n_below_one: cells below 1 among {rtxt}")
                put(f"{pre}GainSureRange", blk["n_below_one_2se"], f"{src}: across.range.{w}.{met}.n_below_one_2se: "
                    f"cells whose kept fraction plus two s.e. is below 1 among {rtxt}")
                put(f"{pre}CountRange", n, f"{src}: across.range.{w}.{met}.n (cells)")
    for b, ent in A["correlations"].items():
        wd = WORD[int(b)]
        for met in ("dist", "gnorm", "gap"):
            for name, short, txt in (("eig_ratio", "Eig", "lambda_min / lambda_max of Sigma = X^T X / n"),
                                     ("flat_share_corrected", "Flat", "the share of the squared distance of the "
                                      "corrected zero along the flattest eigenvector of Sigma"),
                                     ("flat_share_muon_2b", "FlatMuon", "the same share for the zero of Muon(2b)")):
                c = ent[f"{met}__{name}"]
                nres = A["by_b"]["corrected"][met][b]["n_resolved"]
                put(f"XinstRho{mname[met]}{short}{wd}", f"{c['rho']:+.2f}", f"{src}: across.correlations.{b}.{met}__{name}.rho: "
                    f"Spearman rank correlation over {c['n']} instances between the kept fraction of the corrected "
                    f"zero in {what[met]} at b = {b} (as merged, not debiased; {nres} of {c['n']} resolved) and {txt} "
                    f"(scipy.stats.spearmanr)")
                put(f"XinstRhoP{mname[met]}{short}{wd}", XC.sci(c["p"], 0) if c["p"] < 0.01 else f"{c['p']:.2f}",
                    f"{src}: across.correlations.{b}.{met}__{name}.p: two-sided p-value of that rank correlation "
                    f"({c['n']} instances; not corrected for the {len(ent)} correlations computed at each b)")
    for w in WEIGHTS:                                        # the root finder, per batch size (numerator field or Muon(2b))
        for b, blk in A["by_b"][w]["dist"].items():
            wd = WORD[int(b)]
            put(f"Xinst{wname[w]}Nonconv{wd}", blk["n_root_not_converged"], f"{src}: across.by_b.{w}.dist.{b}."
                f"n_root_not_converged: instances (of {blk['n']}) at b = {b} where the root finder (hybr, tolerance "
                f"1e-10) missed its tolerance in at least one replication for the {wtxt[w]} or for Muon(2b)")
            put(f"Xinst{wname[w]}Resid{wd}", XC.sci(blk["max_root_residual"], 0), f"{src}: across.by_b.{w}.dist.{b}."
                f"max_root_residual: largest norm of the field at a root over the {blk['n']} instances and the "
                f"replications used at b = {b}, {wtxt[w]} and Muon(2b)")
            if w == "corrected":                             # the removal is common to the two weights
                put(f"XinstRemoved{wd}", blk["reps_removed"], f"{src}: across.by_b.{w}.dist.{b}.reps_removed: "
                    f"replications removed at b = {b} over the {blk['n']} instances because the root finder failed "
                    f"(residual of the field above {RESID_WARN:g}) for Muon(2b), the corrected field or the weight 2 "
                    f"(of {sum(v for k, v in des['reps_planned'].items() if k.endswith(':b' + b))} planned at this b)")
                put(f"XinstRemovedInst{wd}", blk["n_with_reps_removed"], f"{src}: across.by_b.{w}.dist.{b}."
                    f"n_with_reps_removed: instances (of {blk['n']}) with at least one replication removed at b = {b}")
    er = res.get("sigma_eig_ratio")
    if er:
        for nm, key, txt in (("Min", "min", "smallest"), ("Max", "max", "largest")):
            put(f"XinstEigRatio{nm}", f"{er[key]:.3f}", f"{src}: sigma_eig_ratio.{key}: {txt} lambda_min / lambda_max of "
                f"Sigma = X^T X / n over {er['n']} instances")
    return mac


# ----------------------------------------------------------------------------------------------------------------------
# finalize
# ----------------------------------------------------------------------------------------------------------------------
def load_main():
    path = os.path.join(XC.MAIN, MAIN_JSON)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def clean(o):
    """Plain Python lists and numbers; a value that is not finite becomes None (JSON has neither NaN nor infinity)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_, np.integer)):
        return o.item()
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def dump_compact(name, obj):
    path = os.path.join(XC.OUT, name)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, separators=(",", ":"), allow_nan=False)
    os.replace(tmp, path)
    return path


def finalize(smoke=False):
    import x_pool as XP
    tag = NAME + ("_smoke" if smoke else "")
    t0 = time.time()
    tks, results, missing, nsh = XP.load(NAME, smoke)
    plan = planned_reps(smoke)
    print(f"finalize {tag}: {nsh - len(missing)} of {nsh} shards read, {len(results)} tasks")
    if missing:
        print(f"MISSING SHARDS: {len(missing)} of {nsh} (first indices {missing[:20]}{'...' if len(missing) > 20 else ''}): "
              f"the statistics below use only the shards that exist; the list goes to {tag}.json")
    else:
        print("no shard is missing")
    stale = (f"NOTHING WRITTEN; a file {tag}.json, {tag}_cells.json or {tag}_macros.json already in "
             f"results/bias_law/two_batch/extra/ is an older one, left as it is")
    if not results:
        print(f"no result yet. {stale}")
        return None
    inst, rec = summarize(results)
    dropped = rec["dropped"]
    rm_cell = {}
    for x in rec["removed"]:
        rm_cell[(x[0], x[1])] = rm_cell.get((x[0], x[1]), 0) + 1
    if rec["removed"] or rec["muon_b_removed"]:
        per_b = {b: sum(v for (i, bb), v in rm_cell.items() if bb == b) for b in sorted({k[1] for k in rm_cell})}
        print(f"ROOT FINDER FAILURES (residual of the field above {RESID_WARN:g}): {len(rec['removed'])} replication(s) "
              f"removed whole, per b {per_b}, in {len(rm_cell)} cell(s) (largest number in a cell: "
              f"{max(rm_cell.values()) if rm_cell else 0}); {len(rec['muon_b_removed'])} more without their Muon(b) "
              f"root only; all listed in {tag}.json, root_finder")
    if dropped:
        print(f"cells dropped (fewer than two replications): {dropped}")
    if not inst:
        print(f"no cell with two replications. {stale}")
        return None
    batches = sorted({row["b"] for ent in inst.values() for row in ent["summary"]})
    incomplete = sorted((int(k), row["b"], row["reps"], plan.get((int(k), row["b"]), 0)) for k, ent in inst.items()
                        for row in ent["summary"] if row["reps"] != plan.get((int(k), row["b"]), 0))
    absent = sorted(k for k in plan if str(k[0]) not in inst or k[1] not in [r["b"] for r in inst[str(k[0])]["summary"]])
    if incomplete:
        print(f"{len(incomplete)} cell(s) with fewer replications than planned (instance, b, done, planned): "
              f"{incomplete[:8]}{'...' if len(incomplete) > 8 else ''}")
    if absent:
        print(f"{len(absent)} planned cell(s) without data: {absent[:8]}{'...' if len(absent) > 8 else ''}")
    # cells with too few replications stay in the per-cell file but out of the across-instance statistics
    too_few = [c for c in incomplete if c[2] < max(2, MIN_REPS_FRACTION * c[3])]
    if too_few:
        print(f"{len(too_few)} cell(s) with fewer than {100 * MIN_REPS_FRACTION:.0f} % of the planned replications are "
              f"kept OUT of the across-instance statistics (instance, b, done, planned): "
              f"{too_few[:8]}{'...' if len(too_few) > 8 else ''}")
    main = load_main()
    A = across(inst, main, batches, plan, skip={(c[0], c[1]) for c in too_few}, removed=rm_cell)
    ids = sorted(int(k) for k in inst)
    ids_stat = sorted({i for blk in A["by_b"]["corrected"]["dist"].values() for i in blk["labels"]})
    sec, kernels = {}, {}
    for r in results:
        sec.setdefault(r["b"], []).append(r["seconds"])
        kernels[r.get("blas_kernel", "unknown")] = kernels.get(r.get("blas_kernel", "unknown"), 0) + 1
    # guard: after the removal no summary may hold a root with a residual above the threshold (it can only happen for
    # Muon(b) in a cell with fewer than two valid roots of Muon(b), flagged "muon_b_includes_failed_roots")
    large = sorted((int(k), row["b"], kind, float(row[kind]["max_residual"])) for k, ent in inst.items()
                   for row in ent["summary"] for kind in KINDS if not row[kind]["max_residual"] <= RESID_WARN)
    assert all(c[2] == "muon_b" for c in large), large[:5]
    if large:
        print(f"WARNING: {len(large)} cell(s) whose Muon(b) entry still averages failed roots (fewer than two valid "
              f"ones; Muon(b) enters no kept fraction; listed in {tag}.json, root_finder.large_residual): {large[:8]}")
    reps_done = sorted({row["reps"] for ent in inst.values() for row in ent["summary"]})
    nonconv = {str(b): {k: int(sum(not row[k]["all_success"] for ent in inst.values() for row in ent["summary"] if row["b"] == b))
                        for k in KINDS} for b in batches}
    maxres = {str(b): {k: float(max(row[k]["max_residual"] for ent in inst.values() for row in ent["summary"] if row["b"] == b))
                       for k in KINDS} for b in batches}
    des = {"instances": list(SMOKE_INSTANCES if smoke else INSTANCES), "batches": list(SMOKE_BATCHES if smoke else BATCHES),
           "S_pairs": SMOKE_S if smoke else S_PAIRS, "reps_planned": {f"{i}:b{b}": n for (i, b), n in sorted(plan.items())},
           "reps_text": (str(reps_done[0]) if len(reps_done) == 1 else f"{reps_done[0]} to {reps_done[-1]}"),
           "seed": SEED, "keep_tiers": KEEP_TIERS, "tiers": [list(map(list, t)) for t in TIERS], "smoke": smoke,
           "task": "(inst, b, rep, S, seed), computed by tb_slurm.run_bzero",
           "streams": "SeedSequence([seed + 1000 inst, 1, b, rep]) (phaseB_dynamics.zero_task)",
           "instance": "ls_problem(n=2000, seed=inst) of muon/theory_checks/make_paper_figures.py"}
    res = {
        "meta": XC.meta(name=NAME, **des),
        "design": des, "shards": nsh, "missing_shards": missing, "tasks_done": len(results),
        "cells_dropped_fewer_than_two_replications": [list(k) for k in dropped],
        "cells_incomplete": [list(k) for k in incomplete], "cells_absent": [list(k) for k in absent],
        "cells_out_of_statistics_too_few_replications": [list(k) for k in too_few],
        "instances_done": ids, "instances_in_statistics": ids_stat,
        "blas_kernels": kernels,
        "conventions": {
            "cells_in_statistics": (f"a cell (instance, b) enters 'across' with at least {100 * MIN_REPS_FRACTION:.0f} % "
                                    "of its planned replications (after the removal of the failed roots) and at least "
                                    "two; the others are listed in cells_out_of_statistics_too_few_replications and "
                                    "stay in the cells file"),
            "failed_roots": (f"a root whose field residual is above {RESID_WARN:g} is not used: the replication is "
                             "removed whole when it is a root of Muon(2b), of the corrected field or of the weight 2, "
                             "only the root of Muon(b) otherwise; lists and counts in root_finder. This departs from "
                             "tb_merge.merge_bzeros, which averages every root (and whose stored roots are all below "
                             "the threshold): on replications without a failed root the two summaries are identical"),
            "reproducibility": ("blas_kernels counts the tasks per OpenBLAS kernel (the processor of the node chooses "
                                "it; 'unknown': a task computed before this script recorded it, as the whole run of "
                                "2026-12-10). The roots depend on it in their last bits (1e-16 to 3e-14 on entries of order "
                                "one, measured): a task rerun with OPENBLAS_CORETYPE set to the kernel of its node "
                                "reproduces the stored bits (checked by --validate on the main phase, kernel "
                                f"{REPLAY_KERNEL})"),
            "kept_fraction": ("metric at the mean over the replications of the roots of a field, divided by the same "
                              "metric for Muon(2b) on the same replications; NOT debiased: the convention of "
                              "tb_merge.merge_bzeros (gnorm_of_mean_root, gap_ratio_to_muon_2b, dist_ratio_to_muon_2b, "
                              "signed_fraction_of_muon_2b); gaproot = square root of the excess-loss ratio"),
            "main_merge_debiases": "the gradient norm only (gnorm_debiased); not the excess loss, not the distance",
            "debiased": ("excess loss: gap(mean) - tr(Sigma Cov) / (2 R), the delete-one jackknife estimate of the noise "
                         "contribution (exact for a quadratic function of a mean; it can be negative); distance: "
                         "sqrt(max(|mean|^2 - tr Cov / R, 0)); gradient norm: gnorm_debiased of the main merge; in "
                         "numerator and denominator; s.e.: paired delete-one jackknife of the debiased ratio (gradient "
                         "norm: the s.e. of the ratio as merged)"),
            "se": "delete-one jackknife over the replications, numerator and denominator deleted together (tb_merge.kept_ratio, paired)",
            "floors": ("gradient norm: mean nuclear norm of the sign-flipped centred replications (tb_merge.chain_stats, "
                       f"{TM.FLIPS} flips); distance: sqrt(tr Cov / R); excess loss: tr(Sigma Cov) / (2 R)"),
            "resolved": ("numerator and denominator above three floors (nine for the excess loss, a squared quantity), as "
                         "analyze.py; otherwise the ratio is an upper limit: upper_limit = value + 2 s.e."),
            "statistics": ("raw: kept fractions as merged; debiased_stats: debiased kept fractions; with_limits: unresolved "
                           "cells replaced by their upper limit; quantiles by numpy.quantile (linear interpolation)"),
            "rank": ("reference.<instance>.rank = 1 + number of instances of this run whose kept fraction is below the "
                     f"value of that instance in results/bias_law/two_batch/{MAIN_JSON} (rank 1 = smallest), out of n + 1"),
            "correlations": "Spearman, scipy.stats.spearmanr, two-sided p-value, no correction for multiplicity"},
        "across": A,
        "instances": {str(i): {"sigma_eigenvalues": inst[str(i)]["sigma_eigenvalues"], "eig_ratio": inst[str(i)]["eig_ratio"],
                               "exact_b1": inst[str(i)]["exact_b1"], "reps_per_b": inst[str(i)]["reps_per_b"]} for i in ids},
        "sigma_eig_ratio": dstats([inst[str(i)]["eig_ratio"] for i in ids], ids),
        "root_finder": {"cells_with_a_root_not_converged": nonconv, "max_residual": maxres,
                        "residual_threshold": RESID_WARN,
                        "replications_removed": rec["removed"],
                        "replications_removed_per_cell": {f"{i}:b{b}": n for (i, b), n in sorted(rm_cell.items())},
                        "muon_b_roots_removed": rec["muon_b_removed"],
                        "large_residual": [list(c) for c in large],
                        "note": ("hybr, tol 1e-10; all_success / max_residual of tb_merge.merge_bzeros, per b over the "
                                 "instances, on the replications used. The empirical field of batches of one or two "
                                 "samples is discontinuous: the root finder stops on a jump, with a residual of "
                                 "order 1 / S (kept). A root whose field residual is above residual_threshold is a "
                                 "failure of the root finder (in the worst case the starting point W_LS) and is not "
                                 "used: replications_removed = [instance, b, replication, {field: residual}], removed "
                                 "whole because Muon(2b), the corrected field or the weight 2 failed (the main merge "
                                 "removes nothing: none of its roots is above the threshold); muon_b_roots_removed = "
                                 "[instance, b, replication, residual]: only the root of Muon(b) is left out (rows "
                                 "'muon_b' of these cells in the cells file: xinst.reps_muon_b replications); "
                                 "large_residual: what is left above the threshold after the removal (expected: "
                                 "nothing)")},
        "cost": {"core_seconds": float(sum(r["seconds"] for r in results)),
                 "seconds_per_task": {str(b): {"mean": float(np.mean(v)), "max": float(np.max(v)), "tasks": len(v)}
                                      for b, v in sorted(sec.items())},
                 "peak_rss_gb": float(max(r["peak_rss_gb"] for r in results))},
        "cells_file": f"{tag}_cells.json",
        "reference_file": f"results/bias_law/two_batch/{MAIN_JSON}" if main is not None else None}
    mac = macros(res, tag)
    XC.dump(f"{tag}.json", clean(res))
    dump_compact(f"{tag}_cells.json", clean({
        "format": ("instances[inst] = entry of tb_merge.merge_bzeros (as phaseB_zeros.json), each row of 'summary' "
                   "extended by 'xinst' (x_inst.cell_extra); a value that is not finite is null"),
        "missing_shards": missing, "instances": inst}))
    XC.write_macros(tag, mac)
    report(res)
    print(f"written {tag}.json, {tag}_cells.json, {tag}_macros.json ({len(mac)} macros) in results/bias_law/two_batch/extra/ "
          f"({time.time() - t0:.0f} s; {res['cost']['core_seconds'] / 3600:.1f} core-hours of tasks)")
    if missing:
        print(f"REMINDER: {len(missing)} of {nsh} shards were missing")
    return res


def report(res):
    A = res["across"]
    lab = {"gnorm": "gradient norm", "gap": "excess loss", "dist": "distance"}
    for w in WEIGHTS:
        print(f"kept fraction of Muon(2b), {'weight sqrt2' if w == 'corrected' else 'weight 2'}, percent: median "
              f"[10 %, 90 %] [min, max] over the instances; below 1; resolved; instance 4 (rank)")
        for met in ("gnorm", "gap", "dist"):
            for b, blk in A["by_b"][w][met].items():
                r = blk["raw"]; ref = blk.get("reference", {}).get("4")
                if r is None:
                    print(f"  {lab[met]:13s} b={int(b):2d} n={blk['n']:2d}: no finite value")
                    continue
                dmed = fp(blk["debiased_stats"]["median"]) if blk["debiased_stats"] else "none"
                print(f"  {lab[met]:13s} b={int(b):2d} n={blk['n']:2d}: {fp(r['median']):>5s} [{fp(r['q10'])}, {fp(r['q90'])}] "
                      f"[{fp(r['min'])}, {fp(r['max'])}]  below 1: {blk['n_below_one']} ({blk['n_below_one_2se']} by 2 s.e.)  "
                      f"resolved {blk['n_resolved']}  debiased median {dmed} ({blk['n_debiased_not_positive']} not positive)"
                      + (f"  inst. 4: {fp(ref['value'])} (rank {ref['rank']} of {ref['of']})" if ref else ""))
            blk = A["range"][w].get(met)
            if blk and blk["raw"] is not None:
                r = blk["raw"]
                print(f"  {lab[met]:13s} b in {blk['batches']}: {fp(r['median'])} [{fp(r['q10'])}, {fp(r['q90'])}] "
                      f"[{fp(r['min'])}, {fp(r['max'])}] over {blk['n']} cells; medians per b from {fp(blk['median_min'])} "
                      f"to {fp(blk['median_max'])}; below 1: {blk['n_below_one']}; resolved {blk['n_resolved']}")
    for b, ent in A["correlations"].items():
        print(f"  rank correlations at b={b} ({ent['dist__eig_ratio']['n']} instances), distance kept vs: " + ", ".join(
            f"{k.split('__')[1]} {ent[k]['rho']:+.2f} (p={ent[k]['p']:.2g})" for k in ent if k.startswith("dist__")))
    rf = res["root_finder"]["cells_with_a_root_not_converged"]
    bad = {b: v for b, v in rf.items() if any(v.values())}
    print(f"  cells with a root that did not converge to the tolerance: {bad if bad else 'none'}")
    mr = res["root_finder"]["max_residual"]
    print("  largest residual of a field at a root used, per b: " + ", ".join(
        f"b={b}: {max(v.values()):.1e}" for b, v in mr.items()) + f"; above {RESID_WARN:g}: "
        f"{len(res['root_finder']['large_residual'])}")
    print(f"  OpenBLAS kernels of the tasks: {res['blas_kernels']}")


# ----------------------------------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------------------------------
def _bits(r):
    """The result of a task with the exact bits of every number (hexadecimal floats)."""
    out = {"kernel": r["blas_kernel"], "seconds": r["seconds"], "peak_rss_gb": r["peak_rss_gb"]}
    for k in KINDS:
        out[k] = {"W": [float(x).hex() for x in np.ravel(r[k]["W"])], "gnorm": float(r[k]["gnorm"]).hex(),
                  "dist": float(r[k]["dist"]).hex(), "residual": float(r[k]["residual"]).hex(),
                  "success": bool(r[k]["success"])}
    return out


def _probe(rep=None):
    """One task printed with the exact bits of its roots, for the checks of --validate that need a fresh process (the
    kernel of OpenBLAS is chosen when numpy is loaded). rep=None: a small task (instance 5, b = 8, S = 20000);
    otherwise the task (5, 8, rep, 500000, SEED) of the main phase "Bzeros"."""
    r = run_one((5, 8, 0, 20000, SEED) if rep is None else (5, 8, int(rep), 500_000, SEED))
    print(json.dumps(_bits(r)))


def _compare(a, b, path, acc):
    """Recursive comparison of two JSON-like objects; acc collects the numbers compared."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k == "xinst":
                continue
            if k not in a or k not in b:
                acc["missing"].append(f"{path}.{k}")
            else:
                _compare(a[k], b[k], f"{path}.{k}", acc)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            acc["missing"].append(f"{path} (length)")
        for i, (x, y) in enumerate(zip(a, b)):
            _compare(x, y, f"{path}[{i}]", acc)
    elif isinstance(a, (bool, str)) or isinstance(b, (bool, str)) or a is None or b is None:
        acc["n"] += 1
        acc["equal"] += int(a == b)
        if a != b:
            acc["worst"] = max(acc["worst"], (float("inf"), path))
    else:
        acc["n"] += 1
        acc["equal"] += int(a == b)
        if a != b:
            acc["worst"] = max(acc["worst"], (abs(a - b) / max(abs(a), abs(b)), path))


def validate():
    ok = True
    assert not T.SM, "unset TB_SMOKE: the validation reads the shards of the main phases"
    assert SEED == T.SEED
    main = load_main()
    kinds = KINDS

    # 1. replay of two tasks of the main phase through run_one, with the kernel of OpenBLAS of the nodes that wrote them
    plan = T.plan_Bzeros()
    todo = [(5, 8, rep, 500_000, SEED) for rep in (0, 1)]
    idx = {t: [i for i, s in enumerate(plan) if t in [tuple(x) for x in s]][0] for t in todo}
    have = all(os.path.exists(T.shard_path("Bzeros", i)) for i in idx.values())
    print(f"1. replay of instance 5, b = 8, replications 0 and 1 (seeds of the main phase) through run_one, in fresh "
          f"processes with OPENBLAS_CORETYPE={REPLAY_KERNEL} (this machine's own kernel: {blas_kernel()})")
    if not have:
        print("   SKIPPED: the shards of the main phase (results/bias_law/two_batch/shards/Bzeros/) are not on this machine")
        ok = False
    else:
        t0 = time.time()
        env = dict(os.environ, OPENBLAS_CORETYPE=REPLAY_KERNEL)
        procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--probe", "--rep", str(t[2])],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=XC.STUDY)
                 for t in todo]
        outs = [p.communicate() for p in procs]
        exact, worst = True, 0.0
        for t, p, (so, se_) in zip(todo, procs, outs):
            assert p.returncode == 0 and so.strip(), f"the replay failed: {se_[-500:]}"
            r = json.loads(so.strip().splitlines()[-1])
            with open(T.shard_path("Bzeros", idx[t]), "rb") as fh:
                o = pickle.load(fh)
            st = _bits(dict([x for x, tt in zip(o["results"], o["tasks"]) if tuple(tt) == t][0],
                            blas_kernel="", seconds=0.0, peak_rss_gb=0.0))
            for k in kinds:
                same = r[k] == st[k]                         # root, gradient norm, distance, residual, success flag
                exact &= same
                dW = max(abs(float.fromhex(a) - float.fromhex(b)) for a, b in zip(r[k]["W"], st[k]["W"]))
                worst = max(worst, dW)
                print(f"   rep {t[2]} {k:9s} (kernel {r['kernel']}): gnorm {float.fromhex(r[k]['gnorm']):.15e} | stored "
                      f"{float.fromhex(st[k]['gnorm']):.15e}; max |W - W stored| = {dW:.1e}; root, gradient norm, "
                      f"distance, residual and success flag {'IDENTICAL BIT FOR BIT' if same else 'DIFFERENT'}")
        ok &= exact
        print(f"   {'PASS: the two stored tasks are reproduced exactly' if exact else 'FAIL'} (largest difference of a "
              f"root entry {worst:.1e})  [{time.time() - t0:.0f} s]")
        print(f"   Without forcing the kernel the roots differ in their last bits on a machine whose kernel is not "
              f"{REPLAY_KERNEL} (measured 2026-12-10 on a Haswell kernel: at most 2.4e-15 on these two tasks): check 4.")

    # 2. the summary of this script on all stored replications of the main phases against phaseB_zeros.json
    print("2. summary of this script (summarize) on the stored replications of the instances 4, 5, 6 against phaseB_zeros.json")
    res, miss, _ = T.load("Bzeros")
    res2, miss2, _ = T.load("Bzeros2")
    stored = res + res2
    inst = None
    if not stored or main is None:
        print("   SKIPPED: no stored shard or no phaseB_zeros.json")
        ok = False
    else:
        inst, rec = summarize(stored)
        assert not rec["dropped"]
        clean_main = not rec["removed"] and not rec["muon_b_removed"]
        ok &= clean_main
        print(f"   roots of the main phases with a field residual above {RESID_WARN:g} (they would be removed): "
              f"{len(rec['removed'])} replications, {len(rec['muon_b_removed'])} roots of Muon(b)  "
              f"{'PASS' if clean_main else 'FAIL'}")
        for key in sorted(inst):
            acc = {"n": 0, "equal": 0, "worst": (0.0, ""), "missing": []}
            mine_ent = {k: v for k, v in inst[key].items() if k != "eig_ratio"}
            _compare(json.loads(json.dumps(mine_ent, default=XC._default)), main["instances"][key], f"instances.{key}", acc)
            good = acc["worst"][0] <= 1e-9 and not acc["missing"]
            ok &= good
            print(f"   instance {key}: {acc['n']} values compared, {acc['equal']} identical, largest relative difference "
                  f"{acc['worst'][0]:.1e}{' at ' + acc['worst'][1] if acc['worst'][1] else ''}, keys on one side only: "
                  f"{acc['missing'] if acc['missing'] else 'none'}  {'PASS' if good else 'FAIL'}")
        r58 = [r for r in inst["5"]["summary"] if r["b"] == 8][0]
        m58 = [r for r in main["instances"]["5"]["summary"] if r["b"] == 8][0]
        x = r58["xinst"]["ratios"]["corrected"]
        print(f"   instance 5, b = 8, kept by the corrected zero (this script | phaseB_zeros.json): gradient norm "
              f"{x['gnorm']['value']:.12f} | {m58['corrected']['gnorm_of_mean_root'] / m58['muon_2b']['gnorm_of_mean_root']:.12f}; "
              f"excess loss {x['gap']['value']:.12f} | {m58['corrected']['gap_ratio_to_muon_2b']:.12f}; distance "
              f"{x['dist']['value']:.12f} +- {x['dist']['se']:.12f} | {m58['corrected']['dist_ratio_to_muon_2b']:.12f} +- "
              f"{m58['corrected']['dist_ratio_to_muon_2b_se']:.12f}")

    # 3. identities between the code paths, on every stored cell
    print("3. identities on the stored cells (largest relative difference over the cells, fields and weights)")
    if inst:
        by = {}
        for r in stored:
            by.setdefault((r["inst"], r["b"]), []).append(r)
        d = {}

        def up(name, *vals):
            d[name] = max([d.get(name, 0.0)] + list(vals))

        rel = lambda a, b: abs(a - b) / max(abs(a), abs(b), 1e-300)
        for key, ent in inst.items():
            PB.set_instance(int(key))
            W_ls, Sig = PB.W_LS.copy(), PB.SIG.copy()
            for row in ent["summary"]:
                x = row["xinst"]
                rb = sorted(by[(int(key), row["b"])], key=lambda r: r["rep"])
                for k in kinds:
                    p, m = x["points"][k], row[k]
                    up("chain_stats = merge_bzeros (norm and its jackknife s.e., distance, excess loss, flat share)",
                       rel(p["gnorm"], m["gnorm_of_mean_root"]), rel(p["gnorm_jk_se"], m["gnorm_of_mean_root_jk_se"]),
                       rel(p["dist"], m["dist_of_mean_root"]), rel(p["gap"], m["gap_of_mean_root"]),
                       rel(p["flat_share"], m["flat_share"]))
                    dev = np.array([r[k]["W"] for r in rb]) - W_ls
                    R = len(dev)
                    loo = np.array([TM.gap((dev.sum(0) - dev[i]) / (R - 1), Sig) for i in range(R)])
                    jk = R * TM.gap(dev.mean(0), Sig) - (R - 1) * loo.mean()
                    scale = max(abs(p["gap"]), 1e-300)                 # differences relative to the excess loss itself
                    up("debiased excess loss = jackknife bias correction R est - (R - 1) mean(leave-one-out)",
                       abs(jk - p["gap_debiased"]) / scale)
                    up("debiased excess loss = chain_stats pooled_gap - pooled_gap_floor",
                       abs(p["gap"] - p["gap_floor"] - p["gap_debiased"]) / scale)
                for w in WEIGHTS:
                    up("kept_ratio(nuclear norm) = ratio of the merged norms",
                       rel(row[w]["gnorm_of_mean_root"] / row["muon_2b"]["gnorm_of_mean_root"], x["ratios"][w]["gnorm"]["value"]))
                    Wn = np.array([r[w]["W"] for r in rb]); Wd = np.array([r["muon_2b"]["W"] for r in rb])
                    v, se = jk_paired(lambda A, B: np.linalg.norm(A.mean(0) - W_ls) / np.linalg.norm(B.mean(0) - W_ls), Wn, Wd)
                    up("jk_paired = tb_merge.kept_ratio (distance ratio and its s.e.)",
                       rel(v, row[w]["dist_ratio_to_muon_2b"]), rel(se, row[w]["dist_ratio_to_muon_2b_se"]))
        PB.set_instance(4)
        for k, v in d.items():
            good = v <= 1e-8
            ok &= good
            print(f"   {k}: {v:.1e}  {'PASS' if good else 'FAIL'}")

    # 4. rerun determinism and the effect of the BLAS kernel (small task: instance 5, b = 8, S = 20000)
    print("4. the same small task (instance 5, b = 8, 20000 pairs) in fresh processes: twice with this machine's kernel, "
          f"once with OPENBLAS_CORETYPE={REPLAY_KERNEL}, once with Nehalem")
    outs = []
    for extra in ({}, {}, {"OPENBLAS_CORETYPE": REPLAY_KERNEL}, {"OPENBLAS_CORETYPE": "Nehalem"}):
        env = dict(os.environ, **extra)
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--probe"], capture_output=True, text=True,
                           env=env, cwd=XC.STUDY)
        assert p.returncode == 0 and p.stdout.strip(), f"the probe failed: {p.stderr[-500:]}"
        outs.append(json.loads(p.stdout.strip().splitlines()[-1]))
    same = all(outs[0][k] == outs[1][k] for k in kinds)
    ok &= same
    print(f"   kernel {outs[0]['kernel']}, two runs: {'identical bit for bit  PASS' if same else 'DIFFERENT  FAIL'}")
    for o in outs[2:]:
        dk = max(abs(float.fromhex(a) - float.fromhex(b)) for k in kinds for a, b in zip(outs[0][k]["W"], o[k]["W"]))
        print(f"   kernel {o['kernel']} against {outs[0]['kernel']}: largest difference of a root entry {dk:.2e} ("
              + ("the kernel changes the last bits" if dk > 0 else "no difference") + ")")

    # 5. random streams
    print("5. random streams")
    mine_tags = [stream_tag(t) for sh in tasks() for t in sh]
    main_tags = {stream_tag(t) for ph in (T.plan_Bzeros, T.plan_Bzeros2) for sh in ph() for t in sh}
    n_full = sum(len(INSTANCES) * (r1 - r0) for tier in TIERS for (b, r0, r1) in tier)
    good = (len(set(mine_tags)) == len(mine_tags) and not (set(mine_tags) & main_tags)
            and (KEEP_TIERS < len(TIERS) or (len(mine_tags) == n_full == len(INSTANCES) * sum(REPS.values())))
            and min(t[0] for t in mine_tags) > SEED + 1000 * 6 and tasks() == tasks()
            and all(n == REPS[b] for (i, b), n in planned_reps().items() if KEEP_TIERS == len(TIERS)))
    ok &= good
    print(f"   {len(mine_tags)} tasks, {len(set(mine_tags))} distinct tag lists [seed + 1000 inst, 1, b, rep]; first tags "
          f"{min(t[0] for t in mine_tags)}..{max(t[0] for t in mine_tags)}; shared with the {len(main_tags)} zeros of the main "
          f"phases: {len(set(mine_tags) & main_tags)}; plan identical at two calls and equal to the design: {'PASS' if good else 'FAIL'}")

    # 6. the removal of failed roots: a path that the stored replications of the main phases never take
    print("6. removal of failed roots, on a corrupted copy of the stored replications of instance 5, b = 8")
    if not stored:
        print("   SKIPPED: no stored shard")
        ok = False
    else:
        import copy
        o8 = sorted([r for r in stored if (r["inst"], r["b"]) == (5, 8)], key=lambda r: r["rep"])
        c8 = copy.deepcopy(o8)
        PB.set_instance(5)
        w_start = PB.W_LS.tolist()
        PB.set_instance(4)
        # replication 1: the corrected root left at the starting point W_LS (what the run of 2026-12-10 met once);
        # replication 3: only the root of Muon(b) failed
        c8[1]["corrected"].update({"W": w_start, "gnorm": 0.0, "dist": 0.0, "residual": 0.08, "success": False})
        c8[3]["muon_b"].update({"residual": 0.05, "success": False})
        r1, r3 = o8[1]["rep"], o8[3]["rep"]
        got, rec = summarize(c8)
        ref_a = summarize([r for r in o8 if r["rep"] != r1])[0]["5"]["summary"][0]            # without replication 1
        ref_b = summarize([r for r in o8 if r["rep"] not in (r1, r3)])[0]["5"]["summary"][0]  # without 1 and 3
        row = got["5"]["summary"][0]
        js = lambda x: json.dumps(x, default=XC._default, sort_keys=True)
        tests = {
            "the replication with a failed corrected root is removed and listed": rec["removed"] == [[5, 8, r1, {"corrected": 0.08}]],
            "the failed root of Muon(b) is listed": rec["muon_b_removed"] == [[5, 8, r3, 0.05]],
            "Muon(2b), corrected, weight 2: identical to the summary without that replication":
                row["reps"] == len(o8) - 1 and all(js(row[k]) == js(ref_a[k]) for k in RATIO_FIELDS)
                and js(row["xinst"]["ratios"]) == js(ref_a["xinst"]["ratios"]),
            "Muon(b): identical to the summary without the two replications":
                js(row["muon_b"]) == js(ref_b["muon_b"]) and row["xinst"]["reps_muon_b"] == len(o8) - 2
                and js(row["xinst"]["points"]["muon_b"]) == js(ref_b["xinst"]["points"]["muon_b"])
                and not row["xinst"]["muon_b_includes_failed_roots"],
            "no root above the threshold is left in the summary": all(row[k]["max_residual"] <= RESID_WARN for k in KINDS)}
        for name, good in tests.items():
            ok &= bool(good)
            print(f"   {name}: {'PASS' if good else 'FAIL'}")
    print("VALIDATION " + ("PASSED" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rep", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.probe:
        _probe(a.rep)
    elif a.plan:
        plan_report(a.smoke)
    elif a.finalize:
        finalize(a.smoke)
    elif a.validate:
        sys.exit(0 if validate() else 1)
    else:
        raise SystemExit(__doc__)
