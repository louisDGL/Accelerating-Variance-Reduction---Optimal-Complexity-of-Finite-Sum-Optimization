"""Complementary run "bigb" of the two-batch study (10 December 2026, evening): how fast does the zero of the
corrected mean field decay with the batch size?

Question. On the finite sum of the paper's Figure 3 (instance 4: ls_problem(n=2000, seed=4), W in R^{2x3}) the note
said before this run that the gradient norm of the zero of the corrected mean field sqrt2 Phi_2b - Phi_b "decays like
b^(-1.42 +- 0.06) between b = 8 and 64 (two points), slower than b^-2", next to a proved bound O(b^-3/2 log^3 b) for
bounded noise. Two points are not a fit. This run adds batch sizes up to 256 and replications, and fits the exponent.

Design, fixed before any result (constants below).
  Task = one replication of the main phases "Bzeros"/"Bzeros2" (tb_slurm.run_bzero -> phaseB_dynamics.zero_task): the
  tuple (instance, b, replication, S pairs, seed) with the SAME seeding, SeedSequence([20261210 + 1000 * 4, 1, b, rep]);
  S = 500000 nested pairs of half-batches drawn with replacement (common random numbers for the four fields), root
  finder hybr started at W_LS, fields muon_b, muon_2b, corrected (weight sqrt2), naive (weight 2).
    (i)  new batch sizes b in (12, 24, 48, 96, 128, 192, 256): replications 0, 1, ...
    (ii) existing batch sizes b in (8, 16, 32, 64): replications that continue after those of the main phases
         (b = 8: 0..15 exist; b >= 16: 0..63 exist), so that no stream is drawn twice and old and new replications are
         independent draws of the same estimator; finalize pools them (the old ones are read from the shards of the
         main phases, results/bias_law/two_batch/shards/Bzeros and Bzeros2, with tb_slurm.load).
  Numbers of new replications (NEW): chosen from the measured noise of one replication (NOISE64, RELSE below) so that
  the relative standard error of the corrected zero's gradient norm is about 5 % or less for b <= 64 and below 10 %
  up to b = 256 IF the zero keeps decaying like b^-3/2 beyond 64 (if it decays like b^-2 the relative error at b = 256
  is about twice larger: this is the quantity under test, so it cannot be guaranteed in advance).
  phaseB_dynamics.zero_task draws the indices of 100000 pairs at once: 2.4 GB at b = 256. `zero_task_blocks` below is
  the same function with the pairs drawn by blocks of at most 2^20 indices: the random stream of Generator.integers
  and the per-pair arithmetic do not depend on the block, so the roots are identical to the last bit (checked by
  --validate, on small cases against zero_task itself and at full size against a stored replication).
  A replication whose root finder reports a failure is kept in the means, as in tb_merge.merge_bzeros, and counted
  (keys all_success, n_fail, max_residual; the corrected values are also given without these replications).

Statistics (finalize).
  Per batch size, the row of tb_merge.merge_bzeros (`summary_row`: the same expressions with the same functions
  tb_merge.se / gap / flat_share / signed_along / dist_ratio / gap_ratio and phaseB_dynamics.gnorm) over old + new
  replications: for muon_b, muon_2b, corrected, naive the three metrics of the MEAN root (nuclear norm of the gradient,
  distance to W_LS, excess loss) with delete-one jackknife standard errors, and the ratios to Muon(2b) (paired
  jackknife). Added here: the gradient-norm ratio (delta method as analyze.py, and paired jackknife with
  tb_merge.kept_ratio); the noise floors of the three metrics from tb_merge.chain_stats applied to the roots (sign
  flips for the nuclear norm, tr(Sigma Cov)/(2R) for the excess loss, sqrt(tr Cov / R) for the distance) and whether
  each value is above three floors (nine for the excess loss, a square); debiased estimates.
  Conventions for a norm of a noisy mean (positive bias when the zero is small against its noise):
    "main"      the value at the mean root, as the main merge and the note (gnorm_of_mean_root, dist_of_mean_root,
                gap_of_mean_root); a point enters a fit only if it is above its three (nine) noise floors;
    "debiased"  gradient norm: gnorm_debiased of the main merge, sqrt(max(g^2 - s^2/R, 0)); distance:
                sqrt(max(d^2 - tr Cov / R, 0)); excess loss: value - floor (the last two are exactly unbiased in the
                square); all points with a positive value enter the fit;
    "jk"        gradient norm only: jackknife bias correction R g - (R - 1) mean(leave-one-out g).
  Exponent: weighted least squares of log(value) on log(b) (tb_merge.wls_slope, weights from the jackknife standard
  errors) over b >= 8, b >= 16, b >= 32; standard error (a) from the per-point standard errors, (b) by a bootstrap
  over the replications within each batch size (2000 resamplings, weights fixed, values recomputed at the resampled
  mean root); chi2, degrees of freedom, p-value; chi2 with the exponent fixed at -3/2 and at -2; quadratic term in
  log b (drift of the local exponent per octave); split fit b <= 32 against b >= 48; local exponents between
  consecutive batch sizes and between b and 2b. The same for the distance and the excess loss, and for the zero of
  Muon(2b) as a control (first order: exponent -1 in every metric; -2 for the excess loss, a square).
  The statement stored under "statement"/"verdict" calls an exponent (-3/2 or -2) excluded when the fitted one is more
  than three s.e. away, with the larger of the s.e. (a) inflated by sqrt(chi2/dof) when above one and the bootstrap
  s.d.; a drift is declared when the quadratic term is more than three s.e. from zero. It is given twice (review of
  2026-12-10): in the convention "main", whose fits do NOT contain the batch sizes within three noise floors (the
  range of each fit is printed and stored: "b >= 8" is not "up to 256" when the large batch sizes are unresolved),
  and in the convention "debiased", whose fits contain every batch size; verdict = {"main": ..., "debiased": ...}.
  Per batch size the macros give, next to the kept fractions of the main merge (upper limits within three floors):
  the debiased kept fractions and gradient norm, the number of noise floors, and the signed fraction of
  tb_merge.signed_along (linear in the root, no positive floor: the quantity to read when a norm is not resolved).
  A new replication whose root is not finite would be left out and listed (nonfinite_replications_left_out).

Budget (2026-12-10): 1852 shards, 5104 replications, about 148 core-hours estimated for a ceiling of 200 (the margin is
for slower nodes). If the cost must be cut: first b = 192 (35 core-hours, an intermediate size), then half of the
replications at b = 256 (34 core-hours; its relative s.e. is multiplied by 1.4).
Measured on the cluster (2026-12-10: the 1852 shards were written from 19:31 to 19:46 by 22 nodes): 119 core-hours,
60 to 98 s per task on average (b = 16 to 256; at most 150 s), longest shard 7.5 minutes, peak 355 MB, no failure of
the root finder. Outcome for the design: the noise of a replication is as predicted, but the zero decays faster than
b^-3/2 beyond b = 32, so the relative s.e. of its gradient norm is 11 to 24 % at b >= 96 instead of the 7 to 9 %
aimed at (5.3 and 6.2 % at b = 48 and 64 for 5 %), and b >= 128 are within three noise floors ("design" in bigb.json).

Validation (--validate, about a minute and a half, two processes for V2).
  V1  zero_task_blocks against phaseB_dynamics.zero_task, same seeds, small cases (b = 1, 5, 48; S not a multiple of the
      block): all roots, norms, residuals and flags identical.
  V2  replay of the task (4, 16, 0, 500000, 20261210) of the main phase Bzeros. The digits of a root after the
      twelfth are set by the kernel that OpenBLAS selects from the CPU (the 2x3 products of the fields; the root
      finder stops at 1e-10). Measured on 2026-12-10 on the machine of the VSCode session for the corrected zero's
      gradient norm of that task: stored 0.0010140393312992998; replayed 0.0010140393312996724 with the machine's own
      kernel (Haswell; the same with OPENBLAS_CORETYPE=Zen), ...2989995 with Sandybridge, ...2987885 with Nehalem
      (author of the script), and 0.0010140393312992998, the stored bits, with OPENBLAS_CORETYPE=Prescott (review of
      the same day): Prescott is the kernel that OpenBLAS reports on most cluster nodes (for 4203 of the 5104
      replications of this run, Haswell for the 901 others). Hence the three checks: (a) run_one against
      tb_slurm.run_bzero (the code of the main phase) in the process of the validation, own kernel, 20000 pairs:
      identical to the last bit; (b) the same at full size in two fresh interpreters started with
      OPENBLAS_CORETYPE=Prescott: identical to the last bit; (c) that run_one against the stored shard: identical to
      the last bit (on a machine where the kernel cannot be forced, (c) is accepted at 1e-9 relative and says so).
      A task rerun gives the same bits with the same kernel and the same 12 digits with another one, 1e7 times below
      the noise of a replication; each result records its kernel (key "blas").
  V3  summary_row over the existing replications of instance 4 against results/bias_law/two_batch/phaseB_zeros.json,
      every key of every batch size; and the two-point exponent of the note (1.42 +- 0.06) through `local_exponents`.

Usage (from the study directory experiments/bias_law/two_batch):
    python3 extra/x_bigb.py --plan                               shards, tasks, estimated core-hours
    python3 extra/x_pool.py pool --names bigb --workers W        the run (one pool per node; add --smoke for the tiny one)
    python3 extra/x_bigb.py --finalize [--smoke]                 statistics from the finished shards (missing ones listed)
    python3 extra/x_bigb.py --validate                           the three checks above
    python3 extra/x_bigb.py --time B [--S 500000]                one task at batch size B: seconds and peak memory
Outputs: results/bias_law/two_batch/extra/bigb_parts/ (one file per shard, written by x_pool.py), bigb.json,
bigb_macros.json (bigb_smoke.json, bigb_smoke_macros.json with --smoke; the smoke run uses 20000 pairs per replication,
its numbers mean nothing).
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np
from scipy.optimize import root
from scipy.stats import chi2 as CHI2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x_common as XC  # noqa: E402
import x_pool as XP  # noqa: E402

import phaseB_dynamics as PB  # noqa: E402
import tb_slurm as TS  # noqa: E402
import tb_merge as TM  # noqa: E402
from tb_lib import SQ2, polar2, nuc_stack  # noqa: E402

NAME = "bigb"
INST = 4                                   # the finite sum of the paper's Figure 3
SEED = 20261210                            # tb_slurm.SEED: the zero tasks are seeded [SEED + 1000 * INST, 1, b, rep]
S_FULL = 500_000                           # pairs per replication, as tb_slurm.plan_Bzeros
S_SMOKE = 20_000
BLOCK = 1 << 20                            # indices drawn at once (rows of a block = BLOCK // 2b)
KINDS = ("muon_b", "muon_2b", "corrected", "naive")
METRICS = ("gnorm", "dist", "gap")
OLD = {1: 16, 2: 16, 4: 16, 8: 16, 16: 64, 32: 64, 64: 64}     # replications 0..OLD[b]-1 of the main phases (instance 4)
# New replications per batch size (multiples of PER_SHARD). Predicted relative s.e. of the corrected zero's gradient
# norm after pooling, in RELSE (percent), from the measurements of 2026-12-10 described at NOISE64.
NEW = {8: 48, 12: 64, 16: 32, 24: 96, 32: 96, 48: 224, 64: 384, 96: 448, 128: 640, 192: 1152, 256: 1920}
PER_SHARD = {8: 4, 12: 4, 16: 4, 24: 4, 32: 4, 48: 4, 64: 4, 96: 4, 128: 4, 192: 3, 256: 2}
FIT_FROM = (8, 16, 32)                     # ranges b >= 8, b >= 16, b >= 32 (up to the largest batch size)
SPLIT = (32, 48)                           # split fit: b <= 32 against b >= 48
TARGET = {"le64": 5.0, "gt64": 10.0}       # relative s.e. (percent) aimed at for the corrected zero's gradient norm
BOOT = 2000
WORD = {8: "Eight", 12: "Twelve", 16: "Sixteen", 24: "Twentyfour", 32: "Thirtytwo", 48: "Fortyeight", 64: "Sixtyfour",
        96: "Ninetysix", 128: "Onetwoeight", 192: "Oneninetwo", 256: "Twofivesix"}
# Seconds of one core per task (replication), measured 2026-12-10 on the machine of the VSCode session (16 cores,
# shared, nice 19): see MEASURED_NOTE. Used by --plan only.
SEC = {8: 58, 12: 59, 16: 61, 24: 63, 32: 65, 48: 70, 64: 74, 96: 83, 128: 92, 192: 110, 256: 128}
MEASURED_NOTE = ("measured 2026-12-10 with --time, one full-size task (500000 pairs), one core at nice 19 on a shared 16-core "
                 "machine: b = 64: 74.1 s, b = 256: 128.2 s (peak 343 MB); the roots take the same number of field "
                 "evaluations at every b (11 to 13 per field) and the drawing of the pairs is linear in b (profiled), so "
                 "the other batch sizes are the line through these two, 56.1 + 0.282 b seconds; the same task of the "
                 "main phases (b = 16 to 64) took 65 to 80 s on average and at most 120 s on four cluster nodes")
PEAK_MB = 343.0                            # ru_maxrss of the full-size task at b = 256 (339 MB at b = 64)
STORED_KERNEL = "Prescott"                 # OpenBLAS kernel of the nodes that wrote the shards of the main phases (V2)
OLD_TWO_POINT = ("1.42", "0.06")           # exponent between b = 8 and 64 of the replications of the main phases: the figure
                                           # of the note before this run (V3 checks that these replications still give it)
CLUSTER_NOTE = ("measured during the run itself on the cluster, 2026-12-10 (1852 shards written from 19:31 to 19:46 by 22 "
                "nodes): mean seconds per task 67, 66, 60, 61, 62, 63, 68, 72, 77, 86, 98 at b = 8, 12, ..., 256 (at most 150), "
                "119 core-hours in total, longest shard 7.5 minutes, peak 355 MB per process")


# ----------------------------------------------------------------------------------------------------------------------
# the task: phaseB_dynamics.zero_task with the pairs drawn by blocks
# ----------------------------------------------------------------------------------------------------------------------
def zero_task_blocks(args, block=BLOCK):
    """phaseB_dynamics.zero_task (same arguments, same random stream, same arithmetic, same root finder) with the
    index array drawn by blocks of at most `block` indices instead of 100000 pairs: Generator.integers consumes its
    stream element by element in C order, and the einsum of a pair does not see the other pairs, so the moments
    A1, A2, C1, C2 and therefore the roots do not depend on the block (checked by validate()). Reads the instance of
    phaseB_dynamics (PB.set_instance before the call). Adds nfev of each root to the output of zero_task."""
    b, rep, S, seed = args
    X, Y, W_LS, N, D, K = PB.X, PB.Y, PB.W_LS, PB.N, PB.D, PB.K
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1, b, rep]))
    A1 = np.empty((S, D, D)); A2 = np.empty((S, D, D)); C1 = np.empty((S, K, D)); C2 = np.empty((S, K, D))
    rows = max(1, block // (2 * b))
    for s0 in range(0, S, rows):
        m = min(rows, S - s0)
        B = rng.integers(0, N, (m, 2 * b))
        XB, YB = X[B], Y[B]
        A1[s0:s0 + m] = np.einsum('sbi,sbj->sij', XB[:, :b], XB[:, :b]) / b
        A2[s0:s0 + m] = np.einsum('sbi,sbj->sij', XB[:, b:], XB[:, b:]) / b
        C1[s0:s0 + m] = np.einsum('sbk,sbj->skj', YB[:, :b], XB[:, :b]) / b
        C2[s0:s0 + m] = np.einsum('sbk,sbj->skj', YB[:, b:], XB[:, b:]) / b
    one = (b == 1)

    cache = {}

    def fields(w):
        key = w.tobytes()
        if key not in cache:
            cache.clear()
            Wm = w.reshape(K, D)[None]
            G1, G2 = Wm @ A1 - C1, Wm @ A2 - C2
            P1 = polar2(G1, one).mean(0); P2 = polar2(G2, one).mean(0); Pm = polar2(0.5 * (G1 + G2)).mean(0)
            cache[key] = (0.5 * (P1 + P2), Pm)                      # Phi_b (2 S samples), Phi_2b (S samples)
        return cache[key]

    kinds = {"muon_b": lambda w: fields(w)[0], "muon_2b": lambda w: fields(w)[1],
             "corrected": lambda w: SQ2 * fields(w)[1] - fields(w)[0],
             "naive": lambda w: 2.0 * fields(w)[1] - fields(w)[0]}
    out = {"b": b, "rep": rep}
    for name, fld in kinds.items():
        sol = root(lambda w: fld(w).reshape(-1), W_LS.reshape(-1), method='hybr', tol=1e-10, options={'maxfev': 400})
        Wz = sol.x.reshape(K, D)
        out[name] = {"gnorm": PB.gnorm(Wz), "dist": float(np.linalg.norm(Wz - W_LS)), "W": Wz.tolist(),
                     "residual": float(np.linalg.norm(fld(sol.x))), "success": bool(sol.success),
                     "nfev": int(sol.nfev)}
    return out


def blas_kernel():
    """Name of the OpenBLAS kernel in use (it sets the last digits of a root, see the docstring), or "unknown"."""
    try:
        from threadpoolctl import threadpool_info
        return ",".join(sorted({str(d.get("architecture")) for d in threadpool_info() if d.get("internal_api") == "openblas"})) or "unknown"
    except Exception:
        return "unknown"


def run_one(task):
    """One replication, in the format of tb_slurm.run_bzero: task = (instance, b, replication, S, seed)."""
    inst, b, rep, S, seed = task
    PB.set_instance(inst)                  # the pool starts a fresh process per shard; the instance is set per task
    t0 = time.time()
    r = zero_task_blocks((b, rep, S, seed + 1000 * inst))
    r["inst"] = inst
    r["S"] = S
    r["seconds"] = time.time() - t0
    r["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    r["blas"] = blas_kernel()
    return r


def tasks(smoke=False):
    """The shards: a pure function of the constants above."""
    if smoke:                              # two replications of two new and two existing batch sizes, one single one;
        q = 9_000_000                      # replication indices that no full-size plan uses: no stream is shared
        t = lambda b, rep: (INST, b, q + rep, S_SMOKE, SEED)
        return [[t(8, 0), t(8, 1)], [t(12, 0), t(12, 1)], [t(64, 0), t(64, 1)], [t(256, 0), t(256, 1)], [t(24, 0)]]
    out = []
    for b in sorted(NEW):
        first = OLD.get(b, 0)
        out += TS.cut([(INST, b, rep, S_FULL, SEED) for rep in range(first, first + NEW[b])], PER_SHARD[b])
    return out


# ----------------------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------------------
def old_replications():
    """Replications of instance 4 written by the main phases (read-only), and what is missing there."""
    if TS.SM:
        raise SystemExit("TB_SMOKE is set: tb_slurm would read the smoke shards of the main phases; unset it")
    res, missing, n = [], [], 0
    for phase in ("Bzeros", "Bzeros2"):
        r, m, k = TS.load(phase)
        res += r; missing += [f"{phase}/{i}" for i in m]; n += k
    return [r for r in res if r["inst"] == INST], missing, n


def summary_row(b, rb):
    """The row of tb_merge.merge_bzeros for one batch size: the same expressions in the same order (validate() checks
    that the existing replications give the values of phaseB_zeros.json). rb: replications in the order of the
    replication index; the instance of phaseB_dynamics must be set."""
    se, gap, flat_share = TM.se, TM.gap, TM.flat_share
    row = {"b": b, "reps": len(rb)}
    for k in KINDS:
        g = np.array([r[k]["gnorm"] for r in rb])
        Wmean = np.mean([r[k]["W"] for r in rb], axis=0)
        Ws = np.array([r[k]["W"] for r in rb]); R = len(rb)
        loo = np.array([PB.gnorm((Ws.sum(0) - Ws[i]) / (R - 1)) for i in range(R)]) if R > 1 else np.zeros(1)
        gbar = PB.gnorm(Wmean)
        s2 = max(float((g ** 2).mean()) - gbar ** 2, 0.0) * R / max(R - 1, 1)
        row[k] = {"gnorm_mean": float(g.mean()), "gnorm_se": se(g), "gnorm_of_mean_root": gbar,
                  "gnorm_of_mean_root_jk_se": float(np.sqrt((R - 1) / R * ((loo - loo.mean()) ** 2).sum())),
                  "gnorm_debiased": float(np.sqrt(max(gbar ** 2 - s2 / R, 0.0))),
                  "all_success": bool(all(r[k]["success"] for r in rb)),
                  "max_residual": float(max(r[k]["residual"] for r in rb))}
        dev = Ws - PB.W_LS
        dloo = np.array([np.linalg.norm((dev.sum(0) - dev[i]) / (R - 1)) for i in range(R)]) if R > 1 else np.zeros(1)
        gloo = np.array([gap((dev.sum(0) - dev[i]) / (R - 1), PB.SIG) for i in range(R)]) if R > 1 else np.zeros(1)
        row[k].update({"dist_of_mean_root": float(np.linalg.norm(dev.mean(0))),
                       "dist_of_mean_root_jk_se": float(np.sqrt((R - 1) / R * ((dloo - dloo.mean()) ** 2).sum())),
                       "flat_share": flat_share(dev.mean(0), PB.SIG),
                       "gap_of_mean_root": gap(dev.mean(0), PB.SIG),
                       "gap_of_mean_root_jk_se": float(np.sqrt((R - 1) / R * ((gloo - gloo.mean()) ** 2).sum()))})
    if len(rb) > 1:
        for k in ("corrected", "naive", "muon_b"):
            fr, fse = TM.signed_along([r[k]["W"] for r in rb], [r["muon_2b"]["W"] for r in rb], PB.W_LS, PB.SIG, paired=True)
            row[k]["signed_fraction_of_muon_2b"] = fr; row[k]["signed_fraction_of_muon_2b_se"] = fse
            dr, dse = TM.dist_ratio([r[k]["W"] for r in rb], [r["muon_2b"]["W"] for r in rb], PB.W_LS, paired=True)
            row[k]["dist_ratio_to_muon_2b"] = dr; row[k]["dist_ratio_to_muon_2b_se"] = dse
            gr, gse = TM.gap_ratio([r[k]["W"] for r in rb], [r["muon_2b"]["W"] for r in rb], PB.W_LS, PB.SIG, paired=True)
            row[k]["gap_ratio_to_muon_2b"] = gr; row[k]["gap_ratio_to_muon_2b_se"] = gse
    gain = np.array([r["muon_2b"]["gnorm"] / r["corrected"]["gnorm"] for r in rb])
    row["gain_over_muon_2b"] = {"ratio_of_means": row["muon_2b"]["gnorm_mean"] / row["corrected"]["gnorm_mean"],
                                "ratio_of_mean_roots": row["muon_2b"]["gnorm_of_mean_root"] / row["corrected"]["gnorm_of_mean_root"],
                                "mean_of_ratios": float(gain.mean()), "se_of_ratios": se(gain)}
    return row


def metric_stack(dev, metric):
    """The metric of every deviation W - W_LS of a stack (..., K, D)."""
    if metric == "gnorm":
        return nuc_stack(dev @ PB.SIG)
    if metric == "dist":
        return np.linalg.norm(dev, axis=(-2, -1))
    return 0.5 * np.einsum("...ij,jk,...ik->...", dev, PB.SIG, dev)


def add_extras(row, rb):
    """What this run adds to a row of the main merge (R >= 2): failures, noise floors and whether the three metrics
    are above them, debiased estimates, the gradient-norm ratio to Muon(2b), mean deviation and covariance."""
    R = len(rb)
    for k in KINDS:
        e = row[k]
        Ws = np.array([r[k]["W"] for r in rb]); dev = Ws - PB.W_LS
        ok = np.array([r[k]["success"] for r in rb])
        e["n_fail"] = int((~ok).sum())
        e["fail_reps"] = [int(r["rep"]) for r in rb if not r[k]["success"]]
        e["nfev_max"] = int(max(r[k].get("nfev", -1) for r in rb))          # -1: replications of the main phases
        st = TM.chain_stats(Ws, Ws, PB.W_LS, PB.SIG)                         # the roots in the place of tail averages
        assert abs(st["bias"] - e["gnorm_of_mean_root"]) <= 1e-9 * e["gnorm_of_mean_root"] + 1e-15, (row["b"], k)
        assert abs(st["pooled_gap"] - e["gap_of_mean_root"]) <= 1e-9 * e["gap_of_mean_root"] + 1e-18, (row["b"], k)
        dfl = float(np.sqrt(st["tail_var_trace"] / R))                       # analyze.dist_resolved
        loo = np.array([PB.gnorm((Ws.sum(0) - Ws[i]) / (R - 1)) for i in range(R)])
        g, d, gp = e["gnorm_of_mean_root"], e["dist_of_mean_root"], e["gap_of_mean_root"]
        e.update({
            "gnorm_floor": st["bias_noise_floor"], "gnorm_over_floor": g / st["bias_noise_floor"],
            "gnorm_resolved": bool(g > 3.0 * st["bias_noise_floor"]),
            "dist_floor": dfl, "dist_over_floor": d / dfl, "dist_resolved": bool(d > 3.0 * dfl),
            "gap_floor": st["pooled_gap_floor"], "gap_over_floor": gp / st["pooled_gap_floor"],
            "gap_resolved": bool(gp > 9.0 * st["pooled_gap_floor"]),
            "gnorm_rel_se": e["gnorm_of_mean_root_jk_se"] / g,
            "gnorm_jk_debiased": float(R * g - (R - 1) * loo.mean()),
            "dist_debiased": float(np.sqrt(max(d * d - st["tail_var_trace"] / R, 0.0))),
            "gap_debiased": float(gp - st["pooled_gap_floor"]),
            "mean_dev": dev.mean(0), "cov_dev": np.cov(dev.reshape(R, -1), rowvar=False)})
        if e["n_fail"] and R - e["n_fail"] >= 2:                             # sensitivity: without the failed roots
            e["gnorm_of_mean_root_converged_only"] = PB.gnorm(Ws[ok].mean(0))
    m2 = row["muon_2b"]
    for k in ("corrected", "naive", "muon_b"):
        e = row[k]
        r = e["gnorm_of_mean_root"] / m2["gnorm_of_mean_root"]
        e["gnorm_ratio_to_muon_2b"] = r                                      # analyze.py, macro BzeroKept: delta method
        e["gnorm_ratio_to_muon_2b_se"] = r * float(np.hypot(e["gnorm_of_mean_root_jk_se"] / e["gnorm_of_mean_root"],
                                                            m2["gnorm_of_mean_root_jk_se"] / m2["gnorm_of_mean_root"]))
        rj, sj = TM.kept_ratio(lambda dv: TM.nuc(dv @ PB.SIG), [x[k]["W"] for x in rb],
                               [x["muon_2b"]["W"] for x in rb], PB.W_LS, paired=True)
        assert abs(rj - r) <= 1e-9 * abs(r), (row["b"], k)
        e["gnorm_ratio_to_muon_2b_jk_se"] = sj
        for mt, val, s in (("gnorm", r, e["gnorm_ratio_to_muon_2b_se"]),
                           ("dist", e["dist_ratio_to_muon_2b"], e["dist_ratio_to_muon_2b_se"]),
                           ("gap", e["gap_ratio_to_muon_2b"], e["gap_ratio_to_muon_2b_se"])):
            e[f"{mt}_ratio_resolved"] = bool(e[f"{mt}_resolved"] and m2[f"{mt}_resolved"])
            e[f"{mt}_ratio_upper_limit"] = float(val + 2.0 * s)              # quoted when the ratio is not resolved


VALUE_KEY = {"gnorm": "gnorm_of_mean_root", "dist": "dist_of_mean_root", "gap": "gap_of_mean_root"}
DEB_KEY = {"gnorm": "gnorm_debiased", "dist": "dist_debiased", "gap": "gap_debiased"}
assert all(NEW[b] % PER_SHARD[b] == 0 for b in NEW) and TS.SEED == SEED and set(NEW) == set(WORD) == set(SEC)


def points(rows, kind, metric, conv, bmin, bmax=None):
    """Points (b, value, s.e.) of a fit and the batch sizes left out. conv: "main" (points above their floors),
    "main_all" (all points), "debiased", "jk" (see the module docstring). The s.e. is the jackknife s.e. of the value
    at the mean root; for the two debiased square roots it is multiplied by value / debiased value (delta method)."""
    bs, vals, ses, out = [], [], [], []
    for row in rows:
        b = row["b"]
        if b < bmin or (bmax is not None and b > bmax) or row["reps"] < 2:
            continue
        e = row[kind]
        v0, s0 = e[VALUE_KEY[metric]], e[VALUE_KEY[metric] + "_jk_se"]
        if conv in ("main", "main_all"):
            v, s = v0, s0
            if conv == "main" and not e[f"{metric}_resolved"]:
                out.append(b); continue
        elif conv == "jk":
            v, s = e["gnorm_jk_debiased"], s0
        else:
            v = e[DEB_KEY[metric]]
            s = s0 if metric == "gap" else (s0 * v0 / v if v > 0 else np.inf)
        if not (v > 0 and s > 0 and np.isfinite(s)):
            out.append(b); continue
        bs.append(b); vals.append(v); ses.append(s)
    return bs, vals, ses, out


def wls_coef(bs, vals, ses):
    """Coefficients c with slope = sum_j c_j log(value_j): the weighted least squares of tb_merge.wls_slope."""
    x = np.log(np.asarray(bs, float)); w = (np.asarray(vals) / np.asarray(ses)) ** 2
    A = np.vstack([x, np.ones_like(x)]).T
    return (np.linalg.inv(A.T @ (A * w[:, None])) @ (A.T * w))[0]


def fit_power(bs, vals, ses, left_out=()):
    """Weighted least squares of log(value) on log(b) with tb_merge.wls_slope, and what is asked of the fit."""
    n = len(bs)
    out = {"b": [int(b) for b in bs], "n": n, "left_out": [int(b) for b in left_out]}
    if n < 2:
        return out
    vals, ses = np.asarray(vals, float), np.asarray(ses, float)
    sl, sl_se, pref, c2 = TM.wls_slope(bs, vals, ses)
    out.update({"slope": sl, "slope_se": sl_se, "prefactor": pref, "chi2": c2, "dof": n - 2,
                "p_value": float(CHI2.sf(c2, n - 2)) if n > 2 else None,
                # s.e. inflated by sqrt(chi2 / dof) when the fit is poor (the power law is then not adequate)
                "slope_se_scaled": float(sl_se * np.sqrt(max(1.0, c2 / (n - 2)))) if n > 2 else None})
    x = np.log(np.asarray(bs, float)); y = np.log(vals); w = (vals / ses) ** 2
    assert abs(float(wls_coef(bs, vals, ses) @ y) - sl) < 1e-9
    out["fixed"] = {}
    for key, p0 in (("minus_three_halves", -1.5), ("minus_two", -2.0), ("minus_one", -1.0)):
        c = float((w * (y - p0 * x)).sum() / w.sum())                        # free prefactor, fixed exponent
        cf = float((w * (y - p0 * x - c) ** 2).sum())
        out["fixed"][key] = {"exponent": p0, "chi2": cf, "dof": n - 1, "p_value": float(CHI2.sf(cf, n - 1)),
                             "z": float((sl - p0) / sl_se)}                  # z: fitted slope minus p0, in s.e.
    if n >= 4:                                                               # log v = a + p u + q u^2, u = log b - mean
        u = x - float((w * x).sum() / w.sum())
        A = np.vstack([np.ones_like(u), u, u * u]).T
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        coef = cov @ (A.T @ (w * y))
        q, qse = float(coef[2]), float(np.sqrt(cov[2, 2]))
        out["quadratic"] = {"curvature": q, "curvature_se": qse, "z": q / qse,
                            "exponent_change_per_octave": 2.0 * q * float(np.log(2.0)),
                            "exponent_change_per_octave_se": 2.0 * qse * float(np.log(2.0)),
                            "chi2": float((w * (y - A @ coef) ** 2).sum()), "dof": n - 3}
    return out


def local_exponents(bs, vals, ses, octave=False):
    """Log-ratio exponents between consecutive batch sizes (or between b and 2b), with the s.e. of analyze.py:
    hypot of the two relative s.e. over the log of the ratio of the batch sizes."""
    out = []
    idx = {b: i for i, b in enumerate(bs)}
    pairs = [(b, 2 * b) for b in bs if 2 * b in idx] if octave else list(zip(bs[:-1], bs[1:]))
    for b0, b1 in pairs:
        i, j = idx[b0], idx[b1]
        L = float(np.log(b1 / b0))
        out.append({"b0": int(b0), "b1": int(b1), "exponent": float(np.log(vals[j] / vals[i]) / L),
                    "se": float(np.hypot(ses[i] / vals[i], ses[j] / vals[j]) / L)})
    return out


def bootstrap_values(devs, seed_b):
    """Resampled mean deviations of one batch size: (BOOT, K, D). devs: (R, K, D). Multinomial counts of the R
    replications; one stream per batch size, SeedSequence([SEED + 1000 * INST, 9, b]) (the tasks use [.., 1, b, rep])."""
    R = len(devs)
    rng = np.random.default_rng(np.random.SeedSequence([SEED + 1000 * INST, 9, seed_b]))
    cnt = rng.multinomial(R, np.full(R, 1.0 / R), size=BOOT)
    return (cnt @ devs.reshape(R, -1) / R).reshape(BOOT, *devs.shape[1:])


def analysis(rows, devs):
    """All the fits. rows: summary rows with extras (b >= 8, R >= 2); devs: {b: {kind: (R, K, D)}}."""
    out = {"fits": {}, "local": {}, "octave": {}, "split": {}, "bootstrap": {}}
    bmax = max(row["b"] for row in rows)
    boot = {}                                                                # (b, kind) -> resampled mean deviations
    for row in rows:
        for kind in ("corrected", "muon_2b"):
            boot[(row["b"], kind)] = bootstrap_values(devs[row["b"]][kind], row["b"])
    for kind in KINDS:
        for metric in METRICS:
            convs = ("main", "main_all", "debiased") + (("jk",) if metric == "gnorm" else ())
            for conv in convs:
                for bmin in FIT_FROM:
                    bs, vals, ses, left = points(rows, kind, metric, conv, bmin)
                    key = f"{kind}/{metric}/{conv}/b>={bmin}"
                    f = fit_power(bs, vals, ses, left)
                    if kind in ("corrected", "muon_2b") and conv in ("main", "main_all") and f["n"] >= 3:
                        c = wls_coef(bs, vals, ses)                          # bootstrap over replications, fixed weights
                        yb = np.stack([np.log(metric_stack(boot[(b, kind)], metric)) for b in bs], axis=1)
                        sb = yb @ c
                        f["bootstrap"] = {"resamplings": BOOT, "slope_sd": float(sb.std(ddof=1)),
                                          "slope_mean": float(sb.mean()),
                                          "slope_q025": float(np.quantile(sb, 0.025)),
                                          "slope_q975": float(np.quantile(sb, 0.975)),
                                          "fraction_below_minus_two": float((sb < -2.0).mean()),
                                          "fraction_above_minus_three_halves": float((sb > -1.5).mean())}
                    out["fits"][key] = f
                bs, vals, ses, left = points(rows, kind, metric, conv, FIT_FROM[0])
                if len(bs) >= 2:
                    out["local"][f"{kind}/{metric}/{conv}"] = local_exponents(bs, vals, ses)
                    out["octave"][f"{kind}/{metric}/{conv}"] = local_exponents(bs, vals, ses, octave=True)
                lo = points(rows, kind, metric, conv, FIT_FROM[0], SPLIT[0])
                hi = points(rows, kind, metric, conv, SPLIT[1], bmax)
                if len(lo[0]) >= 2 and len(hi[0]) >= 2:                      # independent points: the difference has a s.e.
                    fl, fh = fit_power(*lo[:3]), fit_power(*hi[:3])
                    dse = float(np.hypot(fl["slope_se"], fh["slope_se"]))
                    out["split"][f"{kind}/{metric}/{conv}"] = {
                        "low": {k: fl[k] for k in ("b", "slope", "slope_se", "chi2", "dof")},
                        "high": {k: fh[k] for k in ("b", "slope", "slope_se", "chi2", "dof")},
                        "high_minus_low": fh["slope"] - fl["slope"], "se": dse,
                        "z": (fh["slope"] - fl["slope"]) / dse}
    return out


CONV_TEXT = {"main": "convention 'main' (value at the mean root; only the batch sizes above three noise floors, nine for the loss)",
             "debiased": "convention 'debiased' (see the conventions; every batch size with a positive value)"}


def _statement(an, conv):
    """Lines and verdict of one convention ("main" or "debiased"), from the fits of the corrected zero."""
    lines, verdict = [], {}
    for bmin in FIT_FROM:
        f = an["fits"].get(f"corrected/gnorm/{conv}/b>={bmin}", {})
        if "slope" not in f or f["n"] < 3:
            lines.append(f"b >= {bmin}: fewer than three batch sizes in the fit, no verdict")
            continue
        bt = f.get("bootstrap", {}).get("slope_sd")
        se = max(f["slope_se_scaled"], bt or 0.0)                           # the most cautious of the s.e.
        z32, z2 = (f["slope"] + 1.5) / se, (f["slope"] + 2.0) / se
        v = {"exponent": f["slope"], "se_used": se, "batch_sizes": f["b"], "left_out": f["left_out"],
             "z_vs_minus_three_halves": z32, "z_vs_minus_two": z2,
             "excludes_minus_two": bool(abs(z2) > 3.0), "excludes_minus_three_halves": bool(abs(z32) > 3.0),
             "power_law_adequate": bool(f["p_value"] > 0.01)}
        verdict[f"b>={bmin}"] = v
        lines.append(
            f"b >= {bmin} ({f['n']} batch sizes {f['b'][0]}..{f['b'][-1]}"
            + (f", left out: {f['left_out']}" if f["left_out"] else "") + f"): exponent {f['slope']:.3f} +- {f['slope_se']:.3f} "
            f"(per-point s.e.)" + (f", bootstrap s.d. {bt:.3f}" if bt is not None else "") + f", chi2 {f['chi2']:.1f} "
            f"on {f['dof']} d.o.f. (p = {f['p_value']:.3f}); with the larger s.e. {se:.3f}: {z32:+.1f} s.e. from -3/2, "
            f"{z2:+.1f} s.e. from -2; fixed exponent -3/2: chi2 {f['fixed']['minus_three_halves']['chi2']:.1f}, "
            f"-2: chi2 {f['fixed']['minus_two']['chi2']:.1f} on {f['n'] - 1} d.o.f. -> "
            + ("b^-2 excluded" if v["excludes_minus_two"] else "b^-2 not excluded") + ", "
            + ("b^-3/2 excluded" if v["excludes_minus_three_halves"] else "b^-3/2 not excluded")
            + ("" if v["power_law_adequate"] else "; a single power law does not fit (p < 0.01)"))
    f = an["fits"].get(f"corrected/gnorm/{conv}/b>={FIT_FROM[0]}", {})
    if "quadratic" in f:
        q = f["quadratic"]
        verdict["drift"] = {"exponent_change_per_octave": q["exponent_change_per_octave"],
                            "se": q["exponent_change_per_octave_se"], "z": q["z"], "drifts": bool(abs(q["z"]) > 3.0)}
        lines.append(f"drift over b >= {FIT_FROM[0]} ({f['b'][0]}..{f['b'][-1]}): the local exponent changes by "
                     f"{q['exponent_change_per_octave']:+.3f} +- {q['exponent_change_per_octave_se']:.3f} per doubling of b "
                     f"(quadratic term, {q['z']:+.1f} s.e.) -> "
                     + ("a drift is detected" if abs(q["z"]) > 3.0 else "no drift detected at three s.e."))
    oc = an["octave"].get(f"corrected/gnorm/{conv}", [])
    if oc:
        verdict["octave"] = oc
        lines.append("local exponents between b and 2b: " + ", ".join(
            f"{e['b0']}-{e['b1']}: {e['exponent']:.2f} +- {e['se']:.2f}" for e in oc))
    s = an["split"].get(f"corrected/gnorm/{conv}")
    if s:
        verdict["split"] = {"low": s["low"]["slope"], "high": s["high"]["slope"], "z": s["z"]}
        lines.append(f"split: exponent {s['low']['slope']:.3f} +- {s['low']['slope_se']:.3f} on b <= {SPLIT[0]}, "
                     f"{s['high']['slope']:.3f} +- {s['high']['slope_se']:.3f} on b >= {SPLIT[1]} (batch sizes {s['high']['b']}; "
                     f"difference {s['z']:+.1f} s.e.)")
    for metric, nm in (("dist", "distance to W_LS"), ("gap", "excess loss")):
        fs = [(bmin, an["fits"].get(f"corrected/{metric}/{conv}/b>={bmin}", {})) for bmin in FIT_FROM]
        txt = ", ".join(f"b >= {bmin}: {f['slope']:.3f} +- {f['slope_se']:.3f} (chi2 {f['chi2']:.1f}/{f['dof']}, {f['b'][0]}..{f['b'][-1]})"
                        for bmin, f in fs if "slope" in f and f["n"] >= 3)
        if txt:
            verdict[metric] = {f"b>={bmin}": {"exponent": f["slope"], "se": f["slope_se"], "chi2": f["chi2"], "dof": f["dof"],
                                              "batch_sizes": f["b"]}
                               for bmin, f in fs if "slope" in f and f["n"] >= 3}
            lines.append(f"{nm} of the corrected zero, exponent: {txt}")
    return lines, verdict


def statement(an, rows):
    """The verdict in words, from the fits of the corrected zero's gradient norm: once in the convention of the main
    merge (the batch sizes whose value is within three noise floors are NOT in these fits: the range is printed) and
    once in the debiased convention (every batch size), then the control. verdict = {"main": ..., "debiased": ...}."""
    lines, verdict = [], {}
    for conv in ("main", "debiased"):
        l, v = _statement(an, conv)
        lines.append(f"gradient norm of the corrected zero, {CONV_TEXT[conv]}:")
        lines += ["  " + x for x in l]
        verdict[conv] = v
    un = [row["b"] for row in rows if not row["corrected"]["gnorm_resolved"]]
    verdict["batch_sizes_within_three_floors"] = un
    if un:
        lines.append(f"batch sizes whose corrected gradient norm is within three noise floors (upper limits; absent from the "
                     f"'main' fits; in the 'debiased' fits unless listed there as left out): {un}")
    f = an["fits"].get(f"muon_2b/gnorm/main/b>={FIT_FROM[0]}", {})
    if "slope" in f:
        lines.append(f"control, zero of Muon(2b), b >= {FIT_FROM[0]}: exponent {f['slope']:.4f} +- {f['slope_se']:.4f} "
                     f"(chi2 {f['chi2']:.1f} on {f['dof']} d.o.f.; first order: -1)")
    return lines, verdict


def predicted_relse():
    """Relative s.e. (percent) of the corrected zero's gradient norm predicted by the design: the jackknife s.e. of one
    replication measured on the main phases (PERREP), a zero decaying like b^-3/2 beyond 64 (SIGNAL)."""
    return {b: 100.0 * PERREP[b] / np.sqrt(OLD.get(b, 0) + NEW[b]) / SIGNAL[b] for b in sorted(NEW)}


# Noise of one replication (S = 500000): jackknife s.e. of the corrected zero's gradient norm times sqrt(R).
# b = 8..64: phaseB_zeros.json (16, 64, 64, 64 replications). Other b: interpolation, and beyond 64 the law b^-1/2
# checked on 2026-12-10 with reduced replications (see NOISE_NOTE). SIGNAL: gradient norm of the corrected zero,
# phaseB_zeros.json up to 64, log-interpolation between, b^-3/2 beyond 64 (the hypothesis of the design).
PERREP = {8: 2.27e-4, 12: 2.0e-4, 16: 1.82e-4, 24: 1.5e-4, 32: 1.29e-4, 48: 1.18e-4, 64: 1.08e-4, 96: 0.88e-4,
          128: 0.76e-4, 192: 0.62e-4, 256: 0.54e-4}
SIGNAL = {8: 2.10e-3, 12: 1.21e-3, 16: 8.16e-4, 24: 4.67e-4, 32: 3.14e-4, 48: 1.71e-4, 64: 1.09e-4, 96: 5.95e-5,
          128: 3.86e-5, 192: 2.10e-5, 256: 1.37e-5}
NOISE_NOTE = ("s.e. of one replication at b <= 64 from phaseB_zeros.json; beyond, b^-1/2: on 2026-12-10, 12 replications of "
              "20000 pairs (scratch seeds, never pooled) gave an r.m.s. noise of the corrected root's gradient of 8.58e-4 "
              "at b = 64 and 4.00e-4 at b = 256 (ratio 0.47; b^-1/2 gives 0.50), and 8.58e-4 / 5 = 1.72e-4 agrees with the "
              "1.67e-4 of the 64 stored replications of 500000 pairs (noise in 1/sqrt(S)). The predicted relative s.e. "
              "assume a zero in b^-3/2 beyond b = 64; with b^-2 they are 1.2 (b = 96) to 2 (b = 256) times larger")


# ----------------------------------------------------------------------------------------------------------------------
# finalize
# ----------------------------------------------------------------------------------------------------------------------
def pooled_rows(new, old):
    """{b: replications sorted by index} from the old and the new replications; no (b, rep) may appear twice."""
    by = {}
    for src, rs in (("main", old), ("bigb", new)):
        for r in rs:
            by.setdefault(r["b"], {})
            assert r["rep"] not in by[r["b"]], f"replication {r['rep']} of b = {r['b']} appears twice"
            by[r["b"]][r["rep"]] = dict(r, source=src)
    return {b: [by[b][rep] for rep in sorted(by[b])] for b in sorted(by)}


def finalize(smoke=False):
    t0 = time.time()
    PB.set_instance(INST)
    tk, res, missing, nshards = XP.load(NAME, smoke)
    assert all(t[0] == INST and r["inst"] == INST and (t[1], t[2]) == (r["b"], r["rep"]) for t, r in zip(tk, res))
    assert all(t[3] == (S_SMOKE if smoke else S_FULL) and t[4] == SEED for t in tk)
    finite = lambda r: all(bool(np.all(np.isfinite(r[k]["W"]))) for k in KINDS)
    nonfinite = [(int(r["b"]), int(r["rep"])) for r in res if not finite(r)]
    if nonfinite:                          # would turn every mean into nan (the main merge has no such case): left out, counted
        print(f"WARNING: {len(nonfinite)} new replication(s) with a root that is not finite are LEFT OUT: {nonfinite[:20]}", flush=True)
        res = [r for r in res if finite(r)]
    old, old_missing, old_n = old_replications()
    print(f"{NAME}{' (smoke)' if smoke else ''}: {nshards - len(missing)}/{nshards} shards read, {len(res)} new replications; "
          f"{len(old)} replications of the main phases (instance {INST})", flush=True)
    if missing:
        head = ", ".join(map(str, missing[:20])) + (", ..." if len(missing) > 20 else "")
        print(f"WARNING: {len(missing)} of {nshards} shards are MISSING ({head}); the statistics below use what exists", flush=True)
    else:
        print("no shard is missing", flush=True)
    if old_missing or not old:
        print(f"WARNING: {len(old_missing)} shard(s) of the main phases Bzeros/Bzeros2 not found: the existing "
              f"replications are {'absent' if not old else 'incomplete'} in the pooled statistics", flush=True)
    by = pooled_rows(res, old)
    rows, devs, single = [], {}, []
    for b, rb in by.items():
        row = summary_row(b, rb)
        n_old = sum(1 for r in rb if r["source"] == "main")
        row.update({"reps_old": n_old, "reps_new": len(rb) - n_old, "rep_indices": [int(rb[0]["rep"]), int(rb[-1]["rep"])],
                    "pairs_per_replication": sorted({int(r.get("S", S_FULL)) for r in rb})})
        if len(rb) >= 2:
            add_extras(row, rb)
            devs[b] = {k: np.array([r[k]["W"] for r in rb]) - PB.W_LS for k in KINDS}
        else:
            single.append(b)
        rows.append(row)
    fit_rows = [row for row in rows if row["b"] >= FIT_FROM[0] and row["reps"] >= 2]
    an = analysis(fit_rows, devs) if len(fit_rows) >= 2 else {"fits": {}, "local": {}, "octave": {}, "split": {}}
    lines, verdict = statement(an, fit_rows) if len(fit_rows) >= 2 else ([], {})
    design = {b: {"reps_planned": OLD.get(b, 0) + NEW[b], "reps_done": next((r["reps"] for r in rows if r["b"] == b), 0),
                  "target_rel_se_percent": TARGET["le64" if b <= 64 else "gt64"],
                  "predicted_rel_se_percent": float(predicted_relse()[b]),
                  "measured_rel_se_percent": next((100.0 * r["corrected"]["gnorm_rel_se"] for r in rows
                                                   if r["b"] == b and r["reps"] >= 2), None)} for b in sorted(NEW)}
    for b, d in design.items():
        d["target_met"] = None if d["measured_rel_se_percent"] is None else bool(d["measured_rel_se_percent"] <= d["target_rel_se_percent"])
    core_s = float(sum(r["seconds"] for r in res))
    out = {"meta": XC.meta(name=NAME, smoke=bool(smoke), instance=f"ls_problem(n=2000, seed={INST})", seed=SEED,
                           seeds="SeedSequence([20261210 + 1000 * 4, 1, b, replication]) as tb_slurm.run_bzero; "
                                 "bootstrap SeedSequence([20261210 + 1000 * 4, 9, b])",
                           S_pairs=S_SMOKE if smoke else S_FULL, block=BLOCK, new_replications=NEW, old_replications=OLD,
                           per_shard=PER_SHARD, fit_from=FIT_FROM, split=SPLIT, bootstrap=BOOT,
                           noise_floor_flips=TM.FLIPS),
           "smoke": bool(smoke), "shards": nshards, "missing_shards": missing, "n_missing_shards": len(missing),
           "main_phase_shards_missing": old_missing, "new_replications_done": len(res),
           "nonfinite_replications_left_out": nonfinite,
           "old_replications_read": len(old), "core_seconds_new": core_s,
           "max_task_seconds": float(max((r["seconds"] for r in res), default=0.0)),
           "max_rss_mb": float(max((r["maxrss_mb"] for r in res), default=0.0)),
           "seconds_per_task_by_b": {str(b): float(np.mean([r["seconds"] for r in res if r["b"] == b]))
                                     for b in sorted({r["b"] for r in res})},
           "batch_sizes_with_one_replication": single,
           "blas_kernels_of_new_replications": {k: sum(1 for r in res if r.get("blas", "unknown") == k) for k in sorted({r.get("blas", "unknown") for r in res})},
           "conventions": {"main": "value at the mean root over the replications (tb_merge.merge_bzeros); in a fit, only "
                                   "the points above three noise floors (nine for the excess loss)",
                           "main_all": "the same, all points",
                           "debiased": "gnorm: gnorm_debiased of tb_merge.merge_bzeros; dist: sqrt(max(d^2 - tr Cov / R, 0)); "
                                       "gap: value - tr(Sigma Cov)/(2R)",
                           "jk": "gnorm: R g - (R - 1) mean of the leave-one-out values"},
           "design": design, "summary": rows, "statement": lines, "verdict": verdict}
    out.update(an)
    tag = NAME + ("_smoke" if smoke else "")
    XC.dump(f"{tag}.json", out)
    mac = macros(out, f"results/bias_law/two_batch/extra/{tag}.json")
    XC.write_macros(tag, mac)
    report(out)
    print(f"written {tag}.json and {tag}_macros.json ({len(mac)} macros) in {time.time() - t0:.0f} s", flush=True)
    return out


def report(out):
    print(f"   b  reps(old+new) | corrected |grad|_* (jk se, rel)   floors  debiased  jk-deb | kept of Muon(2b): grad %     "
          f"loss %        dist %     | Muon(2b) |grad|_*  | fails")
    for row in out["summary"]:
        if row["reps"] < 2 or row["b"] < FIT_FROM[0]:
            continue
        c, m2 = row["corrected"], row["muon_2b"]
        print(f"  {row['b']:3d} {row['reps_old']:4d}+{row['reps_new']:<5d}| {c['gnorm_of_mean_root']:.3e} ({c['gnorm_of_mean_root_jk_se']:.1e}, "
              f"{100 * c['gnorm_rel_se']:4.1f} %) {c['gnorm_over_floor']:6.1f}  {c['gnorm_debiased']:.3e} {c['gnorm_jk_debiased']:.3e} | "
              f"{100 * c['gnorm_ratio_to_muon_2b']:6.2f}+-{100 * c['gnorm_ratio_to_muon_2b_se']:.2f}{'' if c['gnorm_ratio_resolved'] else '*'}  "
              f"{100 * c['gap_ratio_to_muon_2b']:6.3f}+-{100 * c['gap_ratio_to_muon_2b_se']:.3f}{'' if c['gap_ratio_resolved'] else '*'}  "
              f"{100 * c['dist_ratio_to_muon_2b']:5.1f}+-{100 * c['dist_ratio_to_muon_2b_se']:.1f}{'' if c['dist_ratio_resolved'] else '*'} | "
              f"{m2['gnorm_of_mean_root']:.4e} | {c['n_fail']}")
    print("  (* numerator or denominator within three noise floors, nine for the loss: an upper limit, value + 2 s.e.)")
    for conv in ("main", "debiased"):
        for metric in METRICS:
            for bmin in FIT_FROM:
                f = out["fits"].get(f"corrected/{metric}/{conv}/b>={bmin}", {})
                if "slope" in f:
                    bt = f.get("bootstrap", {}).get("slope_sd")
                    print(f"  exponent corrected {metric:5s} {conv:8s} b >= {bmin:2d}: {f['slope']:+.3f} +- {f['slope_se']:.3f}"
                          + (f" (bootstrap {bt:.3f})" if bt is not None else "") + f"  chi2 {f['chi2']:.1f}/{f['dof']}  "
                          f"n = {f['n']}" + (f"  left out: {f['left_out']}" if f["left_out"] else ""))
    for line in out["statement"]:
        print("  " + line)


def pct_tex(x, se, ok=True):
    """A fraction in percent with its s.e., or the upper limit value + 2 s.e. rounded upwards when ok is False: the
    formats of analyze.pct and analyze.pct_or_lim (the same strings down to 0.01 percent of s.e. and to limits of 1
    percent), with more decimals below, where analyze.py would print 0.00 or <0.1."""
    import analyze as AN
    if ok:
        return AN.pct(x, se) if 100 * se >= 0.0095 else f"{100 * x:.3f}\\pm{100 * se:.3f}"
    u = 100 * (x + 2 * se)
    assert np.isfinite(u) and u > 0, (x, se)
    if u >= 1.0:
        return AN.pct_or_lim(x, se, False)
    d = 2 if u >= 0.1 else 3 if u >= 0.01 else 4
    return f"<{np.ceil(10 ** d * u - 1e-9) / 10 ** d:.{d}f}"


def pm_tex(x, se, digits):
    """analyze.pm with at least `digits` decimals, and more when the s.e. would be printed as zero."""
    import analyze as AN
    while digits < 6 and se > 0 and float(f"{se:.{digits}f}") == 0.0:
        digits += 1
    return AN.pm(x, se, digits)


def macros(out, src):
    """LaTeX macros (math mode not included) with their provenance."""
    import analyze as AN                                                     # formatting functions of the report
    mac = {}
    rows = {row["b"]: row for row in out["summary"] if row["reps"] >= 2 and row["b"] >= FIT_FROM[0]}
    put = lambda name, tex, prov: mac.__setitem__(name, (tex, f"{src}: {prov}"))
    reps = {b: row["reps"] for b, row in rows.items()}
    npairs = out["meta"]["design"]["S_pairs"]
    if rows:
        put("XbigbBatchSizes", str(len(rows)), "number of batch sizes b >= 8 with at least two replications (summary[].b: "
            + ", ".join(map(str, sorted(rows))) + ")")
        put("XbigbBatchMax", str(max(rows)), "largest batch size b of the run (summary[].b)")
        put("XbigbRepsMin", str(min(reps.values())), "smallest number of replications per batch size b >= 8, old + new (summary[].reps)")
        put("XbigbRepsMax", str(max(reps.values())), "largest number of replications per batch size b >= 8, old + new (summary[].reps)")
        put("XbigbRepsTotal", str(sum(reps.values())), f"replications over the batch sizes b >= 8, old + new (sum of summary[].reps), each of {npairs} pairs")
        put("XbigbRepsNew", str(out["new_replications_done"]), f"new_replications_done: replications computed by this run ({npairs} pairs each)")
        put("XbigbMissingShards", str(out["n_missing_shards"]), f"n_missing_shards, of {out['shards']} shards")
        put("XbigbFailures", str(sum(row["corrected"]["n_fail"] for row in rows.values())),
            "sum over b >= 8 of summary[].corrected.n_fail: replications whose root finder (corrected field) reported a "
            f"failure, kept in the means as in tb_merge.merge_bzeros ({sum(reps.values())} replications)")
        put("XbigbRelSeMax", f"{max(100 * row['corrected']['gnorm_rel_se'] for row in rows.values()):.1f}",
            "largest relative jackknife s.e. (percent) over b >= 8 of the corrected zero's gradient norm (summary[].corrected.gnorm_rel_se)")
    names = {"gnorm": "Grad", "dist": "Dist", "gap": "Gap"}
    what = {"gnorm": "nuclear norm of the gradient", "dist": "distance to W_LS", "gap": "excess loss"}
    convs = (("main", "", "value at the mean root, points above three noise floors (nine for the loss)"),
             ("debiased", "Deb", out["conventions"]["debiased"] + "; every batch size with a positive value"))
    for metric in METRICS:
        nm = names[metric]
        for conv, cn, cdesc in convs:
            for bmin in FIT_FROM:
                w = WORD[bmin]
                key = f"corrected/{metric}/{conv}/b>={bmin}"
                f = out["fits"].get(key, {})
                if "slope" not in f or f["n"] < 3:
                    continue
                desc = (f"fits[{key}]: decay exponent p of the corrected zero's {what[metric]} ~ b^-p, weighted least squares of "
                        f"log(value) on log(b) (tb_merge.wls_slope) over b in {f['b']}"
                        + (f", left out (below the noise floors or not positive): {f['left_out']}" if f["left_out"] else "")
                        + f"; convention '{conv}' ({cdesc}); -slope +- slope_se (from the jackknife s.e. of the points); "
                        f"chi2 {f['chi2']:.1f} on {f['dof']} d.o.f. (p = {f['p_value']:.3f}"
                        + ("" if f["p_value"] > 0.01 else ": a single power law does NOT fit, see the macro ExpSeScaled")
                        + "); replications per b: " + ", ".join(str(reps[b]) for b in f["b"]))
                put(f"XbigbExp{nm}{cn}Ge{w}", pm_tex(-f["slope"], f["slope_se"], 2), desc)
                put(f"XbigbExpSeScaled{nm}{cn}Ge{w}", f"{f['slope_se_scaled']:.2f}",
                    f"fits[{key}].slope_se_scaled: s.e. of that exponent times sqrt(max(1, chi2 / d.o.f.)) (chi2 {f['chi2']:.1f} on {f['dof']})")
                put(f"XbigbChi{nm}{cn}Ge{w}", f"{f['chi2']:.1f}/{f['dof']}",
                    f"fits[{key}]: chi2 / degrees of freedom of that fit (p = {f['p_value']:.3f}), b in {f['b']}, convention '{conv}'")
                if "bootstrap" in f:
                    put(f"XbigbExpBootSe{nm}{cn}Ge{w}", f"{f['bootstrap']['slope_sd']:.2f}",
                        f"fits[{key}].bootstrap.slope_sd: s.d. of the exponent over {BOOT} resamplings of the replications "
                        "within each batch size (weights fixed, value recomputed at the resampled mean root)")
                if metric == "gnorm":
                    fx = f["fixed"]
                    rng_b = f"b in {f['b']}, gradient norm, convention '{conv}'"
                    put(f"XbigbZThreeHalves{cn}Ge{w}", f"{fx['minus_three_halves']['z']:+.1f}",
                        f"fits[{key}].fixed.minus_three_halves.z: (slope + 3/2) / slope_se (s.e. not scaled by chi2), {rng_b}")
                    put(f"XbigbZTwo{cn}Ge{w}", f"{fx['minus_two']['z']:+.1f}",
                        f"fits[{key}].fixed.minus_two.z: (slope + 2) / slope_se (s.e. not scaled by chi2), {rng_b}")
                    put(f"XbigbChiTwo{cn}Ge{w}", f"{fx['minus_two']['chi2']:.0f}/{fx['minus_two']['dof']}",
                        f"fits[{key}].fixed.minus_two: chi2 / d.o.f. with the exponent fixed at -2 (free prefactor), {rng_b}")
                    put(f"XbigbChiThreeHalves{cn}Ge{w}", f"{fx['minus_three_halves']['chi2']:.0f}/{fx['minus_three_halves']['dof']}",
                        f"fits[{key}].fixed.minus_three_halves: chi2 / d.o.f. with the exponent fixed at -3/2 (free prefactor), {rng_b}")
            f0 = out["fits"].get(f"corrected/{metric}/{conv}/b>={FIT_FROM[0]}", {})
            q = f0.get("quadratic")
            if q:
                put(f"XbigbDrift{nm}{cn}", pm_tex(q["exponent_change_per_octave"], q["exponent_change_per_octave_se"], 2),
                    f"fits[corrected/{metric}/{conv}/b>={FIT_FROM[0]}].quadratic: change of the local exponent (slope of log value in "
                    f"log b) per doubling of b, 2 ln2 times the quadratic coefficient, +- s.e. ({q['z']:+.1f} s.e.); b in {f0['b']}, "
                    f"convention '{conv}'")
            s = out["split"].get(f"corrected/{metric}/{conv}")
            if s:
                for part, pn in (("low", "Low"), ("high", "High")):
                    put(f"XbigbExp{nm}{cn}{pn}", pm_tex(-s[part]["slope"], s[part]["slope_se"], 2),
                        f"split[corrected/{metric}/{conv}].{part}: decay exponent of the corrected zero's {what[metric]} over b in "
                        f"{s[part]['b']} (convention '{conv}'); the two halves differ by {s['z']:+.1f} s.e.")
            for e in out["octave"].get(f"corrected/{metric}/{conv}", []):
                put(f"XbigbLocal{nm}{cn}{WORD[e['b0']]}", pm_tex(-e["exponent"], e["se"], 2),
                    f"octave[corrected/{metric}/{conv}]: decay exponent of the corrected zero's {what[metric]} between b = {e['b0']} and "
                    f"{e['b1']}, log ratio of the values (convention '{conv}': "
                    + ("values at the mean roots, points above the noise floors only" if conv == "main" else "debiased values")
                    + f"), s.e. hypot of the relative s.e. / ln 2 ({reps[e['b0']]} and {reps[e['b1']]} replications)")
        for bmin in FIT_FROM:
            key = f"muon_2b/{metric}/main/b>={bmin}"
            f = out["fits"].get(key, {})
            if "slope" in f and f["n"] >= 3:
                put(f"XbigbExpMuon{nm}Ge{WORD[bmin]}", pm_tex(-f["slope"], f["slope_se"], 3),
                    f"fits[{key}]: control, decay exponent of the {what[metric]} of the zero of Muon(2b) over b in {f['b']} "
                    f"(first order: {'2' if metric == 'gap' else '1'}); -slope +- slope_se; chi2 {f['chi2']:.1f} on {f['dof']} d.o.f.")
    for b, row in rows.items():
        c, m2 = row["corrected"], row["muon_2b"]
        for metric, nm in (("gnorm", "Grad"), ("gap", "Gap"), ("dist", "Dist")):
            r, s, ok = c[f"{metric}_ratio_to_muon_2b"], c[f"{metric}_ratio_to_muon_2b_se"], c[f"{metric}_ratio_resolved"]
            fl = "nine" if metric == "gap" else "three"
            put(f"XbigbKept{nm}{WORD[b]}", pct_tex(r, s, ok),
                f"summary[b={b}].corrected.{metric}_ratio_to_muon_2b: {what[metric]} at the mean corrected root / at the mean root "
                f"of Muon(2b), percent, {row['reps']} paired replications of {npairs} pairs ("
                + ("delta method on the two jackknife s.e., as analyze.py BzeroKept" if metric == "gnorm" else "paired jackknife, tb_merge")
                + f"); not debiased; numerator at {c[f'{metric}_over_floor']:.1f} noise floors; printed as an upper limit (value + 2 s.e. "
                f"= {100 * c[f'{metric}_ratio_upper_limit']:.3g}, rounded upwards) when the numerator or the denominator is below {fl} "
                f"floors (here: {'resolved' if ok else 'upper limit'})")
            v0, s0, den = c[VALUE_KEY[metric]], c[VALUE_KEY[metric] + "_jk_se"], m2[VALUE_KEY[metric]]
            v = c[DEB_KEY[metric]]
            sn = s0 if (metric == "gap" or not v > 0) else s0 * v0 / v       # s.e. of the debiased numerator, as in points()
            rd = v / den
            sd = float(np.hypot(sn / den, rd * m2[VALUE_KEY[metric] + "_jk_se"] / den))
            put(f"XbigbKept{nm}Deb{WORD[b]}", pct_tex(rd, sd),
                f"summary[b={b}].corrected.{DEB_KEY[metric]} / summary[b={b}].muon_2b.{VALUE_KEY[metric]}: DEBIASED {what[metric]} of the "
                f"corrected zero ({out['conventions']['debiased']}"
                + ("; it can be negative" if metric == "gap" else "; 0 when the square is not positive")
                + f") / value at the mean root of Muon(2b) (not debiased: it is at {m2[f'{metric}_over_floor']:.0f} noise floors), percent; "
                f"s.e. by the delta method from the jackknife s.e. of the numerator"
                + ("" if metric == "gap" else " (times value / debiased value)") + f" and of the denominator, taken as independent; "
                f"{row['reps']} replications of {npairs} pairs")
        put(f"XbigbCorr{WORD[b]}", AN.lim({"bias": c["gnorm_of_mean_root"], "bias_se": c["gnorm_of_mean_root_jk_se"],
                                          "bias_noise_floor": c["gnorm_floor"]}),
            f"summary[b={b}].corrected.gnorm_of_mean_root +- gnorm_of_mean_root_jk_se: nuclear norm of the gradient at the mean "
            f"corrected root, not debiased, {row['reps']} replications (noise floor {c['gnorm_floor']:.1e}; upper limit value + 2 s.e. "
            f"below three floors; debiased value {c['gnorm_debiased']:.2e})")
        gd = c["gnorm_debiased"]
        put(f"XbigbCorrDeb{WORD[b]}",
            AN.scipm(gd, c["gnorm_of_mean_root_jk_se"] * c["gnorm_of_mean_root"] / gd) if gd > 0
            else "<" + AN.sci_up(c["gnorm_of_mean_root"] + 2 * c["gnorm_of_mean_root_jk_se"]),
            f"summary[b={b}].corrected.gnorm_debiased: debiased nuclear norm of the gradient of the corrected zero, sqrt(max(g^2 - "
            f"s^2/R, 0)) as tb_merge.merge_bzeros (g: norm at the mean root; s^2: variance of the norm of one root; the nuclear norm "
            f"is treated as Euclidean: approximate), s.e. = jackknife s.e. of g times g / debiased value; R = {row['reps']} "
            f"replications; when the square is not positive: the upper limit g + 2 s.e.")
        put(f"XbigbFloors{WORD[b]}", f"{c['gnorm_over_floor']:.1f}",
            f"summary[b={b}].corrected.gnorm_over_floor: gradient norm at the mean corrected root in units of its noise floor (mean "
            f"nuclear norm of the mean root under random sign flips of the centred replications, tb_merge.chain_stats; {row['reps']} "
            f"replications); resolved above three")
        put(f"XbigbFrac{WORD[b]}", pct_tex(c["signed_fraction_of_muon_2b"], c["signed_fraction_of_muon_2b_se"]),
            f"summary[b={b}].corrected.signed_fraction_of_muon_2b: <G_c, G_2b>_F / |G_2b|_F^2 with G the gradient at the mean root "
            f"(corrected, Muon(2b)), percent; signed, linear in the corrected root: no positive floor (tb_merge.signed_along, paired "
            f"jackknife over {row['reps']} replications)")
        put(f"XbigbReps{WORD[b]}", str(row["reps"]), f"summary[b={b}].reps: replications old + new ({row['reps_old']} + {row['reps_new']})")
    return mac


# ----------------------------------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------------------------------
NCMP = 4 * (1 + 1 + 6 + 1 + 1)      # entries compared by same_result: four fields x (gnorm, dist, the 2 x 3 root, residual, success)


def same_result(a, b, keys=("gnorm", "dist", "W", "residual", "success")):
    """Number of differing entries between two outputs of a zero task, and the largest absolute difference."""
    nd, mx = 0, 0.0
    for k in KINDS:
        for q in keys:
            u, v = np.asarray(a[k][q], float), np.asarray(b[k][q], float)
            nd += int((u != v).sum()); mx = max(mx, float(np.abs(u - v).max()))
    return nd, mx


def _v2(which):
    task = (INST, 16, 0, S_FULL, SEED)
    return run_one(task) if which == "bigb" else TS.run_bzero(task)


def validate():
    from multiprocessing import get_context
    ok = True
    t0 = time.time()
    PB.set_instance(INST)
    print("V1  zero_task_blocks against phaseB_dynamics.zero_task (same seed; S not a multiple of the block)")
    for b, rep, S, block in ((1, 3, 5003, 512), (5, 0, 20011, 1000), (48, 2, 20011, 1 << 14)):
        ref = PB.zero_task((b, rep, S, SEED + 1000 * INST))
        got = zero_task_blocks((b, rep, S, SEED + 1000 * INST), block=block)
        nd, mx = same_result(ref, got)
        ok &= nd == 0
        print(f"    b={b:3d} rep={rep} S={S} block={block:6d} ({max(1, block // (2 * b))} pairs): {nd} differing entries of {NCMP}, "
              f"max |difference| {mx:.1e}  {'OK' if nd == 0 else 'DIFFERENT'}", flush=True)
    print("V2  replay of the task (4, 16, 0, 500000, 20261210) of the main phase Bzeros (five chunks of 100000 pairs there)")
    old, old_missing, _ = old_replications()
    assert (INST, 16, 0, S_FULL, SEED) in [t for sh in TS.plan_Bzeros() for t in sh]
    small = (INST, 16, 0, S_SMOKE, SEED)                                     # nothing of it is stored
    r1, r0 = run_one(small), TS.run_bzero(small)
    nd, mx = same_result(r0, r1)
    ok &= nd == 0
    print(f"    (a) run_one against tb_slurm.run_bzero in this process (kernel of this machine: {r1['blas']}; {S_SMOKE} pairs): "
          f"{nd} differing entries of {NCMP}, max |difference| {mx:.1e}  {'OK' if nd == 0 else 'DIFFERENT'}", flush=True)
    saved = os.environ.get("OPENBLAS_CORETYPE")
    os.environ["OPENBLAS_CORETYPE"] = STORED_KERNEL                          # read by OpenBLAS when numpy is loaded:
    try:                                                                     # two fresh interpreters
        with get_context("spawn").Pool(2) as pool:
            got, here = pool.map(_v2, ["bigb", "main"])
    finally:
        if saved is None:
            del os.environ["OPENBLAS_CORETYPE"]
        else:
            os.environ["OPENBLAS_CORETYPE"] = saved
    nd, mx = same_result(here, got)
    ok &= nd == 0
    print(f"    (b) full size, two fresh interpreters with OPENBLAS_CORETYPE={STORED_KERNEL} (kernel in use: {got['blas']}): run_one "
          f"against tb_slurm.run_bzero: {nd} differing entries of {NCMP}, max |difference| {mx:.1e}  {'OK' if nd == 0 else 'DIFFERENT'}  "
          f"({got['seconds']:.0f} s, peak {got['maxrss_mb']:.0f} MB)")
    stored = [r for r in old if (r["b"], r["rep"]) == (16, 0)]
    if not stored:
        ok = False
        print("    (c) the shard of the main phase is not on this machine: no comparison with the stored root")
    else:
        nd, mx = same_result(stored[0], got)
        g0, g1 = stored[0]["corrected"]["gnorm"], got["corrected"]["gnorm"]
        rel = max(abs(np.asarray(stored[0][k][q], float) - np.asarray(got[k][q], float)).max() / abs(np.asarray(stored[0][k][q], float)).max()
                  for k in KINDS for q in ("gnorm", "dist", "W"))
        forced = got["blas"] == STORED_KERNEL                                # False: the variable was not honoured here
        ok &= nd == 0 or (not forced and rel < 1e-9)
        print(f"    (c) that run_one against the stored shard: {nd} differing entries of {NCMP}, max |difference| {mx:.1e} (relative "
              f"{rel:.1e} on the roots and norms); corrected gnorm stored {g0!r}, replayed {g1!r}  "
              + ("OK, identical to the last bit" if nd == 0 else "DIFFERENT with the kernel of the stored shard" if forced
                 else f"OK to 1e-9 only: the kernel {STORED_KERNEL} could not be forced on this machine (see the docstring)"
                 if rel < 1e-9 else "DIFFERENT"), flush=True)
    print("V3  summary_row over the existing replications against phaseB_zeros.json (instance 4)")
    with open(os.path.join(XC.MAIN, "phaseB_zeros.json")) as fh:
        ref = json.load(fh)["instances"][str(INST)]["summary"]
    by = pooled_rows([], old)
    nkeys = nbad = 0; worst = 0.0
    for rrow in ref:
        b = rrow["b"]
        if b not in by:
            ok = False; print(f"    b={b}: no replication found"); continue
        row = summary_row(b, by[b])
        ok &= row["reps"] == rrow["reps"] == OLD[b] and [r["rep"] for r in by[b]] == list(range(OLD[b]))
        for k in list(KINDS) + ["gain_over_muon_2b"]:
            for q, v in rrow[k].items():
                nkeys += 1
                if row[k][q] != v:
                    nbad += 1; worst = max(worst, abs(row[k][q] - v) / max(abs(v), 1e-300))
    ok &= nbad == 0 and len(ref) == len(OLD)
    print(f"    {len(ref)} batch sizes (b = {', '.join(str(r['b']) for r in ref)}; {', '.join(str(r['reps']) for r in ref)} "
          f"replications), {nkeys} stored values: {nkeys - nbad} identical, {nbad} different"
          + (f" (largest relative difference {worst:.1e})" if nbad else "") + f"  {'OK' if nbad == 0 else 'DIFFERENT'}")
    rows = []
    for b in (8, 64):
        row = summary_row(b, by[b]); add_extras(row, by[b]); rows.append(row)
    bs, vals, ses, _ = points(rows, "corrected", "gnorm", "main_all", 8)
    e = local_exponents(bs, vals, ses)[0]
    f = fit_power(bs, vals, ses)
    with open(os.path.join(XC.MAIN, "report_numbers.json")) as fh:
        rep = json.load(fh)
    note = [rep[k]["tex"] for k in ("BzeroCorrExpLate", "BzeroCorrExpLateSe")]
    mine = [f"{-e['exponent']:.2f}", f"{e['se']:.2f}"]
    # analyze.py now pools the replications of this run into the Bzero macros (source "extra/bigb.json, ..."): the macro
    # is then no longer the statistic of the existing replications, and is compared only while its source is the main file.
    comparable = all(rep[k]["source"].startswith("phaseB_zeros.json") for k in ("BzeroCorrExpLate", "BzeroCorrExpLateSe"))
    same = abs(f["slope"] - e["exponent"]) < 1e-12 and abs(f["slope_se"] - e["se"]) < 1e-12
    good = same and mine == (note if comparable else list(OLD_TWO_POINT))
    ok &= good
    print(f"    exponent between b = 8 and 64 on the existing replications: local_exponents gives {mine[0]} +- {mine[1]} (unrounded "
          f"{-e['exponent']:.4f} +- {e['se']:.4f}; fit_power on the two points {-f['slope']:.4f} +- {f['slope_se']:.4f}); "
          + (f"report_numbers.json (BzeroCorrExpLate, BzeroCorrExpLateSe): {note[0]} +- {note[1]}" if comparable else
             f"former figure of the note {OLD_TWO_POINT[0]} +- {OLD_TWO_POINT[1]}; report_numbers.json now holds {note[0]} +- {note[1]}, "
             f"which pools the replications of this run and is not compared")
          + f"  {'OK' if good else 'DIFFERENT'}")
    print(f"validation {'PASSED' if ok else 'FAILED'} in {time.time() - t0:.0f} s")
    return ok


def plan():
    sh = tasks()
    ntask = sum(len(s) for s in sh)
    sec = sum(SEC[t[1]] for s in sh for t in s)
    longest = max(sum(SEC[t[1]] for t in s) for s in sh)
    rel = predicted_relse()
    print(f"{NAME}: {len(sh)} shards, {ntask} tasks (replications of {S_FULL} pairs), estimated {sec / 3600:.0f} core-hours; "
          f"longest shard {longest / 60:.1f} min of one core; peak memory {PEAK_MB:.0f} MB per process")
    print(f"durations: {MEASURED_NOTE}")
    print(f"cluster: {CLUSTER_NOTE}")
    print("   b   old   new  total  per shard  shards  s/task  core-h   predicted rel. s.e. of the corrected zero (target)")
    for b in sorted(NEW):
        print(f"  {b:3d}  {OLD.get(b, 0):4d}  {NEW[b]:4d}  {OLD.get(b, 0) + NEW[b]:5d}  {PER_SHARD[b]:9d}  {NEW[b] // PER_SHARD[b]:6d}  "
              f"{SEC[b]:6.0f}  {NEW[b] * SEC[b] / 3600:6.1f}   {rel[b]:5.1f} %  ({TARGET['le64' if b <= 64 else 'gt64']:.0f} %)")
    print(f"noise: {NOISE_NOTE}")
    return len(sh), ntask, sec / 3600


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--time", type=int, default=0, metavar="B", help="run one task at batch size B (nothing is written)")
    ap.add_argument("--S", type=int, default=S_FULL, help="with --time: pairs of the task")
    a = ap.parse_args()
    assert TS.SM or TS.plan_Bzeros()[0][0][3] == S_FULL
    if a.plan:
        plan()
    elif a.validate:
        sys.exit(0 if validate() else 1)
    elif a.finalize:
        finalize(smoke=a.smoke)
    elif a.time:
        r = run_one((INST, a.time, 10_000_000, a.S, SEED))                  # a replication index that no plan uses
        print(f"b = {a.time}, S = {a.S}: {r['seconds']:.1f} s, peak {r['maxrss_mb']:.0f} MB; "
              + "  ".join(f"{k}: {r[k]['gnorm']:.3e} (nfev {r[k]['nfev']}, {'ok' if r[k]['success'] else 'FAILED'}, "
                          f"residual {r[k]['residual']:.1e})" for k in KINDS))
    else:
        ap.print_help()
