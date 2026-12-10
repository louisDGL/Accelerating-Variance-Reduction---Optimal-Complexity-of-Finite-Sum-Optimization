"""Complementary run "momx" of the two-batch study (10 December 2026, evening): the momentum phase with 16 times
the chains.

Question. With momentum, is the bias of R1 and R2 really removed? In the note the pooled bias of R2 with momentum 0.9
at b = 8 is an upper limit in gradient norm ("< 8.1 %" of momentum Muon's at batch 2b, 1.8 noise floors) and in excess
loss ("< 1.1 %"), and a value that stands at 3.3 noise floors in distance (13.2 +- 2.4 %), with 1024 chains (256 for
Muon). A noise floor decreases as 1 / sqrt(chains): 16 times the chains divide it by four.

Design, fixed before any result. The runs are those of the main phase "Dmom" (tb_slurm.plan_Dmom, tb_slurm.run_mom,
phaseD_momentum.run_task, called unchanged): finite sum ls_problem(n=2000, seed=4), W in R^{2x3}, W_0 = 0, lengths
eta_t = 0.3 (1 + t/200)^(-3/4), T = 120000, tail average over (T/2, T], beta in (0.5, 0.9), b in (1, 2, 4, 8), one
momentum buffer per half-batch, methods mom_muon_b, mom_muon_2b, mom_R1, mom_R2; one task = 128 chains.
  Task indices: the main phase has j = 0..7 for R1 and R2 and j = 0, 1 for Muon(b) and Muon(2b). This run adds
  j = 8..127 for R1, R2 (120 tasks per cell) and j = 2..31 for the two Muons (30 tasks per cell): pooled with the main
  shards, 16384 chains for R1, R2 and 4096 for Muon(b), Muon(2b) in each of the 8 cells (beta, b). 2400 new tasks.
  Random streams. phaseD_momentum.run_task draws every minibatch of a task from ONE generator,
  default_rng(SeedSequence([seed, 4, method index, b])), as an array (chains, b or 2b) per step: the chains of a task
  are independent, and two tasks with different (seed, method, b) have different streams. The momentum beta is NOT in
  the tag: in the main phase the tasks (method, b, SEED + j) of beta = 0.5 and of beta = 0.9 use the same minibatches
  (no published statistic mixes the two betas, but the two rows are not independent replications of each other). So
  that no two tasks of this run share a stream, the new tasks use seed = SEED + j for beta = 0.9 and
  seed = SEED + 128 + j for beta = 0.5 (BETA_SEED_SHIFT; SEED = 20261210): seeds SEED + 2 .. SEED + 255, disjoint from
  the seeds SEED .. SEED + 7 of the main momentum tasks. No other stream of the study has the form
  [SEED + k, 4, m, b]: the runs of phase B use [SEED + j, 2, m, b], the zeros [SEED + 1000 inst, 1, b, rep], every
  other stream starts with SEED itself, with 20261209 or with a seed below 200 (checked by --validate, "streams").
  Replay tasks (kind "replay"): the 16 main tasks j = 0, b in (8, 1), both betas, all methods, run again through this
  module on the cluster. They reuse on purpose the stream of an existing task and enter no statistic.

Statistics (finalize). The body of tb_merge.merge_mom, with its functions (chain_stats, signed_along, dist_ratio,
gap_ratio), applied to three sets of tasks: "existing" (the main shards results/bias_law/two_batch/shards/Dmom/),
"new" (this run) and "all" (both). For each (beta, b, method), under the key "momx" of the row:
  floors      bias / bias_noise_floor (gradient norm), pooled_gap / pooled_gap_floor (excess loss),
              pooled_dist / sqrt(tail_var_trace / chains) (distance), and whether each is resolved with the rules of
              analyze.py (three floors; nine for the excess loss, a squared quantity);
  forms       the ratios to momentum Muon at batch 2b of the same set, printed by analyze.pct_or_lim: value +- s.e.
              when the numerator is resolved, otherwise the upper limit value + 2 s.e. (gradient norm: ratio of the
              pooled biases, delta method, as analyze.phase_d; loss and distance: the jackknife ratios of the merge);
              These pooled ratios are norms (or a squared norm) of noisy means and are NOT debiased: the rule of
              the floors is what protects them. The rule looks at the numerator only, so the floors of the
              denominator are stored too (muon_2b_*_floors, reference_resolved), and a count of floors within 10 %
              of its threshold is flagged (near_threshold);
  one run     mean over chains of the excess loss and of the distance of each chain's tail average, ratio to
              momentum Muon(2b), delta method (as analyze.phase_d); last iterate: ratios of the medians;
  debiased    (not in the main merge) unbiased estimates of the excess loss and of the squared distance of the
              EXPECTED tail average: q(mean) - tr(A Cov) / (2 chains) for q(d) = tr(d A d^T) / 2, that is
              pooled_gap - pooled_gap_floor and pooled_dist^2 - tail_var_trace / chains, with a delete-one jackknife
              s.e. (conservative, by up to sqrt(2) when there is no bias); signed, so printed as value +- s.e.
              without a floor rule.
Replication: "new" against "existing" for each cell: two-sample test (6 coordinates) of equal expectations of
the tail average, z-scores of the unbiased statistics (signed fraction, one-run means) and of the pooled ratios (these
carry a positive noise floor that is larger in the smaller set: stored, flagged).

Validation.
  replay of the statistics: the set "existing" through THIS code must give every value of every row of
    results/bias_law/two_batch/phaseD_momentum.json, and the printed forms must be the D* macros of
    report_numbers.json (in every finalize and in --validate). Exact on a machine of the kind that made the main
    merge (the development machine); on another kind W_LS and Sigma, which come out of BLAS, differ in their last
    bits and the values agree to about 1e-13 only: finalize says so;
  replay of the runs: the replay tasks through run_one must give the arrays "tail" and "last" of the main shards (in
    finalize, from the cluster; --validate runs some of them locally). Bit for bit on a machine of the same kind only:
    ls_problem builds Y with a BLAS product and polar2 sends ill-conditioned matrices to LAPACK, whose kernels
    depend on the processor, so the last bit of the instance differs between kinds of machines. The iteration
    amplifies such a difference while the steps are long (two BLAS kernels on one machine: iterates 0.2 apart after
    300 steps at b = 8) and forgets it once they are short (same minibatches: last iterates 5e-12 apart after 30000
    steps), so the tail averages over (T/2, T] agree to rounding: 1e-13 or better on the nine main tasks replayed on
    the development machine on 2026-12-10 (iterates of order 1). Criterion: largest difference below REPLAY_TOL;
  streams: tags of all tasks pairwise distinct, generator states distinct, disjoint from the main phases;
  known answers of the two additions (debiased estimate, two-sample test): identities with chain_stats and a
    simulation with known expectation (--validate).
  Every finalize ends its checks with one line, "no problem" or WARNING lines (replay not exact, replay tasks
  missing or beyond REPLAY_TOL, shards of the main phase missing, denominator not resolved); the same list is in
  the JSON (validation.problems) and its length is the macro XmomxProblems.

Usage (from the study directory):
    python3 extra/x_momx.py --plan                       shards, tasks, cost
    python3 extra/x_pool.py pool --names momx --workers W [--smoke]
    python3 extra/x_momx.py --finalize [--smoke]         (full size: 2 to 6 minutes on one core, 1.1 GB)
    python3 extra/x_momx.py --validate [--replays method:b:beta[:T],... | none] [--only-runs]
Outputs (results/bias_law/two_batch/extra/): momx_parts/ (one file per shard), momx.json, momx_macros.json;
with --smoke momx_parts_smoke/, momx_smoke.json, momx_smoke_macros.json (macro names XmomxSmoke...: analyze.py reads
every *_macros.json of the directory, so the smoke macros must not carry the names of the real ones).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import x_common as XC  # noqa: E402  (puts the study directory on the path)

import tb_slurm as TS  # noqa: E402
import tb_merge as TM  # noqa: E402

NAME = "momx"
PREFIX = "Xmomx"
METHODS = tuple(TS.D_NTASK)                                 # mom_muon_b, mom_muon_2b, mom_R1, mom_R2 (order of the merge)
N_ALL = {"mom_muon_b": 32, "mom_muon_2b": 32, "mom_R1": 128, "mom_R2": 128}     # tasks per cell, main phase included
CHAINS = 128                                                 # chains per task, as tb_slurm.plan_Dmom
BETA_SEED_SHIFT = {0.9: 0, 0.5: 128}                         # new tasks only: no stream shared by the two betas
REPLAY_B = (8, 1)
SMOKE_T, SMOKE_C = 300, 4                                    # sizes of the smoke of tb_slurm.plan_Dmom
BW = {0.5: "Half", 0.9: "Nine"}
MM = {"mom_muon_b": "Mb", "mom_muon_2b": "Mtwob", "mom_R1": "Rone", "mom_R2": "Rtwo"}

# Seconds of one task (T = 120000, 128 chains), one core. Measured 2026-12-10 on the four workstations of the main
# phase, all cores busy: mean "seconds" of the 16 (R1, R2) or 4 (Muon) main tasks of each (method, b), both betas
# (results/bias_law/two_batch/shards/Dmom/*.pkl; the largest task is at most 1.55 times the mean of its kind).
EST = {"mom_muon_b": {1: 12.3, 2: 20.0, 4: 18.6, 8: 27.2}, "mom_muon_2b": {1: 15.9, 2: 26.9, 4: 26.7, 8: 41.6},
       "mom_R1": {1: 26.6, 2: 33.9, 4: 42.0, 8: 56.5}, "mom_R2": {1: 33.0, 2: 44.3, 4: 52.0, 8: 61.7}}
# The same 16 kinds measured 2026-12-10 (19:10-19:26) on the development machine with --validate --only-runs --replays
# (beta = 0.9, 128 chains, 2 processes at nice 19, 4 to 6 other processes on the machine). Full size except the six
# kinds marked T/4, run with T = 30000 and multiplied by 4 (the cost is proportional to the number of steps: no
# set-up beyond the 1.5 s of imports). That machine (16 threads, intel_pstate powersave with
# energy_performance_preference "power") stayed at 1.2 GHz of its 3.8 GHz: 3.3 to 4.3 times the durations above.
# A cluster node in the same state costs as much: the slow scenario of --plan, and the reason for a short TARGET.
LOCAL = {"mom_muon_b": {1: 51.1, 2: 69.3, 4: 75.1, 8: 103.0},
         "mom_muon_2b": {1: 62.6, 2: 100.2, 4: 114.1, 8: 174.0},            # b = 8: T/4
         "mom_R1": {1: 92.6, 2: 117.1, 4: 136.8, 8: 204.4},                 # b = 8: T/4 (b = 4: 139.6 by T/4, 136.8 in full)
         "mom_R2": {1: 113.0, 2: 145.3, 4: 168.4, 8: 224.4}}                # b = 4, 8: T/4 (b = 2: 138.8 by T/4, 145.3 in full)
REPLAY_TOL = 1e-9                                            # iterates are of order 1: see "replay of the runs" above
NEAR = 0.1                                                   # relative distance to a threshold of floors that is flagged
# Estimated seconds per shard at the speed of EST: at most 2.5 minutes there, 10 on a node as slow as LOCAL (and 15
# if such a node is 1.5 times slower still). EST and TARGET define the shards: x_pool.load refuses a plan that has
# changed, so they must stay as they are once a shard of the full run exists.
TARGET = 150.0


# ----------------------------------------------------------------------------------------------------------------------
# plan
# ----------------------------------------------------------------------------------------------------------------------
def seed_of(kind, method, beta, j):
    """Seed given to phaseD_momentum.run_task. Tasks of the main phase (kinds "replay", and "old" in the smoke):
    SEED + j as tb_slurm.plan_Dmom. New tasks: SEED + j + BETA_SEED_SHIFT[beta]."""
    if kind == "new":
        assert TS.D_NTASK[method] <= j < N_ALL[method], (method, j)
        return TS.SEED + j + BETA_SEED_SHIFT[beta]
    assert 0 <= j < TS.D_NTASK[method], (method, j)
    return TS.SEED + j


def _task(kind, method, b, beta, j, smoke):
    T, C = (SMOKE_T, SMOKE_C) if smoke else (TS.D_T, CHAINS)
    return (kind, method, b, T, C, beta, j, seed_of(kind, method, beta, j))


def estimate(task, table=None):
    """Estimated seconds of a task (EST, or another table of durations, scaled by steps and chains)."""
    _, method, b, T, C = task[:5]
    return (table or EST)[method][b] * (T / TS.D_T) * (C / CHAINS)


def all_tasks(smoke=False):
    betas = TS.D_BETAS[::-1]                                 # 0.9 first
    bs = (8, 1) if smoke else TS.D_BATCHES[::-1]
    out = [_task("replay", m, b, beta, 0, smoke) for beta in betas for b in ((8,) if smoke else REPLAY_B)
           for m in METHODS]
    if smoke:                                                # the smoke plays the main shards itself (kind "old")
        out += [_task("old", m, b, beta, j, smoke) for j in (0, 1) for beta in betas for b in bs for m in METHODS]
        js = lambda m: (TS.D_NTASK[m], TS.D_NTASK[m] + 1)
    else:
        js = lambda m: range(TS.D_NTASK[m], N_ALL[m])
    for j in range(max(N_ALL.values())):
        out += [_task("new", m, b, beta, j, smoke) for beta in betas for b in bs for m in METHODS if j in js(m)]
    return out


def tasks(smoke=False):
    """The shards: a pure function of the constants above. Full size: tasks in the order (replay; then j, beta, b,
    method), cut when the estimated duration of a shard would exceed TARGET. Smoke: shards of 6 tasks."""
    tl = all_tasks(smoke)
    if smoke:
        return TS.cut(tl, 6)
    shards, cur, acc = [], [], 0.0
    for t in tl:
        e = estimate(t)
        if cur and (acc + e > TARGET or cur[-1][0] != t[0]):
            shards.append(cur); cur, acc = [], 0.0
        cur.append(t); acc += e
    if cur:
        shards.append(cur)
    return shards


def plan(smoke=False):
    sh = tasks(smoke)
    tl = [t for s in sh for t in s]
    est = [sum(estimate(t) for t in s) for s in sh]
    print(f"run {NAME}{' (smoke)' if smoke else ''}: {len(sh)} shards, {len(tl)} tasks "
          f"({sum(t[0] == 'new' for t in tl)} new, {sum(t[0] == 'replay' for t in tl)} replay"
          + (f", {sum(t[0] == 'old' for t in tl)} old" if smoke else "") + ")")
    if smoke:
        print(f"about {sum(est):.1f} s of computation in all, plus 1.5 s of imports per shard")
        return sh
    slow = [sum(estimate(t, LOCAL) for t in s) for s in sh]
    print(f"estimated cost {sum(est) / 3600:.1f} core-hours on nodes like the four workstations of the main phase "
          f"(durations measured there on 2026-12-10): shards of {min(est) / 60:.1f} to {max(est) / 60:.1f} minutes, mean "
          f"{np.mean(est) / 60:.1f}; tasks per shard {min(map(len, sh))} to {max(map(len, sh))}")
    print(f"slow scenario, every node like the development machine at 1.2 GHz (durations measured there on 2026-12-10): "
          f"{sum(slow) / 3600:.1f} core-hours, shards of {min(slow) / 60:.1f} to {max(slow) / 60:.1f} minutes, mean "
          f"{np.mean(slow) / 60:.1f}")
    for m in METHODS:
        n = {b: sum(1 for t in tl if t[1] == m and t[2] == b) for b in TS.D_BATCHES}
        print(f"  {m:12s} " + "  ".join(f"b={b}: {n[b]:4d} tasks x {EST[m][b]:4.1f} s" for b in TS.D_BATCHES)
              + f"   = {sum(n[b] * EST[m][b] for b in n) / 3600:5.2f} core-hours")
    r = [LOCAL[m][b] / EST[m][b] for m in METHODS for b in TS.D_BATCHES]
    print(f"  development machine / main phase, 16 kinds: {min(r):.2f} to {max(r):.2f} (mean {np.mean(r):.2f})")
    nb2 = sum(estimate(t) for t in tl if t[2] == 2) / sum(est)
    print(f"  first cut if the cost must go down: the new tasks at b = 2 ({100 * nb2:.0f} % of the cost; the text of the "
          f"note quotes b = 8 and b = 1), or stopping the pool: shards are taken in random order by each node and "
          f"finalize uses what exists")
    print("  memory: 0.1 GB per pool process (128 chains of 2 x 3; the arrays of a step are a few kB); "
          "--finalize: 1.1 GB (4000 sign flips x 16384 chains in tb_merge.chain_stats)")
    return sh


# ----------------------------------------------------------------------------------------------------------------------
# one task
# ----------------------------------------------------------------------------------------------------------------------
def check_instance(PD):
    """phaseD_momentum builds its instance at import (ls_problem() with its defaults) and has no setter: verified."""
    from tb_lib import ls_problem
    X, Y, W_ls, Sig = ls_problem(n=2000, seed=4)
    assert PD.N == 2000 and (PD.K, PD.D) == (2, 3)
    assert np.array_equal(PD.X, X) and np.array_equal(PD.Y, Y) and np.array_equal(PD.W_LS, W_ls), "not instance 4"
    assert PD.METHODS == METHODS, "the method index of the random stream has changed"


def run_one(task):
    kind, method, b, T, C, beta, j, seed = task
    import phaseD_momentum as PD
    check_instance(PD)
    assert seed == seed_of(kind, method, beta, j), task
    r = TS.run_mom((method, b, T, C, beta, seed))            # the runner of the main phase (adds r["seed"])
    r.update({"kind": kind, "j": j})
    return r


# ----------------------------------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------------------------------
def merged_rows(res):
    """The statistics of tb_merge.merge_mom on a list of task results (same order of rows, same order of chains:
    tasks sorted by seed). Returns the rows and the tail averages per (beta, b, method)."""
    import phaseD_momentum as PD
    rows = []; tails = {}
    for beta in sorted({r["beta"] for r in res}):
        for b in sorted({r["b"] for r in res}):
            for m in TS.D_NTASK:
                rb = sorted([r for r in res if (r["beta"], r["b"], r["method"]) == (beta, b, m)], key=lambda r: r["seed"])
                if not rb:
                    continue
                assert len({r["seed"] for r in rb}) == len(rb), (beta, b, m)
                assert len({r["T"] for r in rb}) == 1, f"beta={beta} b={b} {m}: runs of different lengths pooled"
                tail = np.concatenate([r["tail"] for r in rb]); last = np.concatenate([r["last"] for r in rb])
                st = TM.chain_stats(tail, last, PD.W_LS, PD.SIG)
                tails[(beta, b, m)] = tail
                st.update({"method": m, "b": b, "beta": beta, "T": rb[0]["T"],
                           "b_eff": b * (1 + beta + beta ** 2) / (1 - beta ** 2)})
                rows.append(st)
    for st in rows:                                          # ratios to momentum Muon at batch 2b
        key = (st["beta"], st["b"], "mom_muon_2b")
        if st["method"] != "mom_muon_2b" and key in tails:
            fr, fse = TM.signed_along(tails[(st["beta"], st["b"], st["method"])], tails[key], PD.W_LS, PD.SIG)
            st["signed_fraction_of_muon_2b"] = fr; st["signed_fraction_of_muon_2b_se"] = fse
            dr, dse = TM.dist_ratio(tails[(st["beta"], st["b"], st["method"])], tails[key], PD.W_LS)
            st["dist_ratio_to_muon_2b"] = dr; st["dist_ratio_to_muon_2b_se"] = dse
            gr, gse = TM.gap_ratio(tails[(st["beta"], st["b"], st["method"])], tails[key], PD.W_LS, PD.SIG)
            st["gap_ratio_to_muon_2b"] = gr; st["gap_ratio_to_muon_2b_se"] = gse
    return rows, tails


def debiased_quad(tail, W_ls, A):
    """Unbiased estimate of q(E[tail] - W_ls) for q(d) = tr(d A d^T) / 2 (A = Sigma: excess loss; A = 2 I: squared
    distance) from independent chains: q(mean) - tr(A Cov) / (2 C) = (C q(mean) - mean_c q(d_c)) / (C - 1), Cov the
    sample covariance; delete-one jackknife s.e. It can be negative."""
    d = tail - W_ls
    C = len(d)
    q = 0.5 * np.einsum("cij,jk,cik->c", d, A, d)
    s = d.sum(0)
    est = (C * TM.gap(s / C, A) - q.sum() / C) / (C - 1)
    si = (s[None] - d) / (C - 1)                             # means without chain i
    qi = 0.5 * np.einsum("cij,jk,cik->c", si, A, si)
    loo = ((C - 1) * qi - (q.sum() - q) / (C - 1)) / (C - 2)
    return float(est), float(np.sqrt((C - 1) / C * ((loo - loo.mean()) ** 2).sum()))


def two_sample(A, B):
    """Test of "the two independent sets of chains have the same expectation" (all p coordinates of the tail
    average): x = d^T (Cov_A / C_A + Cov_B / C_B)^(-1) d, a chi-square with p degrees of freedom for many chains. The
    p-value allows for the estimated covariance as Hotelling's test does with the SMALLER set, n chains:
    x (n - p) / ((n - 1) p) ~ F(p, n - p) (conservative; the same as the chi-square for the sizes of the full run)."""
    from scipy.stats import f as FD
    a, b_ = A.reshape(len(A), -1), B.reshape(len(B), -1)
    d = a.mean(0) - b_.mean(0)
    V = np.cov(a, rowvar=False) / len(a) + np.cov(b_, rowvar=False) / len(b_)
    x = float(d @ np.linalg.solve(V, d))
    n, p = min(len(a), len(b_)), d.size
    if n <= p:                                               # fewer chains than coordinates (tiny smoke cells): no test
        return x, None, int(p)
    return x, float(FD.sf(x * (n - p) / ((n - 1) * p), p, n - p)), int(p)


def _ratio(x, xs, y, ys):
    """x / y for independent estimates, delta method (the formula of analyze.phase_d)."""
    r = x / y
    return float(r), float(abs(r) * np.hypot(xs / x, ys / y))


def derive(rows, tails):
    """Adds to each row, under "momx": the numbers of noise floors, the resolved flags and the printed forms of
    analyze.py, the one-run and last-iterate ratios, the debiased estimates."""
    import analyze as AN
    import phaseD_momentum as PD
    by = {(r["beta"], r["b"], r["method"]): r for r in rows}
    I2 = 2.0 * np.eye(PD.D)
    deb = {k: (debiased_quad(t, PD.W_LS, PD.SIG), debiased_quad(t, PD.W_LS, I2)) for k, t in tails.items()}
    ident = 0.0
    for (beta, b, m), st in by.items():
        dfl = float(np.sqrt(st["tail_var_trace"] / st["chains"]))
        (g, gs), (d2, d2s) = deb[(beta, b, m)]
        ident = max(ident, abs(g - (st["pooled_gap"] - st["pooled_gap_floor"])) / st["pooled_gap"],
                    abs(d2 - (st["pooled_dist"] ** 2 - dfl ** 2)) / st["pooled_dist"] ** 2)
        x = {"grad_floors": st["bias"] / st["bias_noise_floor"], "grad_resolved": bool(AN.resolved(st)),
             "gap_floors": st["pooled_gap"] / st["pooled_gap_floor"], "gap_resolved": bool(AN.gap_resolved(st)),
             "dist_floor": dfl, "dist_floors": st["pooled_dist"] / dfl, "dist_resolved": bool(AN.dist_resolved(st)),
             "bias_form": AN.lim(st),
             "gap_debiased": g, "gap_debiased_se": gs, "distsq_debiased": d2, "distsq_debiased_se": d2s}
        # A count of floors within NEAR of its threshold: a few more chains could turn the value into a limit or back.
        x["near_threshold"] = [q for q, k in (("grad", 3.0), ("gap", 9.0), ("dist", 3.0))
                               if abs(x[q + "_floors"] / k - 1.0) < NEAR]
        m2 = by.get((beta, b, "mom_muon_2b"))
        if m2 is not None and m != "mom_muon_2b":
            # The rule of analyze.py looks at the numerator only: a ratio means something only if its denominator,
            # the bias of momentum Muon(2b), is itself resolved (it is, by far, in the main phase). Stored and checked.
            x.update({"muon_2b_grad_floors": m2["bias"] / m2["bias_noise_floor"],
                      "muon_2b_gap_floors": m2["pooled_gap"] / m2["pooled_gap_floor"],
                      "muon_2b_dist_floors": m2["pooled_dist"] / float(np.sqrt(m2["tail_var_trace"] / m2["chains"])),
                      "reference_resolved": bool(AN.resolved(m2) and AN.gap_resolved(m2) and AN.dist_resolved(m2))})
            kg, kgs = _ratio(st["bias"], st["bias_se"], m2["bias"], m2["bias_se"])
            rg, rgs = _ratio(st["tail_gap_mean"], st["tail_gap_se"], m2["tail_gap_mean"], m2["tail_gap_se"])
            rd, rds = _ratio(st["tail_dist_mean"], st["tail_dist_se"], m2["tail_dist_mean"], m2["tail_dist_se"])
            lg, lgs = _ratio(st["last_gap_median"], st["last_gap_median_se"], m2["last_gap_median"], m2["last_gap_median_se"])
            ld, lds = _ratio(st["last_dist_median"], st["last_dist_median_se"], m2["last_dist_median"], m2["last_dist_median_se"])
            (g2, g2s), (e2, e2s) = deb[(beta, b, "mom_muon_2b")]
            dg, dgs = _ratio(g, gs, g2, g2s)
            dd, dds = _ratio(d2, d2s, e2, e2s)
            x.update({
                "chains_muon_2b": m2["chains"],
                "grad_ratio": kg, "grad_ratio_se": kgs, "grad_form": AN.pct_or_lim(kg, kgs, x["grad_resolved"]),
                "gap_form": AN.pct_or_lim(st["gap_ratio_to_muon_2b"], st["gap_ratio_to_muon_2b_se"], x["gap_resolved"]),
                "dist_form": AN.pct_or_lim(st["dist_ratio_to_muon_2b"], st["dist_ratio_to_muon_2b_se"], x["dist_resolved"]),
                "frac_form": AN.pct(st["signed_fraction_of_muon_2b"], st["signed_fraction_of_muon_2b_se"]),
                "one_run_gap_ratio": rg, "one_run_gap_ratio_se": rgs, "one_run_dist_ratio": rd, "one_run_dist_ratio_se": rds,
                "one_run_gap_note_form": f"{100 * rg:.1f}" if 100 * rg < 9.95 else f"{100 * rg:.0f}",
                "one_run_dist_note_form": f"{rd:.2f}",
                "last_gap_median_ratio": lg, "last_gap_median_ratio_se": lgs,
                "last_dist_median_ratio": ld, "last_dist_median_ratio_se": lds,
                "gap_debiased_ratio": dg, "gap_debiased_ratio_se": dgs,
                "distsq_debiased_ratio": dd, "distsq_debiased_ratio_se": dds})
        st["momx"] = x
    return ident


def replication(sets, tails):
    """The set "new" against the set "existing", cell by cell."""
    if not sets.get("existing") or not sets.get("new"):
        return None
    old = {(r["beta"], r["b"], r["method"]): r for r in sets["existing"]}
    new = {(r["beta"], r["b"], r["method"]): r for r in sets["new"]}
    z = lambda a, sa, b, sb: float((b - a) / np.hypot(sa, sb))
    cells = []
    for k in sorted(set(old) & set(new)):
        o, n = old[k], new[k]
        x2, p, dof = two_sample(tails["existing"][k], tails["new"][k])
        c = {"beta": k[0], "b": k[1], "method": k[2], "chains_existing": o["chains"], "chains_new": n["chains"],
             "pooled_mean_chi2": x2, "dof": dof, "p": p,
             "z_unbiased": {"tail_dist_mean": z(o["tail_dist_mean"], o["tail_dist_se"], n["tail_dist_mean"], n["tail_dist_se"]),
                            "tail_gap_mean": z(o["tail_gap_mean"], o["tail_gap_se"], n["tail_gap_mean"], n["tail_gap_se"])},
             "z_pooled_ratios": {}}
        if "signed_fraction_of_muon_2b" in o and "signed_fraction_of_muon_2b" in n:
            c["z_unbiased"]["signed_fraction_of_muon_2b"] = z(
                o["signed_fraction_of_muon_2b"], o["signed_fraction_of_muon_2b_se"],
                n["signed_fraction_of_muon_2b"], n["signed_fraction_of_muon_2b_se"])
            for q in ("dist_ratio_to_muon_2b", "gap_ratio_to_muon_2b"):
                c["z_pooled_ratios"][q] = z(o[q], o[q + "_se"], n[q], n[q + "_se"])
            c["z_pooled_ratios"]["grad_ratio"] = z(o["momx"]["grad_ratio"], o["momx"]["grad_ratio_se"],
                                                   n["momx"]["grad_ratio"], n["momx"]["grad_ratio_se"])
            for q in ("gap_debiased_ratio", "distsq_debiased_ratio"):
                c["z_unbiased"][q] = z(o["momx"][q], o["momx"][q + "_se"], n["momx"][q], n["momx"][q + "_se"])
        cells.append(c)
    from scipy.stats import chi2 as CH
    summ = {}
    for beta in sorted({c["beta"] for c in cells}):          # cells of one beta have independent streams in both sets
        cb = [c for c in cells if c["beta"] == beta]
        ps = [c["p"] for c in cb if c["p"] is not None]
        if not ps:
            continue
        tot, dof = float(-2.0 * sum(np.log(max(q, 1e-300)) for q in ps)), 2 * len(ps)        # Fisher's combination
        zs = np.array([v for c in cb for v in c["z_unbiased"].values()])
        summ[str(beta)] = {"cells": len(ps), "fisher_chi2": tot, "dof": int(dof), "p": float(CH.sf(tot, dof)),
                           "min_p_cell": float(min(ps)), "z_unbiased_count": int(len(zs)),
                           "z_unbiased_max_abs": float(np.abs(zs).max()), "z_unbiased_above_2": int((np.abs(zs) > 2).sum()),
                           "z_unbiased_above_3": int((np.abs(zs) > 3).sum())}
    return {"cells": cells, "per_beta": summ,
            "note": ("z = (new - existing) / sqrt(se_new^2 + se_existing^2). z_unbiased: statistics without a noise "
                     "floor (one-run means are computed chain by chain, their z are not independent of each other). "
                     "z_pooled_ratios: ratios of norms at pooled means; they carry a positive noise floor that is "
                     "larger in the smaller set, so z < 0 is expected where the bias is below the floors. "
                     "per_beta: Fisher's combination -2 sum log p of the cells of one beta (independent streams); in "
                     "the existing set the two betas share their minibatches, so the two betas are not combined.")}


# ----------------------------------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------------------------------
def load_existing():
    """Task results of the main phase Dmom (all its shards), the missing shard indices, the number of shards."""
    assert not TS.SM, "TB_SMOKE is set: tb_slurm would read the smoke shards of the main phases"
    return TS.load("Dmom")


def compare_rows(rows, ref_rows):
    """Every value of every reference row (the format of phaseD_momentum.json) against the rows computed here."""
    mine = {(r["beta"], r["b"], r["method"]): r for r in rows}
    n = exact = 0; worst = (0.0, None); absent = []
    for ref in ref_rows:
        k = (ref["beta"], ref["b"], ref["method"])
        if k not in mine:
            absent.append(list(k)); continue
        for key, v in ref.items():
            a = np.asarray(mine[k].get(key, np.nan) if not isinstance(v, str) else 0.0, float)
            r_ = np.asarray(v if not isinstance(v, str) else 0.0, float)
            if isinstance(v, str):
                n += 1; exact += int(mine[k].get(key) == v); continue
            n += r_.size; exact += int((a == r_).sum()) if a.shape == r_.shape else 0
            rel = float(np.max(np.abs(a - r_) / np.maximum(np.abs(r_), 1e-300))) if a.shape == r_.shape else np.inf
            if rel > worst[0]:
                worst = (rel, f"beta={k[0]} b={k[1]} {k[2]}: {key}")
    return {"rows_reference": len(ref_rows), "rows_absent_here": absent, "values": int(n), "exactly_equal": int(exact),
            "max_relative_difference": worst[0], "worst": worst[1]}


def compare_forms(rows):
    """The printed forms of the set "existing" against the D* macros of report_numbers.json (written by analyze.py)."""
    import analyze as AN
    path = os.path.join(XC.MAIN, "report_numbers.json")
    if not os.path.exists(path):
        return {"skipped": "report_numbers.json not found"}
    with open(path) as fh:
        num = json.load(fh)
    n = same = 0; diff = []
    for r in rows:
        x, tag = r["momx"], f"{MM[r['method']]}{AN.WORD[r['b']]}"
        pairs = [(f"D{BW[r['beta']]}{tag}", x["bias_form"])]
        if r["method"] in ("mom_R1", "mom_R2") and "grad_form" in x:
            pairs += [(f"D{BW[r['beta']]}{q}{tag}", x[f]) for q, f in (
                ("Kept", "grad_form"), ("Gap", "gap_form"), ("Dist", "dist_form"), ("Frac", "frac_form"),
                ("TailGapRatio", "one_run_gap_note_form"), ("TailRatio", "one_run_dist_note_form"))]
            pairs.append((f"D{BW[r['beta']]}DistFloors{tag}", f"{x['dist_floors']:.1f}"))
        for name, mine in pairs:
            if name in num:
                n += 1; same += int(num[name]["tex"] == mine)
                if num[name]["tex"] != mine:
                    diff.append([name, num[name]["tex"], mine])
    return {"macros_compared": n, "identical": same, "different": diff}


def compare_replays(replays, reference):
    """The arrays of the replay tasks against those of the same tasks in the reference (the main shards)."""
    ref = {(r["method"], r["b"], r["beta"], r["seed"]): r for r in reference}
    out = []
    for r in replays:
        o = ref.get((r["method"], r["b"], r["beta"], r["seed"]))
        e = {"method": r["method"], "b": r["b"], "beta": r["beta"], "seed": r["seed"], "seconds": r["seconds"]}
        if o is None or o["T"] != r["T"] or o["tail"].shape != r["tail"].shape:
            e["reference"] = "absent"
        else:
            dt, dl = float(np.abs(o["tail"] - r["tail"]).max()), float(np.abs(o["last"] - r["last"]).max())
            e.update({"reference_seconds": o["seconds"],
                      "tail_identical": bool(np.array_equal(o["tail"], r["tail"])),
                      "last_identical": bool(np.array_equal(o["last"], r["last"])),
                      "max_abs_diff_tail": dt, "max_abs_diff_last": dl,
                      "same_up_to_rounding": bool(max(dt, dl) <= REPLAY_TOL),
                      "bias": r["bias"], "reference_bias": o["bias"], "reference_bias_se": o["bias_se"]})
        out.append(e)
    return out


def replay_summary(entries):
    cmp_ = [e for e in entries if "tail_identical" in e]
    return {"tasks": len(entries), "compared": len(cmp_),
            "bit_identical": sum(1 for e in cmp_ if e["tail_identical"] and e["last_identical"]),
            "same_up_to_rounding": sum(1 for e in cmp_ if e["same_up_to_rounding"]), "tolerance": REPLAY_TOL,
            "max_abs_diff": max([max(e["max_abs_diff_tail"], e["max_abs_diff_last"]) for e in cmp_], default=None)}


def stream_audit():
    """Tags of the random streams: the new tasks, the main momentum tasks, the runs of phase B (the only other
    streams of the study whose first element is SEED + j with j > 0)."""
    import phaseB_dynamics as PB
    tag = lambda t: (t[7], 4, METHODS.index(t[1]), t[2])     # the tag of phaseD_momentum.run_task; beta is not in it
    new = [t for t in all_tasks() if t[0] == "new"]
    new_tags = [tag(t) for t in new]
    main = [(TS.SEED + j, 4, METHODS.index(m), b) for m, n in TS.D_NTASK.items() for j in range(n) for b in TS.D_BATCHES]
    brun = [(TS.SEED + j, 2, PB.MID[m], b) for m, n in TS.B_NTASK.items() for j in range(n) for b in TS.B_RUN_BATCHES]
    every = new_tags + main + brun
    states = {tuple(np.random.SeedSequence(list(g)).generate_state(4)) for g in every}
    per_cell = {}
    for t in new:
        per_cell.setdefault((t[5], t[2], t[1]), []).append(t[7])
    return {"new_tasks": len(new), "new_tags_distinct": len(set(new_tags)), "main_momentum_tags": len(main),
            "main_momentum_tasks": len(main) * len(TS.D_BETAS),
            "new_and_main_momentum_common": len(set(new_tags) & set(main)), "phaseB_run_tags": len(brun),
            "tags_total": len(every), "tags_distinct": len(set(every)), "generator_states_distinct": len(states),
            "new_seed_range": [min(g[0] for g in new_tags) - TS.SEED, max(g[0] for g in new_tags) - TS.SEED],
            "new_tasks_per_cell": sorted({len(v) for v in per_cell.values()}),
            "ok": bool(len(set(new_tags)) == len(new) and not set(new_tags) & set(main)
                       and len(set(every)) == len(every) == len(states)),
            "note": ("each of the main momentum tags is used by two main tasks (beta = 0.5 and 0.9): the momentum is "
                     "not in the tag of phaseD_momentum.run_task; the new tasks have one tag each")}


def known_answers():
    """Simulations with a known answer for the two statistics that are not in the main merge."""
    import phaseD_momentum as PD
    rng = np.random.default_rng(np.random.SeedSequence([TS.SEED, 404, 1]))
    L = np.linalg.cholesky(np.diag([3.0, 1.0, 0.3, 2.0, 0.5, 0.1]) + 0.05) * 1e-3
    mu = np.array([[1.0, -2.0, 0.5], [0.3, 0.0, -1.0]]) * 1e-4
    C, reps = 256, 2000
    out = {}
    for name, shift in (("debiased", mu), ("debiased_no_bias", 0.0 * mu)):
        est = np.empty((reps, 2)); naive = np.empty(reps)
        for i in range(reps):
            tail = PD.W_LS + shift + (rng.standard_normal((C, 6)) @ L.T).reshape(C, 2, 3)
            est[i] = debiased_quad(tail, PD.W_LS, PD.SIG)
            naive[i] = TM.gap(tail.mean(0) - PD.W_LS, PD.SIG)
        truth = TM.gap(shift, PD.SIG)
        out[name] = {"truth": truth, "mean_estimate": float(est[:, 0].mean()),
                     "mean_estimate_se": float(est[:, 0].std(ddof=1) / np.sqrt(reps)),
                     "z": float((est[:, 0].mean() - truth) / (est[:, 0].std(ddof=1) / np.sqrt(reps))),
                     "mean_not_debiased": float(naive.mean()), "std_of_estimates": float(est[:, 0].std(ddof=1)),
                     "mean_jackknife_se": float(est[:, 1].mean()), "chains": C, "replications": reps}
    Ca, Cb, reps = 1024, 4096, 1000
    p = np.empty(reps)
    for i in range(reps):
        A = (rng.standard_normal((Ca, 6)) @ L.T).reshape(Ca, 2, 3)
        B = (rng.standard_normal((Cb, 6)) @ L.T).reshape(Cb, 2, 3)
        p[i] = two_sample(A, B)[1]
    out["two_sample"] = {"sizes": [Ca, Cb], "replications": reps, "rejected_at_5_percent": float((p < 0.05).mean()),
                         "binomial_se": float(np.sqrt(0.05 * 0.95 / reps)), "mean_p": float(p.mean())}
    t = out["two_sample"]
    # The jackknife s.e. of the debiased estimate is conservative: right for its linear part, twice the variance for
    # its quadratic part, the only part when there is no bias (ratio to the true standard deviation between 1 and
    # sqrt(2); 1.08 and 1.27 in the two simulations here).
    out["ok"] = bool(all(abs(out[k]["z"]) < 3 and 0.95 < out[k]["mean_jackknife_se"] / out[k]["std_of_estimates"] < 1.5
                         for k in ("debiased", "debiased_no_bias"))
                     and abs(t["rejected_at_5_percent"] - 0.05) < 3 * t["binomial_se"])
    return out


def validate(replays, only_runs=False):
    """--validate: replay of the statistics, of the printed forms and of some runs; streams; known answers."""
    ok = True
    t0 = time.time()
    old, miss, n = load_existing()
    print(f"main phase Dmom: {len(old)} task results, {len(miss)} of {n} shards missing")
    if only_runs:
        return validate_runs(replays, old)
    if old:
        rows, tails = merged_rows(old)
        ident = derive(rows, tails)
        with open(os.path.join(XC.MAIN, "phaseD_momentum.json")) as fh:
            ref = json.load(fh)["rows"]
        c = compare_rows(rows, ref)
        print(f"[statistics] phaseD_momentum.json: {c['rows_reference']} rows, {c['values']} values, {c['exactly_equal']} "
              f"exactly equal; largest relative difference {c['max_relative_difference']:.1e} ({c['worst']})")
        f = compare_forms(rows)
        print(f"[forms] report_numbers.json: {f.get('macros_compared', 0)} macros D* compared, {f.get('identical', 0)} "
              f"identical" + "".join(f"\n    {a}: note {b!r}, here {m!r}" for a, b, m in f.get("different", [])))
        print(f"[debiased] largest relative gap to pooled_gap - pooled_gap_floor and to pooled_dist^2 - "
              f"tail_var_trace / chains over the {len(rows)} rows: {ident:.1e}")
        ok &= c["values"] == c["exactly_equal"] and not c["rows_absent_here"] and not f.get("different") and ident < 1e-9
        print(f"    ({time.time() - t0:.0f} s)")
    s = stream_audit()
    print(f"[streams] {s['new_tasks']} new tasks, {s['new_tags_distinct']} distinct tags, seeds SEED+{s['new_seed_range'][0]}"
          f"..SEED+{s['new_seed_range'][1]}; {s['new_and_main_momentum_common']} in common with the {s['main_momentum_tags']} "
          f"tags of the {s['main_momentum_tasks']} main momentum tasks; with the {s['phaseB_run_tags']} tags of the runs "
          f"of phase B: {s['tags_total']} tags, {s['tags_distinct']} distinct, {s['generator_states_distinct']} distinct "
          f"generator states; tasks per cell {s['new_tasks_per_cell']}: {'ok' if s['ok'] else 'FAILED'}")
    ok &= s["ok"]
    k = known_answers()
    t = k["two_sample"]
    for name in ("debiased", "debiased_no_bias"):
        d = k[name]
        print(f"[known answers] {name.replace('_', ' ')}, excess loss: truth {d['truth']:.4e}, mean of {d['replications']} "
              f"estimates {d['mean_estimate']:.4e} +- {d['mean_estimate_se']:.1e} (z = {d['z']:+.2f}; not debiased: "
              f"{d['mean_not_debiased']:.4e}); jackknife s.e. {d['mean_jackknife_se']:.3e} for a standard deviation "
              f"{d['std_of_estimates']:.3e} (ratio {d['mean_jackknife_se'] / d['std_of_estimates']:.2f})")
    print(f"[known answers] two-sample test under the null, sizes {t['sizes']}: "
          f"{100 * t['rejected_at_5_percent']:.1f} % rejected at 5 % (+- {100 * t['binomial_se']:.1f}): "
          f"{'ok' if k['ok'] else 'FAILED'}")
    ok &= k["ok"]
    ok &= validate_runs(replays, old)
    print("VALIDATION " + ("PASSED" if ok else "FAILED"))
    return ok


def validate_runs(replays, old):
    """Main tasks j = 0 run again through run_one, compared with the arrays of the main shards."""
    ok = True
    for spec in replays:
        m, b, beta, T = (spec.split(":") + [str(TS.D_T)])[:4]
        task = _task("replay", m, int(b), float(beta), 0, False)
        task = task[:3] + (int(T),) + task[4:]               # a shorter run only times the kind (no reference)
        r = run_one(task)
        e = compare_replays([r], old)[0]
        if "tail_identical" not in e:
            print(f"[run] {m} b={b} beta={beta} T={T}: {r['seconds']:.1f} s here, {r['seconds'] * TS.D_T / int(T):.0f} s "
                  f"extrapolated to T = {TS.D_T} (cost proportional to the number of steps)", flush=True)
            continue
        print(f"[run] {m} b={b} beta={beta} seed={task[7]} through run_one: {r['seconds']:.1f} s here "
              f"({e['reference_seconds']:.1f} s in the main phase); bit for bit: tail {e['tail_identical']}, last "
              f"{e['last_identical']}; largest differences {e['max_abs_diff_tail']:.1e} (tail), "
              f"{e['max_abs_diff_last']:.1e} (last); pooled bias {e['bias']:.12e} here, {e['reference_bias']:.12e} in "
              f"the main shard (s.e. {e['reference_bias_se']:.1e}): "
              f"{'same up to rounding' if e['same_up_to_rounding'] else 'DIFFERENT'}", flush=True)
        ok &= e["same_up_to_rounding"]
    return ok


# ----------------------------------------------------------------------------------------------------------------------
# finalize
# ----------------------------------------------------------------------------------------------------------------------
def macros(out, smoke):
    """Macros of the set "all" (and of the set "new" for the pooled ratios), with their provenance."""
    import analyze as AN
    P = PREFIX + ("Smoke" if smoke else "")
    src = f"results/bias_law/two_batch/extra/{NAME}{'_smoke' if smoke else ''}.json"
    mac = {}
    by = {s: {(r["beta"], r["b"], r["method"]): r for r in out["sets"].get(s, [])} for s in ("existing", "new", "all")}
    rule = ("value +- s.e. when the numerator is above {k} noise floors, otherwise the upper limit value + 2 s.e. "
            "rounded upwards (analyze.pct_or_lim)")
    for (beta, b, m), r in by["all"].items():
        if m not in ("mom_R1", "mom_R2") or "grad_form" not in r["momx"]:
            continue
        x, tag = r["momx"], f"{BW[beta]}{{}}{MM[m]}{AN.WORD[b]}"
        where = f"{src}: sets.all, row beta={beta} b={b} method={m}"
        size = f"{r['chains']} chains, {x['chains_muon_2b']} for momentum Muon(2b)"
        raw = "a norm of a noisy mean, NOT debiased: positive even without bias, hence the rule"
        mac[P + tag.format("Kept")] = (x["grad_form"], f"{where}: momx.grad_form = bias / bias of mom_muon_2b, percent: "
                                       f"nuclear norm of grad F at the pooled tail average ({raw}) over that of "
                                       f"mom_muon_2b (delta method, independent chains; estimate {100 * x['grad_ratio']:.2f}, "
                                       f"s.e. {100 * x['grad_ratio_se']:.2f}); {rule.format(k='three')}; numerator at "
                                       f"{x['grad_floors']:.2f} floors, denominator at {x['muon_2b_grad_floors']:.1f}; {size}")
        mac[P + tag.format("Gap")] = (x["gap_form"], f"{where}: momx.gap_form = gap_ratio_to_muon_2b, excess loss at the "
                                      f"pooled tail average (a squared norm of a noisy mean, NOT debiased; the debiased "
                                      f"ratio is the macro {P + tag.format('GapDeb')}) / that of mom_muon_2b, percent "
                                      f"(jackknife over the chains of "
                                      f"both; estimate {100 * r['gap_ratio_to_muon_2b']:.3f}, s.e. "
                                      f"{100 * r['gap_ratio_to_muon_2b_se']:.3f}); {rule.format(k='nine')}; numerator at "
                                      f"{x['gap_floors']:.2f} floors, denominator at {x['muon_2b_gap_floors']:.1f}; {size}")
        mac[P + tag.format("Dist")] = (x["dist_form"], f"{where}: momx.dist_form = dist_ratio_to_muon_2b, distance to W_LS "
                                       f"of the pooled tail average ({raw}) / that of mom_muon_2b, percent (jackknife over "
                                       f"the chains of both; estimate {100 * r['dist_ratio_to_muon_2b']:.2f}, s.e. "
                                       f"{100 * r['dist_ratio_to_muon_2b_se']:.2f}); {rule.format(k='three')}; numerator at "
                                       f"{x['dist_floors']:.2f} floors, denominator at {x['muon_2b_dist_floors']:.1f}; {size}")
        for q, key, k, what in (
                ("KeptFloors", "grad", 3, "bias / bias_noise_floor (sign flips of tb_merge.chain_stats)"),
                ("GapFloors", "gap", 9, "pooled_gap / pooled_gap_floor, floor tr(Sigma Cov) / (2 chains)"),
                ("DistFloors", "dist", 3, "pooled_dist / sqrt(tail_var_trace / chains)")):
            v = x[key + "_floors"]
            mac[P + tag.format(q)] = (
                f"{v:.1f}", f"{where}: momx.{key}_floors = {what}, one decimal (value {v:.3f}); the ratio is printed as a "
                f"value above {k} and as an upper limit otherwise: here {'a value' if x[key + '_resolved'] else 'an upper limit'}"
                + (f" (within {100 * NEAR:.0f} % of the threshold)" if key in x["near_threshold"] else "")
                + f"; {r['chains']} chains")
        mac[P + tag.format("Bias")] = (x["bias_form"], f"{where}: momx.bias_form = analyze.lim(bias, bias_se, "
                                       f"bias_noise_floor), nuclear norm of grad F at the pooled tail average; "
                                       f"{r['chains']} chains")
        mac[P + tag.format("Frac")] = (x["frac_form"], f"{where}: signed_fraction_of_muon_2b +- its jackknife s.e., "
                                       f"percent (tb_merge.signed_along); {size}")
        mac[P + tag.format("TailGapRatio")] = (
            AN.pct(x["one_run_gap_ratio"], x["one_run_gap_ratio_se"]),
            f"{where}: momx.one_run_gap_ratio = tail_gap_mean / tail_gap_mean of mom_muon_2b, percent: excess loss of the "
            f"tail average of ONE run, mean over chains (delta method); {size}")
        mac[P + tag.format("TailRatio")] = (
            XC.pm(x["one_run_dist_ratio"], x["one_run_dist_ratio_se"]),
            f"{where}: momx.one_run_dist_ratio = tail_dist_mean / tail_dist_mean of mom_muon_2b: distance to W_LS of the "
            f"tail average of ONE run, mean over chains (delta method); {size}")
        mac[P + tag.format("GapDeb")] = (
            AN.pct(x["gap_debiased_ratio"], x["gap_debiased_ratio_se"]),
            f"{where}: momx.gap_debiased_ratio = (pooled_gap - pooled_gap_floor) / the same for mom_muon_2b, percent: "
            f"DEBIASED (unbiased) estimates of the excess loss at the expected tail average, signed (delete-one jackknife "
            f"s.e. of each, conservative by up to sqrt 2 without bias; delta method for the ratio); {size}")
        mac[P + tag.format("DistSqDeb")] = (
            AN.pct(x["distsq_debiased_ratio"], x["distsq_debiased_ratio_se"]),
            f"{where}: momx.distsq_debiased_ratio = (pooled_dist^2 - tail_var_trace / chains) / the same for mom_muon_2b, "
            f"percent: DEBIASED (unbiased) estimates of the SQUARED distance of the expected tail average, signed (a "
            f"squared quantity: compare its square root with a ratio of distances; same s.e. as the debiased loss); {size}")
        n_ = by["new"].get((beta, b, m))
        if n_ is not None and "grad_form" in n_["momx"]:
            xn = n_["momx"]
            wn = (f"{src}: sets.new (the tasks of this run only), row beta={beta} b={b} method={m}; {n_['chains']} chains, "
                  f"{xn['chains_muon_2b']} for momentum Muon(2b); same rule as the macro without New")
            for q, key, k in (("Kept", "grad", "three"), ("Gap", "gap", "nine"), ("Dist", "dist", "three")):
                mac[P + "New" + tag.format(q)] = (
                    xn[key + "_form"], f"{wn}: momx.{key}_form, not debiased (numerator at {xn[key + '_floors']:.2f} "
                    f"floors: printed as a value above {k} floors, as an upper limit otherwise; denominator at "
                    f"{xn['muon_2b_' + key + '_floors']:.1f} floors)")
    rep = out.get("replication")
    if rep:
        for c in rep["cells"]:
            if c["method"] in ("mom_R1", "mom_R2") and "signed_fraction_of_muon_2b" in c["z_unbiased"]:
                tag = f"{BW[c['beta']]}{{}}{MM[c['method']]}{AN.WORD[c['b']]}"
                where = (f"{src}: replication.cells, beta={c['beta']} b={c['b']} method={c['method']}; new "
                         f"({c['chains_new']} chains) against existing ({c['chains_existing']} chains)")
                mac[P + "Repl" + tag.format("FracZ")] = (
                    f"{c['z_unbiased']['signed_fraction_of_muon_2b']:+.1f}",
                    f"{where}: z_unbiased.signed_fraction_of_muon_2b = (new - existing) / sqrt(sum of squared s.e.)")
                if c["p"] is not None:
                    mac[P + "Repl" + tag.format("P")] = (
                        f"{c['p']:.2f}" if c["p"] >= 0.005 else XC.sci(c["p"]),
                        f"{where}: p of the two-sample test of equal expected tail averages (6 coordinates; statistic "
                        f"{c['pooled_mean_chi2']:.2f}, a chi-square with 6 d.o.f. for many chains)")
        for beta, s in rep["per_beta"].items():
            where = f"{src}: replication.per_beta.{beta}"
            mac[P + f"Repl{BW[float(beta)]}Chi"] = (f"{s['fisher_chi2']:.0f}", f"{where}.fisher_chi2 = -2 sum log p over "
                                                    f"the {s['cells']} cells (b, method), {s['dof']} d.o.f.")
            mac[P + f"Repl{BW[float(beta)]}Dof"] = (str(s["dof"]), f"{where}.dof")
            mac[P + f"Repl{BW[float(beta)]}P"] = (f"{s['p']:.2f}" if s["p"] >= 0.005 else XC.sci(s["p"]), f"{where}.p")
            mac[P + f"Repl{BW[float(beta)]}MaxZ"] = (
                f"{s['z_unbiased_max_abs']:.1f}", f"{where}.z_unbiased_max_abs: largest |z| of the {s['z_unbiased_count']} "
                f"comparisons without noise floor ({s['z_unbiased_above_2']} above 2, {s['z_unbiased_above_3']} above 3)")
    for s_, q in (("all", ""), ("new", "New")):
        for ms, name in ((("mom_R1", "mom_R2"), "Chains"), (("mom_muon_b", "mom_muon_2b"), "ChainsMuon")):
            vals = sorted({r["chains"] for k, r in by[s_].items() if k[2] in ms})
            if vals:
                mac[P + name + q] = ("/".join(map(str, vals)), f"{src}: sets.{s_}: chains of the rows {' and '.join(ms)} "
                                     f"(distinct values over the cells)")
    mac[P + "MissingShards"] = (str(len(out["missing_shards"])), f"{src}: missing_shards (of {out['shards']} shards)")
    mac[P + "Problems"] = (str(len(out["validation"]["problems"])),
                           f"{src}: length of validation.problems (replays of the statistics and of the runs, random "
                           f"streams, shards of the main phase, denominators of the ratios); 0 = every check passed")
    if by["all"]:
        mac[P + "T"] = (str(next(iter(by["all"].values()))["T"]), f"{src}: sets.all: T of the rows")
    return mac


def finalize(smoke=False):
    import x_pool as XP
    t0 = time.time()
    tl, results, missing, n = XP.load(NAME, smoke)
    tag = NAME + ("_smoke" if smoke else "")
    print(f"{tag}: {n - len(missing)} of {n} shards read, {len(results)} task results"
          + (f"; {len(missing)} SHARDS MISSING ({','.join(map(str, missing[:20]))}{'...' if len(missing) > 20 else ''}): "
             f"statistics on what exists" if missing else "; no shard missing"))
    new = [r for r in results if r["kind"] == "new"]
    replays = [r for r in results if r["kind"] == "replay"]
    if smoke:                                                # the smoke plays the main shards itself
        old, old_missing, old_n = [r for r in results if r["kind"] == "old"], [], 0
        old_src = "tasks of kind 'old' of the smoke (T = %d, %d chains per task)" % (SMOKE_T, SMOKE_C)
    else:
        old, old_missing, old_n = load_existing()
        old_src = "results/bias_law/two_batch/shards/Dmom (main phase)"
        if not old:
            print("  the shards of the main phase Dmom are not on this machine: sets 'existing' and 'all' reduced to 'new'")
    sets, tails, ident = {}, {}, {}
    for s, res in (("existing", old), ("new", new), ("all", old + new)):
        if res:
            sets[s], tails[s] = merged_rows(res)
            ident[s] = derive(sets[s], tails[s])
            print(f"  set {s:8s}: {len(res):5d} tasks, {len(sets[s])} rows, chains "
                  f"{sorted({r['chains'] for r in sets[s]})}  ({time.time() - t0:.0f} s)", flush=True)
    val = {"debiased_identity_max_relative": ident}
    problems = []                                            # what a reader must know before using the numbers
    if max(ident.values(), default=0.0) > 1e-9:
        problems.append(f"debiased estimates away from pooled_gap - pooled_gap_floor: {ident}")
    if "existing" in sets:
        if smoke:                                            # no reference at the size of the smoke: JSON round trip
            ref = json.loads(json.dumps([{k: v for k, v in r.items() if k != "momx"} for r in sets["existing"]]))
            val["replay_statistics"] = dict(compare_rows(sets["existing"], ref), reference="JSON round trip of the same rows")
        elif os.path.exists(os.path.join(XC.MAIN, "phaseD_momentum.json")):
            with open(os.path.join(XC.MAIN, "phaseD_momentum.json")) as fh:
                val["replay_statistics"] = dict(compare_rows(sets["existing"], json.load(fh)["rows"]),
                                                reference="results/bias_law/two_batch/phaseD_momentum.json")
            val["replay_forms"] = compare_forms(sets["existing"])
        else:
            problems.append("phaseD_momentum.json not found: the statistics of the set 'existing' are not replayed")
        if "replay_statistics" in val:
            c = val["replay_statistics"]
            print(f"  replay of the statistics ({c['reference']}): {c['values']} values, {c['exactly_equal']} exactly "
                  f"equal, largest relative difference {c['max_relative_difference']:.1e}")
            if c["values"] != c["exactly_equal"]:
                problems.append(
                    f"replay of the statistics NOT exact: {c['values'] - c['exactly_equal']} of {c['values']} values differ "
                    f"(largest relative difference {c['max_relative_difference']:.1e}, {c['worst']})"
                    + (f"; {len(old_missing)} shards of the main phase are missing" if old_missing else
                       "; differences near 1e-13 are expected on a machine of another kind than that of the main "
                       "merge (W_LS and Sigma come out of BLAS)" if c["max_relative_difference"] < 1e-9 else ""))
            if c["rows_absent_here"]:
                problems.append(f"replay of the statistics: {len(c['rows_absent_here'])} of the {c['rows_reference']} rows "
                                f"of the reference are absent from the set 'existing'")
        if "replay_forms" in val and "macros_compared" in val["replay_forms"]:
            f = val["replay_forms"]
            print(f"  replay of the printed forms (report_numbers.json): {f['macros_compared']} macros, {f['identical']} "
                  f"identical")
            if f["different"]:
                problems.append("printed forms that differ from the D* macros of report_numbers.json: "
                                + ", ".join(f"{a} ({b!r} there, {m!r} here)" for a, b, m in f["different"]))
    if replays:
        if smoke:                                            # reference: the runner of the main phase, in this process
            ref = [TS.run_mom((r["method"], r["b"], r["T"], r["chains"], r["beta"], r["seed"])) for r in replays]
        else:
            ref = old
        val["replay_runs"] = compare_replays(replays, ref)
        val["replay_runs_summary"] = q = replay_summary(val["replay_runs"])
        print(f"  replay of the runs: {q['tasks']} replay tasks, {q['compared']} compared with the "
              f"{'runner of the main phase in this process' if smoke else 'main shards'}: {q['bit_identical']} bit for bit, "
              f"{q['same_up_to_rounding']} within {REPLAY_TOL:.0e}; largest difference "
              + (f"{q['max_abs_diff']:.1e}" if q["compared"] else "none"))
        if q["same_up_to_rounding"] < q["compared"]:
            problems.append(f"replay of the runs: {q['compared'] - q['same_up_to_rounding']} of {q['compared']} replay "
                            f"tasks differ from the main shards by more than {REPLAY_TOL:.0e} (largest difference "
                            f"{q['max_abs_diff']:.1e}): see validation.replay_runs")
        if q["compared"] < q["tasks"]:
            problems.append(f"replay of the runs: {q['tasks'] - q['compared']} replay tasks have no reference")
    elif not smoke:
        problems.append("replay of the runs: no replay task has been read (their shards are missing)")
    val["streams"] = stream_audit()
    if not val["streams"]["ok"]:
        problems.append("random streams: tags not pairwise distinct (validation.streams)")
    if not smoke and old_missing:
        problems.append(f"{len(old_missing)} of {old_n} shards of the main phase Dmom are missing: the sets 'existing' "
                        f"and 'all' are not those of the note")
    notes = []
    for s in sets:
        for r in sets[s]:
            x, cell = r["momx"], f"set {s} beta={r['beta']} b={r['b']} {r['method']}"
            if x.get("reference_resolved") is False and not smoke:
                problems.append(f"{cell}: momentum Muon(2b), the denominator of the ratios, is not resolved (floors: "
                                f"gradient {x['muon_2b_grad_floors']:.1f}, loss {x['muon_2b_gap_floors']:.1f}, distance "
                                f"{x['muon_2b_dist_floors']:.1f})")
            if x["near_threshold"] and s == "all" and r["method"] in ("mom_R1", "mom_R2"):
                notes.append(f"{cell}: within {100 * NEAR:.0f} % of the threshold of floors in "
                             f"{', '.join(x['near_threshold'])} (" + ", ".join(
                                 f"{q} {x[q + '_floors']:.2f}" for q in x["near_threshold"]) + ")")
    val["problems"], val["near_threshold"] = problems, notes
    for p in problems:
        print(f"  WARNING: {p}")
    for p in notes:
        print(f"  note: {p}")
    if not problems:
        print("  checks of this finalize (replays, streams, denominators): no problem")
    done = {(r["kind"], r["beta"], r["b"], r["method"]) for r in results}
    out = {"meta": XC.meta(name=NAME, smoke=smoke, T=SMOKE_T if smoke else TS.D_T,
                           chains_per_task=SMOKE_C if smoke else CHAINS, betas=list(TS.D_BETAS),
                           batches=list(TS.D_BATCHES), methods=list(METHODS), tasks_per_cell_with_main=N_ALL,
                           tasks_per_cell_main=dict(TS.D_NTASK), seed=TS.SEED, beta_seed_shift_new_tasks=BETA_SEED_SHIFT,
                           stream="default_rng(SeedSequence([seed, 4, method index, b])), phaseD_momentum.run_task",
                           instance="ls_problem(n=2000, seed=4)", lengths="eta_t = 0.3 (1 + t/200)^(-3/4)",
                           tail="average over (T/2, T]", existing=old_src, noise_floor_flips=TM.FLIPS,
                           rule=("a pooled ratio is printed value +- s.e. when its numerator is above three noise "
                                 "floors (nine for the excess loss), otherwise as the upper limit value + 2 s.e.")),
           "shards": n, "missing_shards": missing, "tasks_done": len(results), "tasks_planned": len(all_tasks(smoke)),
           "kinds_done": {k: sum(1 for r in results if r["kind"] == k) for k in sorted({r["kind"] for r in results})},
           "cells_done": len(done), "main_phase_missing_shards": old_missing, "main_phase_shards": old_n,
           "core_seconds": float(sum(r["seconds"] for r in results)),
           "sets": sets, "validation": val}
    out["replication"] = replication(sets, tails)
    XC.dump(f"{tag}.json", out)
    mac = macros(out, smoke)
    XC.write_macros(tag, mac)
    print(f"written {tag}.json and {tag}_macros.json ({len(mac)} macros) in {time.time() - t0:.0f} s")
    return out


def table(out):
    """What the run answers, for the terminal: the pooled ratios of R1 and R2 in the three sets."""
    for s in ("existing", "new", "all"):
        for r in out["sets"].get(s, []):
            x = r["momx"]
            if "grad_form" in x:
                print(f"  {s:8s} beta={r['beta']} b={r['b']} {r['method']:7s} {r['chains']:5d} chains: gradient "
                      f"{x['grad_form']:>12s} % ({x['grad_floors']:4.1f} fl.)  loss {x['gap_form']:>12s} % "
                      f"({x['gap_floors']:5.1f} fl.)  distance {x['dist_form']:>12s} % ({x['dist_floors']:4.1f} fl.)  "
                      f"one run: loss {100 * x['one_run_gap_ratio']:.2f}+-{100 * x['one_run_gap_ratio_se']:.2f} %, "
                      f"distance {x['one_run_dist_ratio']:.3f}+-{x['one_run_dist_ratio_se']:.3f}")
    rep = out.get("replication")
    if rep:
        for beta, s in rep["per_beta"].items():
            print(f"  replication beta={beta}: Fisher chi2 {s['fisher_chi2']:.1f} for {s['dof']} d.o.f. (p = {s['p']:.3f}), smallest p of "
                  f"a cell {s['min_p_cell']:.3f}; unbiased statistics: largest |z| {s['z_unbiased_max_abs']:.2f}, "
                  f"{s['z_unbiased_above_2']} of {s['z_unbiased_count']} above 2")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--replays", default="mom_muon_b:1:0.9,mom_R1:1:0.9",
                    help="with --validate: main tasks j = 0 run again here, method:b:beta[:T] separated by commas, or none")
    ap.add_argument("--only-runs", action="store_true", help="with --validate: only the runs of --replays (timing)")
    a = ap.parse_args()
    if a.plan:
        plan(a.smoke)
    elif a.validate:
        sys.exit(0 if validate([] if a.replays == "none" else a.replays.split(","), a.only_runs) else 1)
    elif a.finalize:
        table(finalize(a.smoke))
    else:
        raise SystemExit(__doc__)
