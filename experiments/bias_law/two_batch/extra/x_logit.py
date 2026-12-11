"""Complementary run "logit" of the two-batch study (10 December 2026, evening): a non-quadratic objective.

Question. Every finite sum of the note is a least-squares problem ("the bias beyond these least-squares instances" is
listed as not established). Does the first-order cancellation of the corrected mean field sqrt2 Phi_2b - Phi_b survive
on a non-quadratic objective?

Design, fixed before any result of the full run (the pilots that set the sizes are described under "Sizes").
  Objective: ridge-regularized two-output logistic regression with a matrix parameter W in R^{2x3},
      F(W) = (1/n) sum_i sum_k [log(1 + exp(z_ik)) - y_ik z_ik] + (lam/2) |W|_F^2,   z_i = W x_i,   lam = 1e-3,
  per-sample gradient g_i(W) = (sigmoid(W x_i) - y_i) x_i^T + lam W (the ridge is inside every per-sample gradient).
  Inputs X: the n = 2000 rows of ls_problem(n=2000, seed=4) (the instance of the paper's Figure 3, intercept included).
  Labels, drawn once: y_ik ~ Bernoulli(sigmoid((W_true x_i)_k)), W_true = scale x a standard Gaussian 2x3 matrix; four
  instances: scale in (1, 3) x planted seed in (0, 1), named OneA, OneB, ThreeA, ThreeB (the Gaussian matrix depends
  on the planted seed only). Minimizer W_* by Newton's method (|grad F(W_*)|_* < 1e-13 asserted, about 1e-17 reached;
  Hessian positive definite, eigenvalues stored).
  Mean fields with replacement, Phi_b(W) = E polar(mean of b per-sample gradients at W): Muon(b), Muon(2b) (the mean
  of the two halves), corrected sqrt2 Phi_2b - Phi_b, weight 2 ("naive"). One replication (one task) fixes S index
  pairs (two halves of b indices each, drawn as phaseB_dynamics.zero_task draws them), which makes the sample-average
  fields deterministic functions of W, and looks for the zero of each field from W_* with the root finder and the
  settings of zero_task (scipy.optimize.root, "hybr", tol 1e-10, maxfev 400). The polar factor is tb_lib.polar2; with
  a ridge the gradient of one sample is not of rank one, so the rank-one shortcut is used without ridge only (replay).
  A point is kept as a zero when the norm of the field there is below 1e-8, or below 20/S for the fields that contain
  a batch of exactly two samples (b = 1 and 2), which are not continuous (see res_tol); each field has its own set of
  converged replications and a ratio to Muon(2b) uses the replications where both zeros were found.
  Sizes: S = 500000 pairs per replication (the main phase's); replications per batch size in REPS, set from pilots
  (6 replications of 50000 pairs on OneA and ThreeB, 10 December) so that the gradient norm of the corrected zero has
  a relative standard error of 3 to 7 % at b >= 8 if it stays near 10 % of Muon(2b)'s.
  Small batches are not expected to give zeros near W_*: the sign of sigmoid(z) - y is fixed by the label, so with
  one sample per batch the direction of the step carries almost no information on W. In the pilots the root finder
  found no zero of Muon's field at batch 1 and 2, and on ThreeB the zeros of Muon at batch 4 and 8 lie at a distance
  of 2.6 to 2.75 from W_* (|W_*|_F = 4.7). b = 1 (4 replications) and b = 2 (8) are computed to record this; b = 1 is
  outside every range and fit. The zeros reported are those that "hybr" reaches from W_*; uniqueness is not checked.
  A task stops after MAX_EVALS = 500 field evaluations (30 to 75 are usual for b >= 4, 140 to 430 when searches
  fail at b <= 2; the four searches of a task share this budget, in the order Muon(b), Muon(2b), corrected, weight 2):
  this bounds a one-task shard (b = 1, 2) at 13 minutes; shards of several tasks (b >= 4) rely on the 30 to 75
  evaluations observed (python3 extra/x_logit.py --plan gives both figures). The smoke plan uses the pair streams
  of the full plan with S = 5000 (S is not in the seed, as in the main phase); its results go to their own files and
  are never pooled.
  Seeds: np.random.SeedSequence([20261210, TAG, ...]) with TAG = crc32("logit"), a second entry that no main phase
  and no other complementary run uses (theirs are integers below 1000 and 1000003): planted matrix [.., 1, planted seed], labels [.., 2, planted seed, 1000 scale],
  pairs of a task [.., 3, loss, 1000 scale, planted seed, b, replication]. The replay tasks alone use the main
  phase's stream [20261210 + 1000 x 4, 1, b, replication], on purpose. The streams are the same on every machine;
  floating-point results may differ in the last bits between processors (vectorized exp and log of numpy), which
  moves a root by less than the tolerance of the root finder (and by up to about 20/S for the fields with jumps).

Statistics (per instance and b; the replications play the part of the chains of tb_merge).
  For each field: the mean root over the replications and, at the mean root, the nuclear norm of grad F, the excess
  loss F - F(W_*) and the distance |W - W_*|_F, with delete-one jackknife standard errors (the convention of
  tb_merge.merge_bzeros); their noise floors (sign flips of the centred roots for the gradient norm, tr(H Cov)/(2R)
  for the excess loss, sqrt(tr Cov / R) for the distance: the conventions of tb_merge.chain_stats, with the Hessian H
  at W_* in place of Sigma) and debiased values; the mean over replications of the metric of each root.
  Ratios corrected / Muon(2b), weight 2 / Muon(2b), Muon(b) / Muon(2b) in the three metrics: tb_merge.kept_ratio and
  dist_ratio, paired jackknife over the replications; signed fraction of the gradient of Muon(2b)'s zero. A ratio
  whose numerator is under three noise floors (nine for the excess loss) is reported as an upper limit, value + 2 s.e.
  b times the gradient norm of Muon's zero (first-order law: tends to a constant); exponent of the corrected zero in
  b (tb_merge.wls_slope on the resolved points, with its formal s.e. and the s.e. scaled by sqrt(chi2 / dof), and the
  two-point exponent of analyze.py between b = 8 and 64); the fields at W_* itself (no root finder).
  Ranges over the instances: a cell under its noise floors enters by its upper limit; the lower end of a range that
  contains such a cell is itself marked as a limit ("<"), since that cell may lie below every other one.
  Checks on the roots: a search cut by the evaluation budget is counted (evaluation_budget_hits) and reported as not
  found; a cell of at least 8 roots where one root lies more than 8 median distances from the median root (a
  replication that reached another zero) is flagged (root_outlier) in the JSON, in the output of finalize and in the
  provenance of its macros.

Validation (python3 extra/x_logit.py --validate; the full-size parts are also tasks of the plan, checked by finalize).
  (a) Replay. The same code with the squared loss (per-sample gradient (W x_i - y_i) x_i^T on the data of instance 4,
      no ridge) and the pairs of the main phase: (a1) against a direct call of phaseB_dynamics.zero_task: the fields
      of this code at its end points equal the residuals it records, and the roots of the continuous fields coincide;
      (a2) the 16 replications of b = 8 through run_one and the statistics of finalize against
      results/bias_law/two_batch/phaseB_zeros.json (every common key of instance 4, b = 8, and the macro
      tbBzeroKeptEight while analyze.py computes it from that file alone: since the evening of 10 December it pools
      the replications of the run bigb, 10.8 +- 0.2 instead of 11.1 +- 0.3, and is then shown, not compared); (a3) the generic statistics against tb_merge.chain_stats and signed_along on the same roots.
      The two codes sum the same fields in a different order, so agreement is to rounding, not bit for bit
      (10 December: 58 keys within 4.8e-12 relative, the two headline norms within 1e-13; roots within 2e-14).
      (a4, finalize only) the squared loss on independent pairs (this script's stream): within three standard errors.
  (b) Finite-difference check of the gradient and of the Hessian of F, and of the stable formula of the excess loss.
  (c) tb_lib.polar2 against an SVD on random and ill-conditioned 2 x 3 matrices.

Usage (from the study directory):
    python3 extra/x_logit.py --plan                       shards, tasks, estimated core-hours
    python3 extra/x_pool.py pool --names logit --workers W [--smoke]
    python3 extra/x_logit.py --finalize [--smoke]         statistics and macros from the finished shards
    python3 extra/x_logit.py --validate [--workers 2] [--max-new 6]
        the validation above; the 16 full-size replay tasks (40 s of one core each) are read from the shards when
        they exist, else computed --max-new at a time and kept in logit_validate_cache.pkl (three calls complete it)
Outputs: results/bias_law/two_batch/extra/logit_parts[_smoke]/ (one file per shard), logit.json, logit_macros.json
(logit_smoke.json, logit_smoke_macros.json with --smoke), logit_validate.json, logit_validate_cache.pkl.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import root
from scipy.special import expit

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import x_common as XC  # noqa: E402
import x_pool as XP  # noqa: E402

import tb_slurm as TS  # noqa: E402
import tb_merge as TM  # noqa: E402
from tb_lib import SQ2, ls_problem, polar2  # noqa: E402

NAME = "logit"
SEED = 20261210
TAG = 1466577514                         # zlib.crc32(b"logit"): second entry of every seed sequence of this run
LAM = 1e-3
N_ROWS, X_SEED = 2000, 4                 # inputs: ls_problem(n=2000, seed=4), the instance of the paper's Figure 3
INSTANCES = ((1.0, 0), (1.0, 1), (3.0, 0), (3.0, 1))          # (scale of W_true, planted seed)
INAME = {(1.0, 0): "OneA", (1.0, 1): "OneB", (3.0, 0): "ThreeA", (3.0, 1): "ThreeB"}
BATCHES = (1, 2, 4, 8, 16, 32, 64)
S_FULL = 500_000                         # pairs per replication (the main phase's size)
REPS = {1: 4, 2: 8, 4: 16, 8: 48, 16: 96, 32: 256, 64: 768}   # replications per batch size and instance
REPLAY_B, REPLAY_REPS = 8, 16            # squared loss, instance 4: the main phase's b = 8 (16 replications)
KINDS = ("muon_b", "muon_2b", "corrected", "naive")
LOSS_ID = {"logit": 0, "sq": 1}
DRAW_CHUNK = 100_000                     # as phaseB_dynamics.zero_task (the stream depends on it)
NNZ_CHUNK = 1 << 22                      # entries of one sparse block of the batch-mean operator (memory)
RES_TOL = 1e-8                           # a root is kept when the norm of the field at the root is below this,
JUMP_TOL = 20.0                          # or below JUMP_TOL / S for a field with jumps (see res_tol)
MAX_EVALS = 500                          # field evaluations of one task (bounds the duration; 30 to 60 are usual)
OUTLIER = 8.0                            # a cell of at least 8 roots is flagged when the distance of one root to the
#                                          median root is this many times the median distance (Gaussian roots with
#                                          standard deviations 1 to 0.05 over the six coordinates, 8 to 768 roots:
#                                          median 2.1 to 3.6, 99.9 % quantile 4.8 to 6.1; simulated at the review)
SEC_EVAL = {1: 1.05, 2: 1.05, 4: 1.07, 8: 1.10, 16: 1.15, 32: 1.4, 64: 1.8}   # s per field evaluation, S = 500000
WORD = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "Thirtytwo", 64: "Sixtyfour"}
# Seconds of one task on one core, S = 500000 (see MEASURED): the larger of the two instances measured.
EST_SEC = {1: 370.0, 2: 310.0, 4: 80.0, 8: 54.0, 16: 41.0, 32: 42.0, 64: 56.0}
EST_SEC_SQ = 40.0
MEASURED = ("measured 2026-12-10 on one core of a shared 16-core workstation under load (5 to 7), nice 19, one BLAS "
            "thread; full-size tasks (S = 500000) on ThreeB: b = 4: 80 s (73 field evaluations), 8: 54 s (50), 16: 41 s "
            "(35), 32: 42 s (30), 64: 56 s (29); on OneA: b = 8: 34 s, 16: 33 s, 64: 51 s; squared loss b = 8: 37 to 43 s; "
            "b = 1 and 2 at S = 100000, times 5 (the cost of an evaluation is proportional to S): b = 1: 74 s (360 "
            "evaluations, ThreeB) and 46 s (217, OneA) -> 370 and 230 s; b = 2: 61 s (304) and 28 s (137) -> 310 and "
            "140 s. One field evaluation at S = 500000: 0.9 to 1.1 s for b <= 16 (three calls of polar2 on 500000 "
            "matrices: 0.66 s), 1.4 s at b = 32, 1.8 s at b = 64. Peak memory of a process: 270 MB for b <= 16, 370 MB "
            "at b = 32, 620 MB at b = 64 (ru_maxrss). Review, same day and machine (load 5): b = 64 on ThreeB 55.5 s "
            "(29 evaluations, 0.62 GB); one evaluation 1.03 to 1.07 s at b = 1, 2, 4 and 1.15 s at b = 16; evaluations of "
            "a task at S = 20000 on the four instances: b = 1: 229 to 431 (three replications each), b = 2: 89 to 170, "
            "b = 4: 38 to 59, b = 8: 35 to 40 (OneB and ThreeA, two replications each)")
PEAK_MEMORY_GB = 0.62
SHARD_TARGET_S = 300.0


# ----------------------------------------------------------------------------------------------------------------------
# the finite sums
# ----------------------------------------------------------------------------------------------------------------------
class Problem:
    """A finite sum F(W) = (1/n) sum_i sum_k l(z_ik, y_ik) + (lam/2)|W|_F^2, z_i = W x_i, with l the logistic loss
    ("logit") or the squared loss ("sq"); W_star its minimizer. Metrics are functions of the deviation W - W_star."""

    def __init__(self, loss, X, Y, lam, W_star=None, label=""):
        self.loss, self.X, self.Y, self.lam, self.label = loss, X, Y, float(lam), label
        self.n, self.D = X.shape
        self.K = Y.shape[1]
        self.newton = None
        self.W_star = self._newton() if W_star is None else np.array(W_star, float)
        self.Z_star = self.X @ self.W_star.T                               # (n, K)
        self.P_star = expit(self.Z_star) if loss == "logit" else None
        self.R_star = self.resid(self.W_star)
        self.H = self.hess(self.W_star)
        self.H_eig = np.linalg.eigvalsh(self.H)
        self.grad_star_nuc = float(np.linalg.svd(self.grad(self.W_star), compute_uv=False).sum())

    # --- at one point
    def resid(self, W):
        """dl/dz at every sample: (n, K)."""
        Z = self.X @ W.T
        return (expit(Z) if self.loss == "logit" else Z) - self.Y

    def per_sample(self, W):
        """Data part r_i x_i^T of every per-sample gradient, flattened: (n, K D). The ridge lam W is added after
        the batch mean (it is the same for every sample)."""
        return (self.resid(W)[:, :, None] * self.X[:, None, :]).reshape(self.n, self.K * self.D)

    def F(self, W):
        Z = self.X @ W.T
        v = (np.logaddexp(0.0, Z) - self.Y * Z) if self.loss == "logit" else 0.5 * (Z - self.Y) ** 2
        return float(v.sum() / self.n + 0.5 * self.lam * (W * W).sum())

    def grad(self, W):
        return self.resid(W).T @ self.X / self.n + self.lam * W

    def hess(self, W):
        """Hessian in the coordinates vec(W) = W.reshape(-1) (row k, column d -> k D + d): block diagonal in k."""
        K, D = self.K, self.D
        H = np.zeros((K * D, K * D))
        if self.loss == "logit":
            P = expit(self.X @ W.T)
            Wt = P * (1.0 - P)
        else:
            Wt = np.ones((self.n, K))
        for k in range(K):
            H[k * D:(k + 1) * D, k * D:(k + 1) * D] = (self.X * Wt[:, k:k + 1]).T @ self.X / self.n
        return H + self.lam * np.eye(K * D)

    def _newton(self):
        """Newton's method from W = 0 (Armijo halving far from the minimizer), then full steps while the gradient
        norm decreases: the minimizer to machine precision."""
        K, D = self.K, self.D
        W = np.zeros((K, D))
        hist = []
        for it in range(200):
            g = self.grad(W)
            gn = float(np.linalg.norm(g))
            hist.append(gn)
            if gn < 1e-9:
                break
            step = np.linalg.solve(self.hess(W), g.reshape(-1)).reshape(K, D)
            t, F0, slope = 1.0, self.F(W), float((g * step).sum())
            while self.F(W - t * step) > F0 - 1e-4 * t * slope and t > 1e-8:
                t *= 0.5
            W = W - t * step
        best, gbest = W, float(np.linalg.norm(self.grad(W)))
        for it in range(20):                                               # polish
            Wn = best - np.linalg.solve(self.hess(best), self.grad(best).reshape(-1)).reshape(K, D)
            gn = float(np.linalg.norm(self.grad(Wn)))
            hist.append(gn)
            if gn >= gbest:
                break
            best, gbest = Wn, gn
        self.newton = {"iterations": len(hist), "grad_fro_history_tail": hist[-6:]}
        return best

    # --- metrics, vectorized over a stack of deviations (m, K, D)
    def grads(self, devs):
        devs = np.asarray(devs, float)
        out = np.empty_like(devs)
        Yt = self.Y.T[None]
        for i in range(0, len(devs), 500):
            W = self.W_star[None] + devs[i:i + 500]
            Z = W @ self.X.T                                               # (m, K, n)
            R = (expit(Z) if self.loss == "logit" else Z) - Yt
            out[i:i + 500] = R @ self.X / self.n + self.lam * W
        return out

    def gnucs(self, devs):
        """Nuclear norm of grad F(W_star + dev)."""
        return np.linalg.svd(self.grads(devs), compute_uv=False).sum(-1)

    def gaps(self, devs):
        """Excess loss F(W_star + dev) - F(W_star), without the cancellation of two values of F: with delta = dev x,
        logistic: l(z* + delta) - l(z*) = log1p(sigmoid(z*) expm1(delta)); squared: delta^2/2 + (z* - y) delta;
        ridge: lam <W_star, dev> + (lam/2)|dev|^2. Exact identities (the stationarity of W_star is not used)."""
        devs = np.asarray(devs, float)
        out = np.empty(len(devs))
        for i in range(0, len(devs), 500):
            d = devs[i:i + 500]
            dl = d @ self.X.T                                              # (m, K, n)
            if self.loss == "logit":
                v = np.log1p(self.P_star.T[None] * np.expm1(dl)) - self.Y.T[None] * dl
            else:
                v = 0.5 * dl * dl + self.R_star.T[None] * dl
            out[i:i + 500] = (v.sum((1, 2)) / self.n + self.lam * (self.W_star[None] * d).sum((1, 2))
                              + 0.5 * self.lam * (d * d).sum((1, 2)))
        return out

    def describe(self):
        d = {"loss": self.loss, "label": self.label, "n": self.n, "K": self.K, "D": self.D, "lam": self.lam,
             "W_star": self.W_star, "F_star": self.F(self.W_star), "grad_star_nuc": self.grad_star_nuc,
             "hessian_eigenvalues": self.H_eig, "newton": self.newton}
        if self.loss == "logit":
            d["label_means"] = self.Y.mean(0)
            d["max_abs_logit_at_W_star"] = float(np.abs(self.Z_star).max())
            d["mean_p_times_one_minus_p"] = float((self.P_star * (1.0 - self.P_star)).mean())
        return d


_PROBLEMS = {}


def planted(scale, pseed):
    """W_true and the labels of a logistic instance (drawn once: a pure function of the constants)."""
    X = ls_problem(n=N_ROWS, seed=X_SEED)[0]
    rw = np.random.default_rng(np.random.SeedSequence([SEED, TAG, 1, int(pseed)]))
    W_true = float(scale) * rw.standard_normal((2, X.shape[1]))
    ry = np.random.default_rng(np.random.SeedSequence([SEED, TAG, 2, int(pseed), int(round(1000 * scale))]))
    Y = (ry.random((X.shape[0], 2)) < expit(X @ W_true.T)).astype(float)
    return X, Y, W_true


def problem(loss, scale, pseed):
    """The finite sum of a task (cached per process; nothing else of the module's state is used by run_one).
    "logit": planted instance (scale, planted seed); "sq": the least-squares sum ls_problem(n=2000, seed=pseed) of the
    main phase, no ridge, W_star = its W_LS (the starting point of zero_task)."""
    key = (loss, float(scale), int(pseed))
    if key not in _PROBLEMS:
        if loss == "logit":
            X, Y, W_true = planted(scale, pseed)
            p = Problem("logit", X, Y, LAM, label=f"logistic, scale {scale:g}, planted seed {pseed}")
            p.W_true = W_true
            assert p.grad_star_nuc < 1e-13, p.grad_star_nuc
            assert p.H_eig[0] > 0.0, p.H_eig
        elif loss == "sq":
            X, Y, W_ls, Sig = ls_problem(n=N_ROWS, seed=int(pseed))
            p = Problem("sq", X, Y, 0.0, W_star=W_ls, label=f"least squares, ls_problem(n={N_ROWS}, seed={pseed})")
            p.SIG = Sig
        else:
            raise ValueError(loss)
        _PROBLEMS[key] = p
    return _PROBLEMS[key]


# ----------------------------------------------------------------------------------------------------------------------
# zeros of the sample-average mean fields (one task = one replication)
# ----------------------------------------------------------------------------------------------------------------------
def seed_sequence(loss, scale, pseed, b, rep, stream):
    if stream == "main":                 # the pairs of tb_slurm.run_bzero -> phaseB_dynamics.zero_task (replay)
        assert loss == "sq"
        return [TS.SEED + 1000 * int(pseed), 1, int(b), int(rep)]
    assert stream == "own"
    return [SEED, TAG, 3, LOSS_ID[loss], int(round(1000 * scale)), int(pseed), int(b), int(rep)]


def draw_pairs(seq, n, b, S):
    """S pairs of half-batches, with replacement: (S, 2b) indices, the first b columns are the first half. Drawn as
    phaseB_dynamics.zero_task draws them (chunks of 100000 pairs)."""
    rng = np.random.default_rng(np.random.SeedSequence(seq))
    idx = np.empty((S, 2 * b), dtype=np.int32)
    for s0 in range(0, S, DRAW_CHUNK):
        m = min(DRAW_CHUNK, S - s0)
        idx[s0:s0 + m] = rng.integers(0, n, (m, 2 * b))
    return idx


class EvalBudget(Exception):
    """A task has used MAX_EVALS field evaluations: the zeros not yet found are recorded as not found."""


def make_fields(prob, idx, b):
    """w -> (Phi_b, Phi_2b), the sample averages over the S fixed pairs (Phi_b over the 2S half-batches). The batch
    means are products of a sparse 0-1/b matrix (one row per half-batch, repeated indices allowed) with the n x (K D)
    table of per-sample gradients, by blocks: memory is the index array plus one block."""
    S, K, D, n = idx.shape[0], prob.K, prob.D, prob.n
    one = (b == 1 and prob.lam == 0.0)                   # rank-one half-batch gradients: without ridge only
    m = max(1, min(S, NNZ_CHUNK // (2 * b)))             # pairs per block
    data = np.full(2 * m * b, 1.0 / b)
    indptr = np.arange(0, 2 * m * b + 1, b, dtype=np.int32)
    flat = idx.reshape(-1)
    blocks = []
    for s0 in range(0, S, m):
        mm = min(m, S - s0)
        blocks.append((mm, sp.csr_matrix((data[:2 * mm * b], flat[2 * b * s0:2 * b * (s0 + mm)], indptr[:2 * mm + 1]),
                                         shape=(2 * mm, n), copy=False)))
    cache = {}

    def fields(w):
        key = w.tobytes()
        if key not in cache:
            if len(cache) >= MAX_EVALS:
                raise EvalBudget()
            W = w.reshape(K, D)
            T = prob.per_sample(W)
            ridge = prob.lam * W
            Pb = np.zeros((K, D)); Pm = np.zeros((K, D))
            for mm, C in blocks:
                G = (C @ T).reshape(mm, 2, K, D)
                if prob.lam != 0.0:
                    G += ridge
                G1, G2 = G[:, 0], G[:, 1]
                Pb += polar2(G1, one).sum(0) + polar2(G2, one).sum(0)
                Pm += polar2(0.5 * (G1 + G2)).sum(0)
            cache[key] = (Pb / (2.0 * S), Pm / S)        # the cache is never cleared: a few hundred 2 x 3 arrays
        return cache[key]

    return fields, cache


def task_fields(task):
    """The finite sum of a task, its sample-average fields w -> (Phi_b, Phi_2b), their cache, and the four fields."""
    loss, scale, pseed, b, rep, S, stream = task
    prob = problem(loss, scale, pseed)
    idx = draw_pairs(seed_sequence(loss, scale, pseed, b, rep, stream), prob.n, b, S)
    fields, cache = make_fields(prob, idx, b)
    kinds = {"muon_b": lambda w: fields(w)[0], "muon_2b": lambda w: fields(w)[1],
             "corrected": lambda w: SQ2 * fields(w)[1] - fields(w)[0],
             "naive": lambda w: 2.0 * fields(w)[1] - fields(w)[0]}
    return prob, fields, cache, kinds


def run_one(task):
    """One replication: the zeros of the four sample-average fields. task = (loss, scale, pseed, b, rep, S, stream);
    loss "logit" (scale, planted seed) or "sq" (scale 0, pseed = seed of ls_problem); stream "own" or "main"."""
    loss, scale, pseed, b, rep, S, stream = task
    t0 = time.time()
    prob, fields, cache, kinds = task_fields(task)
    K, D = prob.K, prob.D
    w0 = prob.W_star.reshape(-1).copy()
    phi_b, phi_2b = fields(w0)
    out = {"task": tuple(task), "loss": loss, "scale": float(scale), "pseed": int(pseed), "b": int(b), "rep": int(rep),
           "S": int(S), "stream": stream, "W_star": prob.W_star.copy(),
           "phi_b_at_W_star": phi_b.copy(), "phi_2b_at_W_star": phi_2b.copy()}
    for name, fld in kinds.items():      # the root finder and the settings of phaseB_dynamics.zero_task
        # a fresh array at every call: MINPACK keeps the buffer returned by the first call as its work array and
        # overwrites it, which would corrupt a cached field (zero_task is safe: its cache is cleared at every point)
        n0 = len(cache)
        try:
            sol = root(lambda w: np.array(fld(w), dtype=float).reshape(-1), w0.copy(), method="hybr", tol=1e-10,
                       options={"maxfev": 400})
            Wz, resid, success, nfev = sol.x.reshape(K, D), float(np.linalg.norm(fld(sol.x))), bool(sol.success), int(sol.nfev)
        except EvalBudget:               # not observed in the pilots; the zero is recorded as not found
            Wz, resid, success, nfev = prob.W_star.copy(), float("inf"), False, len(cache) - n0
        dev = (Wz - prob.W_star)[None]
        out[name] = {"W": Wz.copy(), "residual": resid, "success": success, "nfev": nfev,
                     "gnorm": float(prob.gnucs(dev)[0]), "gap": float(prob.gaps(dev)[0]), "dist": float(np.linalg.norm(dev))}
    out["field_evaluations"] = len(cache)
    out["seconds"] = time.time() - t0
    return out


# ----------------------------------------------------------------------------------------------------------------------
# plan
# ----------------------------------------------------------------------------------------------------------------------
def _cut(tasks, per):
    return [tasks[i:i + per] for i in range(0, len(tasks), per)]


def tasks(smoke=False):
    """The shards: tasks of one batch size, replications and instances interleaved, about SHARD_TARGET_S seconds."""
    if smoke:
        S, reps = 5_000, 3
        shards = []
        for b in (1, 2, 4, 8, 16, 64):
            shards += _cut([("logit", sc, ps, b, rep, S, "own") for rep in range(reps)
                            for (sc, ps) in (INSTANCES[0], INSTANCES[3])], 6)
        shards += _cut([("sq", 0.0, X_SEED, REPLAY_B, rep, S, "main") for rep in range(reps)], 3)
        shards += _cut([("sq", 0.0, X_SEED, REPLAY_B, rep, S, "own") for rep in range(reps)], 3)
        return shards
    shards = []
    sq = [("sq", 0.0, X_SEED, REPLAY_B, rep, S_FULL, stream) for stream in ("main", "own") for rep in range(REPLAY_REPS)]
    shards += _cut(sq, max(1, int(SHARD_TARGET_S // EST_SEC_SQ)))
    for b in BATCHES:
        tb = [("logit", sc, ps, b, rep, S_FULL, "own") for rep in range(REPS[b]) for (sc, ps) in INSTANCES]
        shards += _cut(tb, max(1, int(SHARD_TARGET_S // EST_SEC[b])))
    return shards


def plan_summary():
    sh = tasks()
    est = lambda t: EST_SEC_SQ if t[0] == "sq" else EST_SEC[t[3]]
    secs = [sum(est(t) for t in s) for s in sh]
    # A task is cut after MAX_EVALS field evaluations. One-task shards (b = 1 and 2, where searches fail and use 140 to
    # 430 evaluations): a hard bound, here with 1.6 s per evaluation (the slowest measured, heaviest load). Shards of
    # several tasks (b >= 4; 29 to 75 evaluations per task observed, a failing search adds 85 to 165): no bound under
    # 15 minutes follows from the cap alone; `realistic` charges every task its estimate and two tasks of the shard
    # one failing search of 165 evaluations each (a shard holds at most two tasks of one instance).
    one = max(MAX_EVALS * 1.6 * len(s) for s in sh if len(s) == 1 and s[0][0] == "logit")
    cap = max(MAX_EVALS * SEC_EVAL.get(s[0][3], 1.1) * len(s) for s in sh)
    realistic = max(sum(est(t) for t in s) + 2 * 165 * SEC_EVAL.get(s[0][3], 1.1) for s in sh if len(s) > 1)
    return {"shards": len(sh), "tasks": sum(len(s) for s in sh), "core_hours": sum(secs) / 3600.0,
            "longest_shard_minutes": max(secs) / 60.0, "median_shard_minutes": float(np.median(secs)) / 60.0,
            "bound_shard_minutes": max(one, max(secs)) / 60.0, "cap_bound_any_shard_minutes": cap / 60.0,
            "realistic_worst_multi_task_shard_minutes": realistic / 60.0, "peak_memory_gb": PEAK_MEMORY_GB}


# ----------------------------------------------------------------------------------------------------------------------
# statistics (conventions of tb_merge.merge_bzeros and tb_merge.chain_stats, for a generic objective)
# ----------------------------------------------------------------------------------------------------------------------
def _jk(loo):
    R = len(loo)
    return float(np.sqrt((R - 1) / R * ((loo - loo.mean()) ** 2).sum()))


def point_stats(prob, Ws):
    """Statistics of the R roots of one field (R >= 2)."""
    Ws = np.asarray(Ws, float)
    R = len(Ws)
    dev = Ws - prob.W_star
    mean = dev.mean(0)
    cen = dev - mean
    loo = (dev.sum(0)[None] - dev) / (R - 1)
    g, gp, d = prob.gnucs(dev), prob.gaps(dev), np.linalg.norm(dev, axis=(1, 2))
    gbar, gapbar, dbar = float(prob.gnucs(mean[None])[0]), float(prob.gaps(mean[None])[0]), float(np.linalg.norm(mean))
    # merge_bzeros: E|mean|^2 = |true|^2 + s^2 / R with s^2 the variance of one root (heuristic for a nuclear norm)
    s2 = max(float((g ** 2).mean()) - gbar ** 2, 0.0) * R / max(R - 1, 1)
    # chain_stats: noise floor of the gradient norm of a noisy mean = its expectation under random sign flips of the
    # centred roots (same generator and number of flips); here with the exact gradient of F at W_star + flipped mean
    rs = np.random.default_rng(12345)
    flips = (rs.choice([-1.0, 1.0], (TM.FLIPS, R)) @ cen.reshape(R, -1) / R).reshape(TM.FLIPS, prob.K, prob.D)
    gfloor = float(prob.gnucs(flips).mean())
    var = float((cen ** 2).sum() / max(R - 1, 1))                        # trace of the covariance of one root
    dfloor = float(np.sqrt(var / R))
    cv = cen.reshape(R, -1)
    gapfloor = float(0.5 * np.einsum("ci,ij,cj->", cv, prob.H, cv) / max(R - 1, 1) / R)   # tr(H Cov) / (2 R)
    lam, V = np.linalg.eigh(prob.H)
    mv = mean.reshape(-1)
    # a replication that reached another zero: distances to the coordinate-wise median root (the mean root would be
    # drawn towards the outlier), largest over median
    dn = np.linalg.norm(dev - np.median(dev, axis=0), axis=(1, 2))
    out_ratio = float(dn.max() / np.median(dn)) if np.median(dn) > 0 else 0.0
    return {"reps": int(R), "root_max_dev_over_median_dev": out_ratio, "root_outlier": bool(R >= 8 and out_ratio > OUTLIER),
            "gnorm_mean": float(g.mean()), "gnorm_se": TM.se(g), "gnorm_of_mean_root": gbar,
            "gnorm_of_mean_root_jk_se": _jk(prob.gnucs(loo)), "gnorm_debiased": float(np.sqrt(max(gbar ** 2 - s2 / R, 0.0))),
            "gnorm_noise_floor": gfloor, "gnorm_resolved": bool(gbar > 3.0 * gfloor),
            "dist_mean": float(d.mean()), "dist_se": TM.se(d), "dist_of_mean_root": dbar,
            "dist_of_mean_root_jk_se": _jk(np.linalg.norm(loo, axis=(1, 2))), "dist_noise_floor": dfloor,
            "dist_debiased": float(np.sqrt(max(dbar ** 2 - var / R, 0.0))), "dist_resolved": bool(dbar > 3.0 * dfloor),
            "gap_mean": float(gp.mean()), "gap_se": TM.se(gp), "gap_of_mean_root": gapbar,
            "gap_of_mean_root_jk_se": _jk(prob.gaps(loo)), "gap_noise_floor": gapfloor,
            "gap_debiased": float(max(gapbar - gapfloor, 0.0)), "gap_resolved": bool(gapbar > 9.0 * gapfloor),
            "root_var_trace": var, "mean_root_minus_W_star": mean,
            # share of the squared distance in the span of the K eigenvectors of H with the smallest eigenvalues
            # (least squares: H = I_K x Sigma, this is tb_merge.flat_share), and the curvature along the deviation
            "flat_share": float(((V[:, :prob.K].T @ mv) ** 2).sum() / (mv ** 2).sum()),
            "curvature_along": float(mv @ prob.H @ mv / (mv ** 2).sum())}


def _div(a, b):
    return float(a / b) if b > 0 else None


def signed_fraction(prob, Wm, Wref):
    """tb_merge.signed_along (paired) with the exact gradient of F: <G_m, G_ref>_F / |G_ref|_F^2 at the mean roots."""
    dm, dr = np.asarray(Wm) - prob.W_star, np.asarray(Wref) - prob.W_star
    R = len(dm)

    def f(a, r):
        Ga, Gr = prob.grads(a[None])[0], prob.grads(r[None])[0]
        return float((Ga * Gr).sum() / (Gr * Gr).sum())
    sm, sr = dm.sum(0), dr.sum(0)
    loo = np.array([f((sm - dm[i]) / (R - 1), (sr - dr[i]) / (R - 1)) for i in range(R)])
    return f(sm / R, sr / R), _jk(loo)


def ratio_stats(prob, Wk, Wref, pk, pref):
    """What the zero of a field keeps of the zero of Muon(2b), same replications (paired jackknife)."""
    fg = lambda dv: float(prob.gnucs(dv[None])[0])
    fgap = lambda dv: float(prob.gaps(dv[None])[0])
    gr, gse = TM.kept_ratio(fg, Wk, Wref, prob.W_star, paired=True)
    dr, dse = TM.dist_ratio(Wk, Wref, prob.W_star, paired=True)
    pr, pse = TM.kept_ratio(fgap, Wk, Wref, prob.W_star, paired=True)
    fr, fse = signed_fraction(prob, Wk, Wref)
    rel = np.hypot(pk["gnorm_of_mean_root_jk_se"] / pk["gnorm_of_mean_root"],
                   pref["gnorm_of_mean_root_jk_se"] / pref["gnorm_of_mean_root"])
    out = {"gnorm_ratio_to_muon_2b": gr, "gnorm_ratio_to_muon_2b_se": gse,
           "gnorm_ratio_to_muon_2b_se_delta": float(gr * rel),          # analyze.py: independent errors, delta method
           "dist_ratio_to_muon_2b": dr, "dist_ratio_to_muon_2b_se": dse,
           "gap_ratio_to_muon_2b": pr, "gap_ratio_to_muon_2b_se": pse,
           "signed_fraction_of_muon_2b": fr, "signed_fraction_of_muon_2b_se": fse,
           "gnorm_ratio_debiased": _div(pk["gnorm_debiased"], pref["gnorm_debiased"]),
           "dist_ratio_debiased": _div(pk["dist_debiased"], pref["dist_debiased"]),
           "gap_ratio_debiased": _div(pk["gap_debiased"], pref["gap_debiased"])}
    for m in ("gnorm", "dist", "gap"):   # under the floors: an upper limit, value + 2 s.e.
        out[f"{m}_ratio_resolved"] = bool(pk[f"{m}_resolved"] and pref[f"{m}_resolved"])
        out[f"{m}_ratio_upper_limit"] = float(out[f"{m}_ratio_to_muon_2b"] + 2.0 * out[f"{m}_ratio_to_muon_2b_se"])
    return out


def res_tol(b, kind, S):
    """Largest norm of a field at a point kept as its zero. A field that contains a batch of exactly K = 2 samples
    (Muon(2b) at b = 1, Muon(b) at b = 2, and the corrected and weight-2 fields at b = 1 and 2) is not continuous: the
    polar factor of (r1 x1^T + r2 x2^T)/2 jumps where r1 and r2 are parallel, a surface of codimension one in W, so
    the sample average over S pairs has jumps of 1/S to 4/S and the root finder may stop on one (phaseB_zeros.json,
    b = 1 and 2: residuals of 3e-6 to 1.5e-5 = 2/S to 8/S, `success` false). Such a point is a zero up to JUMP_TOL / S,
    far below the sampling noise S^(-1/2) of the field. From three samples on, rank deficiency has codimension two."""
    jumps = (b == 1 and kind != "muon_b") or (b == 2 and kind != "muon_2b")
    return max(RES_TOL, JUMP_TOL / S) if jumps else RES_TOL


def cell(prob, rows):
    """Statistics of one (instance, b) from its finished replications (dicts returned by run_one). A root is kept
    when the norm of its field at the root is below res_tol (zero_task records `success` and the residual and keeps
    everything; in the main phase every root passes res_tol, so the two conventions coincide there). Each field has
    its own set of converged replications; a ratio to Muon(2b) uses the replications where both converged."""
    rows = sorted(rows, key=lambda r: r["rep"])
    assert len({r["rep"] for r in rows}) == len(rows)
    b, R0 = rows[0]["b"], len(rows)
    out = {"b": b, "S_pairs": rows[0]["S"], "reps_done": R0, "seconds": float(sum(r["seconds"] for r in rows)),
           "field_evaluations_mean": float(np.mean([r["field_evaluations"] for r in rows])),
           "W_star_max_abs_diff": float(max(np.abs(r["W_star"] - prob.W_star).max() for r in rows))}
    ok, W, stats = {}, {}, {}
    for k in KINDS:
        ok[k] = [r["rep"] for r in rows if r[k]["residual"] <= res_tol(b, k, r["S"])]
        W[k] = {r["rep"]: r[k]["W"] for r in rows}
        fin = [r[k]["residual"] for r in rows if np.isfinite(r[k]["residual"])]
        out[k] = {"all_success": bool(all(r[k]["success"] for r in rows)),
                  "max_residual": float(max(fin)) if fin else None,
                  "evaluation_budget_hits": len(rows) - len(fin),
                  "residual_tolerance": res_tol(b, k, rows[0]["S"]),
                  "nfev_mean": float(np.mean([r[k]["nfev"] for r in rows])),
                  "reps": len(ok[k]), "reps_failed": [r["rep"] for r in rows if r["rep"] not in ok[k]],
                  "dist_of_failed_end_points": [r[k]["dist"] for r in rows if r["rep"] not in ok[k]][:8]}
        if len(ok[k]) >= 2:
            stats[k] = point_stats(prob, np.array([W[k][i] for i in ok[k]]))
            out[k].update(stats[k])
    for k in ("corrected", "naive", "muon_b"):
        common = [i for i in ok[k] if i in set(ok["muon_2b"])]
        out[k]["ratio_reps"] = len(common)
        if len(common) < 2:
            continue
        Wk = np.array([W[k][i] for i in common]); Wr = np.array([W["muon_2b"][i] for i in common])
        full = len(common) == len(ok[k]) == len(ok["muon_2b"])
        pk, pr = (stats[k], stats["muon_2b"]) if full else (point_stats(prob, Wk), point_stats(prob, Wr))
        out[k].update(ratio_stats(prob, Wk, Wr, pk, pr))
    out["reps"] = out["corrected"]["ratio_reps"]             # replications behind the headline ratio
    # first-order law: b x |grad F|_* at the zero of Muon tends to a constant
    if "muon_b" in stats:
        out["b_times_gnorm_muon_b"] = [b * stats["muon_b"]["gnorm_of_mean_root"], b * stats["muon_b"]["gnorm_of_mean_root_jk_se"]]
    if "muon_2b" in stats:
        out["twob_times_gnorm_muon_2b"] = [2 * b * stats["muon_2b"]["gnorm_of_mean_root"],
                                           2 * b * stats["muon_2b"]["gnorm_of_mean_root_jk_se"]]
    # the fields at the minimizer itself (no root finder): Frobenius norms of the means over all the replications
    if R0 >= 2:
        pb = np.array([r["phi_b_at_W_star"] for r in rows]); p2 = np.array([r["phi_2b_at_W_star"] for r in rows])
        fro = lambda A: float(np.linalg.norm(A.mean(0)))
        jkf = lambda A: _jk(np.array([np.linalg.norm((A.sum(0) - A[i]) / (R0 - 1)) for i in range(R0)]))
        pc = SQ2 * p2 - pb
        out["field_at_W_star"] = {"reps": R0, "muon_b": [fro(pb), jkf(pb)], "muon_2b": [fro(p2), jkf(p2)],
                                  "corrected": [fro(pc), jkf(pc)],
                                  "corrected_noise_floor": float(np.sqrt(((pc - pc.mean(0)) ** 2).sum() / (R0 - 1) / R0))}
    return out


def has(c, kind, key="gnorm_of_mean_root"):
    return c is not None and key in c.get(kind, {})


def fits(cells):
    """Exponents in b of the zeros (value ~ b^-exponent): tb_merge.wls_slope over the resolved points of two ranges,
    and the two-point exponent of analyze.py between b = 8 and b = 64."""
    out = {}
    for kind in ("corrected", "muon_2b", "muon_b", "naive"):
        have = {c["b"]: c for c in cells if has(c, kind)}
        for metric, se_key in (("gnorm", "gnorm_of_mean_root_jk_se"), ("dist", "dist_of_mean_root_jk_se"),
                               ("gap", "gap_of_mean_root_jk_se")):
            for lo, hi in ((2, 64), (8, 64)):
                bs = [b for b in sorted(have) if lo <= b <= hi and have[b][kind][f"{metric}_resolved"]]
                key = f"{kind}_{metric}_b{lo}_{hi}"
                if len(bs) >= 3:
                    sl, sl_se, pref, chi2 = TM.wls_slope(bs, [have[b][kind][f"{metric}_of_mean_root"] for b in bs],
                                                         [have[b][kind][se_key] for b in bs])
                    dof = len(bs) - 2
                    out[key] = {"b": bs, "exponent": -sl, "exponent_se": sl_se, "prefactor": pref, "chi2": chi2,
                                "dof": dof,
                                # the formal s.e. assumes a power law: when chi2 > dof the points are off the line
                                "exponent_se_scaled": float(sl_se * np.sqrt(max(1.0, chi2 / dof))),
                                "left_out_b": [b for b in BATCHES if lo <= b <= hi and b not in bs]}
            if 8 in have and 64 in have:
                v = lambda b: have[b][kind][f"{metric}_of_mean_root"]
                rel = lambda b: have[b][kind][se_key] / v(b)
                out[f"{kind}_{metric}_two_point_8_64"] = {
                    "exponent": float(np.log(v(8) / v(64)) / np.log(8.0)),
                    "exponent_se": float(np.hypot(rel(8), rel(64)) / np.log(8.0)),
                    "resolved": bool(have[8][kind][f"{metric}_resolved"] and have[64][kind][f"{metric}_resolved"])}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------------------------------
def check_polar(seed=0):
    """(c) tb_lib.polar2 against U V^T of an SVD: random, ill-conditioned and rank-one stacks of 2 x 3 matrices."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, TAG, 9, seed]))
    out = {}
    M = rng.standard_normal((20000, 2, 3))
    u = rng.standard_normal((20000, 2, 1)); v = rng.standard_normal((20000, 1, 3))
    cases = {"gaussian": M, "rank_one_plus_1e-3": u * v + 1e-3 * M, "rank_one_plus_1e-5": u * v + 1e-5 * M,
             "rank_one_plus_1e-8": u * v + 1e-8 * M}
    for name, A in cases.items():
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        out[name] = {"max_abs_error": float(np.abs(polar2(A) - U @ Vt).max()), "min_s2_over_s1": float((s[:, 1] / s[:, 0]).min())}
    A = u * v
    out["rank_one_shortcut"] = {"max_abs_error": float(np.abs(polar2(A, True) - A / np.linalg.norm(A, axis=(1, 2), keepdims=True)).max())}
    out["passed"] = bool(out["gaussian"]["max_abs_error"] < 1e-9 and out["rank_one_plus_1e-3"]["max_abs_error"] < 1e-6
                         and out["rank_one_shortcut"]["max_abs_error"] < 1e-14)
    return out


def check_derivatives():
    """(b) Central differences of F against grad, of grad against the Hessian, at a point near W_star; the stable
    excess loss against F(W) - F(W_star); the Newton certificate."""
    out = {}
    keys = [("logit", sc, ps) for sc, ps in INSTANCES] + [("sq", 0.0, X_SEED)]
    for i, key in enumerate(keys):
        p = problem(*key)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, TAG, 8, i]))
        W = p.W_star + 0.3 * rng.standard_normal((p.K, p.D))
        g, H = p.grad(W), p.hess(W)
        h = 1e-5
        gfd = np.zeros_like(g); Hfd = np.zeros_like(H)
        for j in range(p.K * p.D):
            E = np.zeros(p.K * p.D); E[j] = h
            E = E.reshape(p.K, p.D)
            gfd.reshape(-1)[j] = (p.F(W + E) - p.F(W - E)) / (2 * h)
            Hfd[:, j] = ((p.grad(W + E) - p.grad(W - E)) / (2 * h)).reshape(-1)
        dev = W - p.W_star
        small = 1e-3 * dev
        out[p.label] = {
            "grad_fd_rel_error": float(np.abs(gfd - g).max() / np.abs(g).max()),
            "hess_fd_rel_error": float(np.abs(Hfd - H).max() / np.abs(H).max()),
            "hess_asymmetry": float(np.abs(H - H.T).max()),
            "gap_formula_rel_error": float(abs(p.gaps(dev[None])[0] - (p.F(W) - p.F(p.W_star))) / (p.F(W) - p.F(p.W_star))),
            "gap_small_over_quadratic": float(p.gaps(small[None])[0] / (0.5 * small.reshape(-1) @ p.H @ small.reshape(-1))),
            "grads_vs_grad": float(np.abs(p.grads(dev[None])[0] - g).max()),
            "grad_star_nuc": p.grad_star_nuc, "hessian_eigenvalues": p.H_eig, "newton": p.newton}
        o = out[p.label]
        o["passed"] = bool(o["grad_fd_rel_error"] < 1e-7 and o["hess_fd_rel_error"] < 1e-7 and o["gap_formula_rel_error"] < 1e-9
                           and abs(o["gap_small_over_quadratic"] - 1.0) < 1e-2 and o["grads_vs_grad"] < 1e-14
                           and p.grad_star_nuc < 1e-13 and p.H_eig[0] > 0)
    out["passed"] = bool(all(v["passed"] for v in out.values()))
    return out


def check_direct(cases):
    """(a1) run_one with the squared loss and the main phase's pairs against phaseB_dynamics.zero_task itself, on two
    counts: the fields of this code evaluated at the end points of zero_task must equal the residuals that zero_task
    records there (same pairs, same fields), and the roots of the two codes must coincide for the continuous fields.
    For the fields with jumps (res_tol) the two root finders may stop on two sides of a jump: the difference of the
    roots is reported, not required."""
    import phaseB_dynamics as PB
    PB.set_instance(X_SEED)
    out = {"cases": [], "max_abs_root_difference_continuous": 0.0, "max_abs_field_difference": 0.0}
    for b, rep, S in cases:
        task = ("sq", 0.0, X_SEED, b, rep, S, "main")
        ref = PB.zero_task((b, rep, S, TS.SEED + 1000 * X_SEED))
        mine = run_one(task)
        _, _, _, kinds = task_fields(task)
        d = {k: float(np.abs(np.array(ref[k]["W"]) - mine[k]["W"]).max()) for k in KINDS}
        f = {k: float(np.linalg.norm(kinds[k](np.array(ref[k]["W"]).reshape(-1)))) for k in KINDS}
        fd = {k: abs(f[k] - ref[k]["residual"]) for k in KINDS}
        cont = [k for k in KINDS if res_tol(b, k, S) == RES_TOL]
        out["cases"].append({"b": b, "rep": rep, "S": S, "max_abs_root_difference": d, "field_here_at_zero_task_end_point": f,
                             "residual_zero_task": {k: ref[k]["residual"] for k in KINDS}, "abs_field_difference": fd,
                             "continuous_fields": cont, "gnorm_zero_task": {k: ref[k]["gnorm"] for k in KINDS},
                             "gnorm_here": {k: mine[k]["gnorm"] for k in KINDS}})
        out["max_abs_field_difference"] = max(out["max_abs_field_difference"], max(fd.values()))
        out["max_abs_root_difference_continuous"] = max([out["max_abs_root_difference_continuous"]] + [d[k] for k in cont])
    out["passed"] = bool(out["max_abs_field_difference"] < 1e-9 and out["max_abs_root_difference_continuous"] < 1e-8)
    return out


def check_replay(rows):
    """(a2) and (a3): the replications of the squared loss with the main phase's pairs, through cell(), against the
    row of instance 4, b = REPLAY_B of phaseB_zeros.json, the macro tbBzeroKept, and tb_merge's own functions."""
    prob = problem("sq", 0.0, X_SEED)
    with open(os.path.join(XC.MAIN, "phaseB_zeros.json")) as fh:
        zeros = json.load(fh)
    ref = next(r for r in zeros["instances"][str(X_SEED)]["summary"] if r["b"] == REPLAY_B)
    out = {"file": "results/bias_law/two_batch/phaseB_zeros.json", "key": f"instances.{X_SEED}.summary[b={REPLAY_B}]",
           "reps_file": ref["reps"], "reps_replayed": len(rows), "S_file": zeros["S_pairs"],
           "S_replayed": sorted({r["S"] for r in rows})}
    out["comparable"] = bool(len(rows) == ref["reps"] and out["S_replayed"] == [zeros["S_pairs"]]
                             and sorted(r["rep"] for r in rows) == list(range(ref["reps"])))
    if len(rows) < 2:
        out["passed"] = False
        return out
    c = cell(prob, rows)
    table, worst = [], 0.0
    for k in KINDS:
        for key, v in ref[k].items():
            if key in ("all_success", "max_residual") or key not in c[k]:
                continue
            rel = abs(c[k][key] - v) / abs(v)
            table.append({"kind": k, "key": key, "file": v, "replay": c[k][key], "rel_diff": rel})
            worst = max(worst, rel)
    out["keys_compared"] = len(table)
    out["max_rel_diff"] = worst
    out["table"] = table
    out["headline"] = {f"{k}.gnorm_of_mean_root": [ref[k]["gnorm_of_mean_root"], c[k]["gnorm_of_mean_root"]]
                       for k in ("muon_2b", "corrected")}
    kept = f"{100 * c['corrected']['gnorm_ratio_to_muon_2b']:.1f}\\pm{100 * c['corrected']['gnorm_ratio_to_muon_2b_se_delta']:.1f}"
    out["macro_tbBzeroKept_replayed"] = kept
    source = ""
    try:
        with open(os.path.join(XC.MAIN, "report_numbers.json")) as fh:
            rep = json.load(fh)
        ent = rep.get(f"BzeroKept{WORD[REPLAY_B]}")
        out["macro_tbBzeroKept_file"] = ent[0] if isinstance(ent, (list, tuple)) else (ent or {}).get("tex")
        source = str(ent[1] if isinstance(ent, (list, tuple)) else (ent or {}).get("source", ""))
    except Exception as e:                                               # the macro file is optional
        out["macro_tbBzeroKept_file"] = f"not read ({type(e).__name__})"
    # The macro is the replayed statistic only while analyze.py computes it from the replications of
    # phaseB_zeros.json alone (since the evening of 10 December it pools those of the run bigb: extra/bigb.json).
    out["macro_tbBzeroKept_source"] = source
    out["macro_tbBzeroKept_comparable"] = bool(source.startswith("phaseB_zeros.json"))
    # (a3) generic statistics against tb_merge's least-squares functions on the same roots
    W = {k: np.array([r[k]["W"] for r in sorted(rows, key=lambda r: r["rep"])]) for k in KINDS}
    cross, worst3 = [], 0.0
    for k in KINDS:
        cs = TM.chain_stats(W[k], W[k], prob.W_star, prob.SIG)
        pairs = [("bias", "gnorm_of_mean_root"), ("bias_se", "gnorm_of_mean_root_jk_se"),
                 ("bias_noise_floor", "gnorm_noise_floor"), ("pooled_gap", "gap_of_mean_root"),
                 ("pooled_gap_floor", "gap_noise_floor"), ("pooled_dist", "dist_of_mean_root"),
                 ("tail_var_trace", "root_var_trace"), ("flat_share", "flat_share"), ("tail_gnorm_mean", "gnorm_mean"),
                 ("tail_gap_mean", "gap_mean"), ("tail_dist_mean", "dist_mean")]
        for a, mine in pairs:
            rel = abs(cs[a] - c[k][mine]) / abs(cs[a])
            cross.append({"kind": k, "tb_merge.chain_stats": a, "here": mine, "rel_diff": rel})
            worst3 = max(worst3, rel)
        if k != "muon_2b":
            fr, fse = TM.signed_along(W[k], W["muon_2b"], prob.W_star, prob.SIG, paired=True)
            for a, v, mine in (("signed_along", fr, "signed_fraction_of_muon_2b"), ("signed_along s.e.", fse, "signed_fraction_of_muon_2b_se")):
                rel = abs(v - c[k][mine]) / abs(v)
                cross.append({"kind": k, "tb_merge": a, "here": mine, "rel_diff": rel})
                worst3 = max(worst3, rel)
    out["cross_check_tb_merge"] = {"comparisons": len(cross), "max_rel_diff": worst3, "table": cross}
    macro_ok = (out["macro_tbBzeroKept_file"] == kept or not out["macro_tbBzeroKept_comparable"]
                or str(out["macro_tbBzeroKept_file"]).startswith("not read"))
    out["passed"] = bool(worst3 < 1e-6 and (not out["comparable"] or (worst < 1e-6 and macro_ok)))
    out["cell"] = c
    return out


def check_independent(rows):
    """(a4) the squared loss on this script's own pairs against phaseB_zeros.json: z-scores of the gradient norms of
    the mean roots (independent random numbers; standard errors of both added in quadrature)."""
    prob = problem("sq", 0.0, X_SEED)
    with open(os.path.join(XC.MAIN, "phaseB_zeros.json")) as fh:
        zeros = json.load(fh)
    ref = next(r for r in zeros["instances"][str(X_SEED)]["summary"] if r["b"] == REPLAY_B)
    out = {"reps": len(rows), "S": sorted({r["S"] for r in rows}), "S_file": zeros["S_pairs"]}
    if len(rows) < 2:
        out["passed"] = False
        return out
    c = cell(prob, rows)
    out["z"] = {}
    for k in KINDS:
        for key in ("gnorm_of_mean_root", "dist_of_mean_root", "gap_of_mean_root"):
            s = float(np.hypot(c[k][key + "_jk_se"], ref[k][key + "_jk_se"]))
            out["z"][f"{k}.{key}"] = {"here": c[k][key], "file": ref[k][key], "se": s, "z": float((c[k][key] - ref[k][key]) / s)}
    out["max_abs_z"] = float(max(abs(v["z"]) for v in out["z"].values()))
    out["max_abs_z_required"] = float(max(abs(out["z"][f"{k}.gnorm_of_mean_root"]["z"]) for k in ("muon_2b", "corrected")))
    out["passed"] = bool(out["max_abs_z_required"] < 3.0)
    return out


def _run(task):
    return run_one(task)


def validate(workers=2, max_new=6):
    """max_new: full-size replay tasks computed in this call (about 40 s of one core each); they are kept in
    logit_validate_cache.pkl, so that a few calls of under three minutes complete the replay."""
    t0 = time.time()
    res = {"meta": XC.meta(name=NAME, what="validation of extra/x_logit.py")}
    res["polar"] = check_polar()
    print(f"(c) polar2 against SVD: max abs error {res['polar']['gaussian']['max_abs_error']:.1e} (Gaussian), "
          f"{res['polar']['rank_one_plus_1e-3']['max_abs_error']:.1e} (rank one + 1e-3), "
          f"{res['polar']['rank_one_plus_1e-5']['max_abs_error']:.1e} (+ 1e-5), "
          f"{res['polar']['rank_one_plus_1e-8']['max_abs_error']:.1e} (+ 1e-8, SVD branch); passed: {res['polar']['passed']}", flush=True)
    res["derivatives"] = check_derivatives()
    for label, o in res["derivatives"].items():
        if label != "passed":
            print(f"(b) {label}: grad FD {o['grad_fd_rel_error']:.1e}, Hessian FD {o['hess_fd_rel_error']:.1e}, excess-loss "
                  f"formula {o['gap_formula_rel_error']:.1e}, |grad F(W*)|_* = {o['grad_star_nuc']:.1e}, Hessian eigenvalues "
                  f"{o['hessian_eigenvalues'][0]:.4f} to {o['hessian_eigenvalues'][-1]:.4f}; passed: {o['passed']}", flush=True)
    res["direct"] = check_direct([(8, 0, 20_000), (1, 0, 20_000), (2, 1, 20_000), (32, 0, 20_000)])
    for cse in res["direct"]["cases"]:
        jump = {k: v for k, v in cse["max_abs_root_difference"].items() if k not in cse["continuous_fields"]}
        print(f"(a1) zero_task b={cse['b']} rep={cse['rep']} S={cse['S']}: |field here - residual of zero_task| at its end "
              f"points {max(cse['abs_field_difference'].values()):.1e}; |root difference|, continuous fields "
              + (f"{max(cse['max_abs_root_difference'][k] for k in cse['continuous_fields']):.1e}" if cse["continuous_fields"] else "none")
              + (f"; fields with jumps (not required): " + ", ".join(f"{k} {v:.1e}" for k, v in jump.items()) if jump else ""), flush=True)
    print(f"(a1) passed: {res['direct']['passed']} (same field values within 1e-9: {res['direct']['max_abs_field_difference']:.1e}; "
          f"roots of the continuous fields within 1e-8: {res['direct']['max_abs_root_difference_continuous']:.1e})", flush=True)
    # (a2): the full-size replications, from the finished shards when they exist, computed here otherwise
    want = [("sq", 0.0, X_SEED, REPLAY_B, rep, S_FULL, "main") for rep in range(REPLAY_REPS)]
    tk, rs, _, _ = XP.load(NAME, False)
    have = {tuple(t): r for t, r in zip(tk, rs)}
    n_shards = sum(1 for t in want if t in have)
    cpath = os.path.join(XC.OUT, f"{NAME}_validate_cache.pkl")
    cached = {}
    if os.path.exists(cpath):
        with open(cpath, "rb") as fh:
            cached = pickle.load(fh)
    have.update({t: r for t, r in cached.items() if t not in have})
    todo = [t for t in want if t not in have][:max_new]
    print(f"(a2) replay of {len(want)} replications of b = {REPLAY_B}, S = {S_FULL}: {n_shards} read from the shards, "
          f"{sum(1 for t in want if t in have) - n_shards} from {NAME}_validate_cache.pkl, {len(todo)} computed now on "
          f"{workers} process(es)", flush=True)
    if todo:
        if workers > 1:
            from multiprocessing import Pool
            with Pool(workers) as pool:
                new = pool.map(_run, todo, chunksize=1)
        else:
            new = [run_one(t) for t in todo]
        have.update(dict(zip(todo, new)))
        cached.update(dict(zip(todo, new)))
        with open(cpath + ".tmp", "wb") as fh:
            pickle.dump(cached, fh, protocol=4)
        os.replace(cpath + ".tmp", cpath)
    rows = [have[t] for t in want if t in have]
    res["replay"] = check_replay(rows)
    print_replay(res["replay"])
    if len(rows) < len(want):
        print(f"(a2) {len(rows)}/{len(want)} replications so far: run --validate again to compute the others", flush=True)
    res["seconds"] = time.time() - t0
    res["passed"] = bool(res["polar"]["passed"] and res["derivatives"]["passed"] and res["direct"]["passed"]
                         and res["replay"]["passed"] and res["replay"]["comparable"])
    XC.dump(f"{NAME}_validate.json", res)
    print(f"validation passed: {res['passed']}  ({res['seconds']:.0f} s; written {NAME}_validate.json)")
    return res


def print_replay(rp):
    if "max_rel_diff" not in rp:
        print(f"(a2) replay: {rp['reps_replayed']} replication(s), nothing to compare")
        return
    if rp["comparable"]:
        for k, (a, m) in rp["headline"].items():
            print(f"(a2) {k}: file {a:.12e}  replay {m:.12e}  rel. diff {abs(a - m) / a:.1e}")
        print(f"(a2) {rp['keys_compared']} keys of {rp['file']}: {rp['key']} compared, max rel. diff "
              f"{rp['max_rel_diff']:.1e}; macro tbBzeroKept: file {rp['macro_tbBzeroKept_file']}, replay "
              f"{rp['macro_tbBzeroKept_replayed']}"
              + ("" if rp.get("macro_tbBzeroKept_comparable", True) else
                 f" (not compared: the macro of the file is no longer computed from phaseB_zeros.json alone; its source: "
                 f"{rp.get('macro_tbBzeroKept_source', '')[:110]})"))
    else:
        print(f"(a2) replay NOT comparable with {rp['file']}: {rp['reps_replayed']} replication(s) of S = {rp['S_replayed']} "
              f"here, {rp['reps_file']} of S = {rp['S_file']} in the file")
    print(f"(a3) {rp['cross_check_tb_merge']['comparisons']} statistics against tb_merge.chain_stats / signed_along on the "
          f"same roots: max rel. diff {rp['cross_check_tb_merge']['max_rel_diff']:.1e}")
    print(f"(a2, a3) passed: {rp['passed']}", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# finalize
# ----------------------------------------------------------------------------------------------------------------------
# LaTeX formatting identical to analyze.py (pct, pct_or_lim, rng_str)
def pct(x, se):
    d = 2 if 100 * se < 0.095 else 1
    return f"{100 * x:.{d}f}\\pm{100 * se:.{d}f}"


def pct_or_lim(x, se, ok):
    if ok:
        return pct(x, se)
    return upper(100 * (x + 2 * se))


def upper(u):
    """'<' and u (percent) rounded upwards, as pct_or_lim."""
    return f"<{np.ceil(10 * u - 1e-9) / 10:.1f}" if u < 9.95 else f"<{np.ceil(u - 1e-9):.0f}"


def rng_str(vals):
    f = lambda v: f"{v:.2f}" if v < 0.995 else (f"{v:.1f}" if v < 9.95 else f"{v:.0f}")
    return f"{f(min(vals))} to {f(max(vals))}"


def finalize(smoke=False):
    t0 = time.time()
    tk, rs, missing, nsh = XP.load(NAME, smoke)
    tag = NAME + ("_smoke" if smoke else "")
    src = f"results/bias_law/two_batch/extra/{tag}.json"
    plan = tasks(smoke)
    print(f"{tag}: {nsh - len(missing)}/{nsh} shards finished, {len(rs)}/{sum(len(s) for s in plan)} tasks"
          + (f"; MISSING shards {missing[:20]}{'...' if len(missing) > 20 else ''}: statistics from what exists" if missing else ""))
    planned = {}
    for s in plan:
        for t in s:
            planned[(t[0], t[1], t[2], t[6], t[3])] = planned.get((t[0], t[1], t[2], t[6], t[3]), 0) + 1
    groups = {}
    for r in rs:
        groups.setdefault((r["loss"], r["scale"], r["pseed"], r["stream"]), {}).setdefault(r["b"], []).append(r)
    res = {"meta": XC.meta(name=NAME, smoke=smoke, seed=SEED, tag=TAG, lam=LAM, n=N_ROWS, x_seed=X_SEED,
                           instances=[list(i) for i in INSTANCES], batches=list(BATCHES), S_pairs=plan[-1][0][5],
                           reps={str(k): v for k, v in REPS.items()}, kinds=list(KINDS), res_tol=RES_TOL, jump_tol=JUMP_TOL,
                           max_evals=MAX_EVALS,
                           root="scipy.optimize.root hybr, tol 1e-10, maxfev 400, from W_star",
                           seeds="planted [SEED, TAG, 1, pseed]; labels [SEED, TAG, 2, pseed, 1000 scale]; pairs "
                                 "[SEED, TAG, 3, loss, 1000 scale, pseed, b, rep]; replay [SEED + 1000 x 4, 1, b, rep]",
                           estimated_seconds_per_task={str(k): v for k, v in EST_SEC.items()}, measured=MEASURED),
           "shards": nsh, "missing_shards": missing, "tasks_done": len(rs),
           "tasks_planned": sum(len(s) for s in plan),
           "core_seconds": float(sum(r["seconds"] for r in rs)), "instances": {}}
    for (sc, ps) in INSTANCES:
        g = groups.get(("logit", float(sc), int(ps), "own"))
        if not g:
            continue
        prob = problem("logit", sc, ps)
        cells = [cell(prob, g[b]) for b in sorted(g)]
        for c in cells:
            c["reps_planned"] = planned.get(("logit", sc, ps, "own", c["b"]), 0)
        ent = {"name": INAME[(sc, ps)], "scale": sc, "planted_seed": ps, "problem": prob.describe(),
               "W_true": prob.W_true, "summary": cells, "fits": fits(cells)}
        res["instances"][INAME[(sc, ps)]] = ent
        print(f"  instance {INAME[(sc, ps)]} (scale {sc:g}, planted seed {ps}): Hessian eigenvalues "
              f"{prob.H_eig[0]:.4f} to {prob.H_eig[-1]:.4f}, label means {prob.Y.mean(0)}, |W_*|_F = {np.linalg.norm(prob.W_star):.2f}")
        for c in cells:
            conv = "/".join(str(c[k]["reps"]) for k in KINDS)
            head = f"   b={c['b']:2d} ({c['reps_done']}/{c['reps_planned']} reps; converged {conv}): "
            cut = {k: c[k]["evaluation_budget_hits"] for k in KINDS if c[k]["evaluation_budget_hits"]}
            far = {k: round(c[k]["root_max_dev_over_median_dev"], 1) for k in KINDS if c[k].get("root_outlier")}
            if cut:
                print(f"   b={c['b']:2d} NOTE: searches cut by the budget of {MAX_EVALS} field evaluations per task (counted as "
                      f"not found): {cut}")
            if far:
                print(f"   b={c['b']:2d} WARNING: a root lies more than {OUTLIER:g} median distances from the median root (another "
                      f"zero reached in one replication?): {far}")
            if not has(c, "corrected", "gnorm_ratio_to_muon_2b"):
                print(head + "no ratio corrected / Muon(2b) (fewer than two replications with both zeros)")
                continue
            co, m2 = c["corrected"], c["muon_2b"]
            nv = (f"{100 * c['naive']['gnorm_ratio_to_muon_2b']:.1f} %" if has(c, "naive", "gnorm_ratio_to_muon_2b") else "none")
            bm = f"{c['b_times_gnorm_muon_b'][0]:.4f}" if "b_times_gnorm_muon_b" in c else "none"
            print(head + f"Muon(2b) {m2['gnorm_of_mean_root']:.3e}  corrected {co['gnorm_of_mean_root']:.3e}+-"
                  f"{co['gnorm_of_mean_root_jk_se']:.1e} ({co['gnorm_of_mean_root'] / co['gnorm_noise_floor']:.1f} floors)  kept: grad "
                  f"{100 * co['gnorm_ratio_to_muon_2b']:.1f}+-{100 * co['gnorm_ratio_to_muon_2b_se']:.1f} %, loss "
                  f"{100 * co['gap_ratio_to_muon_2b']:.2f}+-{100 * co['gap_ratio_to_muon_2b_se']:.2f} %, dist "
                  f"{100 * co['dist_ratio_to_muon_2b']:.1f}+-{100 * co['dist_ratio_to_muon_2b_se']:.1f} %;  weight 2 grad {nv};  "
                  f"b x Muon(b) {bm}")
        for key in ("corrected_gnorm_b2_64", "corrected_gnorm_b8_64", "corrected_gnorm_two_point_8_64"):
            if key in ent["fits"]:
                f = ent["fits"][key]
                print(f"   {key}: exponent {f['exponent']:.2f}+-{f['exponent_se']:.2f}"
                      + (f" (b = {f['b']}, chi2 {f['chi2']:.1f}, {f['dof']} dof; s.e. scaled by sqrt(chi2 / dof): "
                         f"{f['exponent_se_scaled']:.2f})" if "chi2" in f else ""))
    # validation tasks of the plan
    val = {}
    g = groups.get(("sq", 0.0, X_SEED, "main"), {}).get(REPLAY_B, [])
    if g:
        val["replay"] = check_replay(g)
        print_replay(val["replay"])
        if smoke:                        # at smoke sizes the file cannot be reproduced: direct call of zero_task
            val["direct"] = check_direct([(r["b"], r["rep"], r["S"]) for r in g])
            print(f"(a1) smoke replay against phaseB_dynamics.zero_task: |field here - its residual| at its end points "
                  f"{val['direct']['max_abs_field_difference']:.1e}, max |root difference| "
                  f"{val['direct']['max_abs_root_difference_continuous']:.1e}; passed: {val['direct']['passed']}")
    g = groups.get(("sq", 0.0, X_SEED, "own"), {}).get(REPLAY_B, [])
    if g:
        val["independent"] = check_independent(g)
        if "max_abs_z" in val["independent"]:
            zz = val["independent"]["z"]
            print(f"(a4) squared loss, independent pairs ({len(g)} replications, S = {g[0]['S']}): z of |grad F|_* at the "
                  f"mean root: Muon(2b) {zz['muon_2b.gnorm_of_mean_root']['z']:+.2f}, corrected "
                  f"{zz['corrected.gnorm_of_mean_root']['z']:+.2f}; max |z| over 12 statistics "
                  f"{val['independent']['max_abs_z']:.2f}; "
                  + ("smoke sizes, three replications: not judged" if smoke else f"passed: {val['independent']['passed']}"))
            if smoke:
                val["independent"]["passed"] = None
    res["validation"] = val
    res["seconds_finalize"] = time.time() - t0
    XC.dump(f"{tag}.json", res)
    mac = macros(res, src)
    XC.write_macros(tag, mac)
    print(f"written {tag}.json and {tag}_macros.json ({len(mac)} macros; {len(missing)} missing shard(s) of {nsh}; "
          f"{res['core_seconds'] / 3600:.2f} core-hours in the finished shards; {time.time() - t0:.0f} s)")
    return res


def macros(res, src):
    """Macros \\tbXlogit...: {name: (LaTeX string, provenance)}. Percentages are 'value\\pm s.e.' or, when the numerator
    is under its noise floors, '<upper limit' (analyze.pct_or_lim)."""
    mac = {}
    inst = res["instances"]
    n_inst = len(inst)
    miss = res["missing_shards"]
    part = "" if not miss else f" [PARTIAL: {len(miss)} of {res['shards']} shards missing]"
    mac["XlogitProblem"] = (
        f"ridge-regularized two-output logistic regression, $n={N_ROWS}$, $W\\in\\mathbb{{R}}^{{2\\times3}}$, "
        f"$\\lambda=10^{{{int(round(np.log10(LAM)))}}}$, labels planted with $W_{{\\rm true}}$ of scale "
        + " and ".join(f"{s:g}" for s in sorted({i[0] for i in INSTANCES})) + f" ({len(INSTANCES)} instances)",
        f"{src}: meta.design (n, lam, instances); TEXT mode (contains its own math)")
    mac["XlogitInstances"] = (str(n_inst), f"{src}: number of instances with results (planned {len(INSTANCES)}){part}")
    mac["XlogitPairs"] = (XC.sci(res["meta"]["design"]["S_pairs"], 0), f"{src}: meta.design.S_pairs, pairs per replication")
    mac["XlogitLam"] = (XC.sci(LAM, 0), f"{src}: meta.design.lam, ridge coefficient")
    metrics = (("Grad", "gnorm", "nuclear norm of grad F"), ("Gap", "gap", "excess loss F - F(W_*)"),
               ("Dist", "dist", "distance |W - W_*|_F"))

    def cellof(e, b, kind="corrected"):
        return next((c for c in e["summary"] if c["b"] == b and has(c, kind, "gnorm_ratio_to_muon_2b")), None)

    allc = [c for e in inst.values() for b in BATCHES if b >= 2 for c in [cellof(e, b)] if c is not None]
    if allc:
        mac["XlogitReps"] = (" to ".join(str(v) for v in sorted({min(c["reps"] for c in allc), max(c["reps"] for c in allc)})),
                             f"{src}: instances.*.summary[b>=2].reps: replications with both the corrected zero and the zero "
                             f"of Muon(2b), range over {len(allc)} cells{part}")
    for nm, e in inst.items():
        for b in BATCHES:
            for kind, kk in (("corrected", "Kept"), ("naive", "Naive")):
                c = cellof(e, b, kind)
                if c is None or (kind == "naive" and b != 8):
                    continue
                k = c[kind]
                for M, m, what in metrics:
                    mac[f"Xlogit{kk}{M}{nm}{WORD[b]}"] = (
                        pct_or_lim(k[f"{m}_ratio_to_muon_2b"], k[f"{m}_ratio_to_muon_2b_se"], k[f"{m}_ratio_resolved"]),
                        f"{src}: instances.{nm}.summary[b={b}].{kind}.{m}_ratio_to_muon_2b, _se: {what} at the mean root of the "
                        f"{kind} field / at that of Muon(2b), percent; tb_merge.kept_ratio, paired delete-one jackknife over "
                        f"{k['ratio_reps']} replications of {c['S_pairs']} pairs ({c['reps_done']} done, {c['reps_planned']} planned); "
                        f"numerator at {k[f'{m}_of_mean_root'] / k[f'{m}_noise_floor']:.1f} noise floors "
                        f"(upper limit value + 2 s.e. when below {'nine' if m == 'gap' else 'three'}); a root more than "
                        f"{OUTLIER:g} median distances from the median root: {bool(k['root_outlier'] or c['muon_2b']['root_outlier'])}"
                        f"{part}")
        c = cellof(e, 8)
        if c is not None:
            k = c["corrected"]
            rt = float(np.sqrt(k["gap_ratio_to_muon_2b"]))
            ul = 100 * float(np.sqrt(max(k["gap_ratio_upper_limit"], 0.0)))
            mac[f"XlogitKeptGapRoot{nm}Eight"] = (
                f"{100 * rt:.0f}" if k["gap_ratio_resolved"] else upper(ul),
                f"{src}: instances.{nm}.summary[b=8].corrected: sqrt(gap_ratio_to_muon_2b), percent "
                f"(s.e. {100 * k['gap_ratio_to_muon_2b_se'] / (2 * rt):.2f}, delta method; {k['ratio_reps']} replications; "
                f"resolved: {k['gap_ratio_resolved']}; when the excess loss of the corrected zero is under nine noise "
                f"floors: '<' sqrt(gap_ratio_upper_limit), the square root of value + 2 s.e.){part}")
            if k["gnorm_ratio_debiased"] is not None:
              mac[f"XlogitKeptGradDebiased{nm}Eight"] = (
                f"{100 * k['gnorm_ratio_debiased']:.1f}", f"{src}: instances.{nm}.summary[b=8].corrected.gnorm_ratio_debiased: "
                f"gnorm_debiased(corrected) / gnorm_debiased(muon_2b), percent, debiasing of tb_merge.merge_bzeros "
                f"(sqrt(max(g^2 - s^2 / R, 0)), s^2 the variance of the norm of one root; no standard error; 0.0 when the "
                f"numerator is within its noise); {k['ratio_reps']} replications; numerator above three noise floors: "
                f"{k['gnorm_ratio_resolved']}{part}")
            mac[f"XlogitSigned{nm}Eight"] = (
                pct(k["signed_fraction_of_muon_2b"], k["signed_fraction_of_muon_2b_se"]),
                f"{src}: instances.{nm}.summary[b=8].corrected.signed_fraction_of_muon_2b, _se: <G_c, G_2b>_F / |G_2b|_F^2, "
                f"exact gradients at the mean roots, percent; paired jackknife over {k['ratio_reps']} replications{part}")
        for key, suffix in (("corrected_gnorm_b8_64", "Late"), ("corrected_gnorm_b2_64", "")):
            f = e["fits"].get(key)
            if f:
                mac[f"XlogitCorrExp{suffix}{nm}"] = (
                    XC.pm(f["exponent"], f["exponent_se_scaled"]),
                    f"{src}: instances.{nm}.fits.{key}.exponent, exponent_se_scaled: tb_merge.wls_slope of log "
                    f"gnorm_of_mean_root (corrected) on log b over b = {f['b']} (weights from the jackknife s.e.; chi2 "
                    f"{f['chi2']:.1f}, {f['dof']} dof); the s.e. shown is the formal one of the fit ({f['exponent_se']:.1e}) "
                    f"times sqrt(max(1, chi2 / dof)): with chi2 far above dof the points are not on a power law and the "
                    f"exponent is a mean slope over this range; under three noise floors or without zero, left out: "
                    f"{f['left_out_b']}{part}")
        f = e["fits"].get("corrected_gnorm_two_point_8_64")
        if f and f["resolved"]:
            mac[f"XlogitCorrExpTwoPoint{nm}"] = (
                XC.pm(f["exponent"], f["exponent_se"], 2),
                f"{src}: instances.{nm}.fits.corrected_gnorm_two_point_8_64.exponent, exponent_se: log(g(8) / g(64)) / log 8 "
                f"with g = gnorm_of_mean_root of the corrected zero (the statistic of analyze.py's BzeroCorrExpLate, "
                f"BzeroCorrExpLateSe: s.e. by the delta method from the two jackknife s.e.); written only when both "
                f"norms are above three noise floors{part}")
        f = e["fits"].get("muon_2b_gnorm_b8_64")
        if f:
            mac[f"XlogitMuonExpLate{nm}"] = (
                XC.pm(f["exponent"], f["exponent_se_scaled"]),
                f"{src}: instances.{nm}.fits.muon_2b_gnorm_b8_64.exponent, exponent_se_scaled: tb_merge.wls_slope of log "
                f"gnorm_of_mean_root (zero of Muon(2b)) on log b over b = {f['b']} (chi2 {f['chi2']:.1f}, {f['dof']} dof); s.e.: "
                f"the formal one ({f['exponent_se']:.1e}) times sqrt(max(1, chi2 / dof)){part}")
        cl = next((c for c in e["summary"] if c["b"] == 64 and "b_times_gnorm_muon_b" in c), None)
        if cl is not None:
            mac[f"XlogitMuonConst{nm}"] = (
                XC.pm(*cl["b_times_gnorm_muon_b"]), f"{src}: instances.{nm}.summary[b=64].b_times_gnorm_muon_b: 64 x "
                f"gnorm_of_mean_root of Muon(64), jackknife s.e., {cl['muon_b']['reps']} replications{part}")
    # zeros that the root finder does not find from W_* (small batches)
    for b in (1, 2, 4):
        for kind, kk in (("muon_b", "Muon"), ("corrected", "Corr")):
            cs = [c for e in inst.values() for c in e["summary"] if c["b"] == b]
            if cs:
                good = sum(1 for c in cs if c[kind]["reps"] == c["reps_done"])
                mac[f"Xlogit{kk}Found{WORD[b]}"] = (
                    f"{good} of {len(cs)}", f"{src}: instances.*.summary[b={b}].{kind}.reps == reps_done: instances on which the "
                    f"root finder (hybr from W_*, residual below res_tol) finds the zero of the {kind} field in every "
                    f"replication; converged / done per instance: "
                    + ", ".join(f"{c[kind]['reps']}/{c['reps_done']}" for c in cs)
                    + f"; searches cut by the budget of {MAX_EVALS} field evaluations per task (counted as not found): "
                    + f"{sum(c[kind]['evaluation_budget_hits'] for c in cs)}; TEXT mode{part}")
    # ranges over the instances
    note = part + ("" if n_inst == len(INSTANCES) else f" [ONLY {n_inst} of {len(INSTANCES)} instances]")

    def rng(kind, m, bs, name, what):
        vals, unresolved, absent = [], [], []
        for nm, e in inst.items():
            for b in bs:
                c = cellof(e, b, kind)
                if c is None:
                    absent.append(f"{nm} b={b}")
                    continue
                k = c[kind]
                if k[f"{m}_ratio_resolved"]:
                    vals.append((100 * k[f"{m}_ratio_to_muon_2b"], False))
                else:
                    vals.append((100 * k[f"{m}_ratio_upper_limit"], True))
                    unresolved.append(f"{nm} b={b}")
        if not vals:
            return
        f = lambda v: f"{v:.2f}" if v < 0.995 else (f"{v:.1f}" if v < 9.95 else f"{v:.0f}")
        lo, hi = min(vals), max(vals)
        # A cell under its noise floors is known by an upper limit only: it may lie below every other cell, so the
        # lower end of the range is then a limit as well ('<'); the upper end is a limit when it is such a cell.
        lo_txt = upper(lo[0]) if unresolved else f(lo[0])
        hi_txt = upper(hi[0]) if hi[1] else f(hi[0])
        txt = lo_txt if (lo_txt == hi_txt and unresolved) else lo_txt + " to " + hi_txt
        if not unresolved:
            assert txt == rng_str([v for v, _ in vals])
        mac[name] = (txt, f"{src}: range over {len(vals)} cells (instances {sorted(inst)}, b in {list(bs)}) of "
                          f"instances.*.summary[b].{kind}.{m}_ratio_to_muon_2b, percent: {what}; a cell whose numerator is under "
                          f"its noise floors enters by its upper limit value + 2 s.e.: {unresolved or 'none'}; with such a cell "
                          f"the lower end is marked '<' (that cell may lie below every other one) and the upper end is "
                          f"marked '<' when it is such a cell; smallest and largest of the {len(vals) - len(unresolved)} resolved "
                          f"cells: " + (rng_str([v for v, u in vals if not u]) if len(vals) > len(unresolved) else "none")
                          + f"; cells without both zeros (not in the range): {absent or 'none'}{note}")

    bz = [b for b in BATCHES if b >= 2]
    for M, m, what in metrics:
        rng("corrected", m, bz, f"XlogitKept{M}Range", f"{what}, corrected zero / zero of Muon(2b), 2 <= b <= 64")
        rng("corrected", m, [b for b in bz if b >= 8], f"XlogitKept{M}RangeFromEight", f"{what}, corrected zero / zero of Muon(2b), 8 <= b <= 64")
        rng("corrected", m, [b for b in bz if b >= 16], f"XlogitKept{M}RangeFromSixteen", f"{what}, corrected zero / zero of Muon(2b), 16 <= b <= 64")
        rng("corrected", m, (8,), f"XlogitKept{M}EightRange", f"{what}, corrected zero / zero of Muon(2b), b = 8")
        rng("naive", m, (8,), f"XlogitNaive{M}EightRange", f"{what}, weight 2 / Muon(2b), b = 8 (first order: 45.3 for a norm)")
    rng("corrected", "dist", [b for b in bz if b <= 8], "XlogitKeptDistRangeSmall",
        "distance, corrected zero / zero of Muon(2b), 2 <= b <= 8")
    roots = [(100 * np.sqrt(c["corrected"]["gap_ratio_to_muon_2b"]), c["corrected"]["gap_ratio_resolved"])
             for e in inst.values() for b in bz for c in [cellof(e, b)] if c is not None]
    if roots and all(ok for _, ok in roots):
        mac["XlogitKeptGapRootRange"] = (rng_str([v for v, _ in roots]),
                                         f"{src}: range over {len(roots)} cells (2 <= b <= 64) of sqrt(corrected.gap_ratio_to_muon_2b), percent{note}")
    for key, name in (("corrected_gnorm_b8_64", "XlogitCorrExpLateRange"), ("corrected_gnorm_b2_64", "XlogitCorrExpRange")):
        ex = [e["fits"][key]["exponent"] for e in inst.values() if key in e["fits"]]
        if ex:
            mac[name] = (f"{min(ex):.2f} to {max(ex):.2f}",
                         f"{src}: range over {len(ex)} instances ({[nm for nm, e in inst.items() if key in e['fits']]}; an "
                         f"instance with fewer than three resolved b in the range has no fit) of "
                         f"instances.*.fits.{key}.exponent (tb_merge.wls_slope over the "
                         f"resolved b of the range; s.e. scaled by sqrt(max(1, chi2 / dof)): "
                         + ", ".join(f"{e['fits'][key]['exponent_se_scaled']:.2f}" for e in inst.values() if key in e["fits"])
                         + "; chi2 / dof: "
                         + ", ".join(f"{e['fits'][key]['chi2']:.0f}/{e['fits'][key]['dof']}" for e in inst.values() if key in e["fits"])
                         + f"){note}")
    rp = res.get("validation", {}).get("replay")
    if rp and rp.get("comparable"):
        mac["XlogitReplayDigits"] = (f"{np.floor(-np.log10(max(rp['max_rel_diff'], 1e-16))):.0f}",
                                     f"{src}: validation.replay.max_rel_diff = {rp['max_rel_diff']:.1e} over {rp['keys_compared']} keys of "
                                     f"phaseB_zeros.json (instance 4, b = {REPLAY_B}) recomputed by this code with the squared loss: "
                                     f"floor(-log10), the number of leading digits reproduced")
    return mac


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=6, help="--validate: full-size replay tasks computed in this call")
    a = ap.parse_args()
    if a.plan:
        p = plan_summary()
        print(f"{NAME}: {p['shards']} shards, {p['tasks']} tasks, about {p['core_hours']:.1f} core-hours "
              f"(longest shard {p['longest_shard_minutes']:.1f} min, median {p['median_shard_minutes']:.1f} min; bound of a "
              f"one-task shard, b = 1 or 2: {p['bound_shard_minutes']:.1f} min, a task that uses its {MAX_EVALS} field "
              f"evaluations at 1.6 s; shards of several tasks, b >= 4: {p['realistic_worst_multi_task_shard_minutes']:.1f} min "
              f"with two failing searches, {p['cap_bound_any_shard_minutes']:.0f} min if every task used its {MAX_EVALS} "
              f"evaluations, against 29 to 75 observed); peak memory {p['peak_memory_gb']:.2f} GB per process")
        for b in BATCHES:
            nt = len(INSTANCES) * REPS[b]
            print(f"   b={b:2d}: {REPS[b]:4d} replications x {len(INSTANCES)} instances, {EST_SEC[b]:5.0f} s per task, "
                  f"{max(1, int(SHARD_TARGET_S // EST_SEC[b]))} task(s) per shard, {nt * EST_SEC[b] / 3600:5.1f} core-hours")
        print(f"   squared loss (replay and independent pairs): {2 * REPLAY_REPS} tasks, {EST_SEC_SQ:.0f} s per task")
        print(f"   durations: {MEASURED}")
        sm = tasks(smoke=True)
        print(f"{NAME} --smoke: {len(sm)} shards, {sum(len(s) for s in sm)} tasks")
    elif a.finalize:
        finalize(a.smoke)
    elif a.validate:
        validate(a.workers, a.max_new)
    else:
        ap.print_help()
