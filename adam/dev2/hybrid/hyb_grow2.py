"""hyb_grow2 (lineage hybrid, second round, label OTHER): Newton's method on a growing sample with
importance-sampled Hessians and a Hessian memory, full gradients at the end. Engine and full description:
_hyb_grow_v5.py (its docstring holds versions 1 to 5).

What it keeps of Adam: no first-moment accumulator and exact (not stochastic) gradients, so none of A5.1's three
recurrences as such; the one Adam-like element is that the step is preconditioned by an exponential average of a
curvature statistic (the sampled Hessians), with weight beta = 1 - (1 - hmem) 2^-k. The label is "other" because the
gradient is a full or nested-sample gradient and the method is a damped Newton method.

In one paragraph: the rows are permuted once (seed); the sample doubles from about m0frac * n rows to n; on each
sample one Newton step is taken on the objective of that sample (regularization lam n/m) with an Armijo test whose
evaluation gives the next gradient; the Hessian is estimated block by block (K(K-1)/2 blocks
B_kl = mean p_ik p_il x_i x_i^T, PSD by construction) on rows kept with probability min(1, c p_ik p_il (|x_i|^2 +
mean |x|^2)), phi * m rows per Hessian in expectation (charged as matrix passes); the matrix used is
beta Hmem + (1 - beta) H_t with Hmem the running half-half average of the past sampled Hessians; once the sample
is the whole dataset each iteration costs one pass and at most phi matrix passes, a rejected unit step raises k
(more memory) instead of shortening the step, and k comes back after a hold that doubles at every rejection.

Tuned hyperparameters (two): m0frac (first sample as a fraction of n; 1 = no growth; box centre 1/8, ratio 4:
1/64, 1/16, 1/4, 1) and hmem (base weight of the Hessian memory, kind log1m, centre 0.5: 0.75, 0.5, 0).
phi is NOT tuned: the registered tuning selects on passes alone, and a larger phi always lowers the passes while
it raises passes + matrix passes (version 1, hyb_grow, tuned phi and lost seismic, connect4 and codrna figures to
it); phi = 0.25 is a constant chosen on seeds 0 and 1 of ten dense datasets of the stage A table (development data).
Default rule: m0frac = 1, hmem = 0 (Newton from W = 0 with sampled Hessians and the adaptive memory).
Fixed constants (same on all datasets): phi 0.25; growth 2; smallest sample 2 d (K - 1) rows; lam_j = lam n/m_j;
Armijo 1e-4, halving, 40 trials (newton_cg.py); half of the Hessian rows shared equally between the blocks, half by
block mass; at most one extra iteration per sample after a backtracked step; k <= 4, first hold 2 iterations;
"blind" unit step after an accepted unit step (the iterate moves before the evaluation that checks it: one pass
less at the end than the accounting of newton_exact.py; switch {"_blind": 0}).
Dense data only (Cholesky of the (K d) x (K d) matrix). The engine also has a matrix-free arm for sparse data
(conjugate gradients on a row-sampled Hessian); it is not competitive (rcv1 23 to 39 and realsim 26 to 30 passes on
seed 0 against targets of 9 and 8: note of the lineage), so the method file declares needs_dense."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _hyb_grow_v5 as _eng  # noqa: E402

FIXED = dict(_eng.DEFAULT_OPTS)
for _k in ("m0frac", "stages", "hmem", "W0"):
    FIXED.pop(_k)
FIXED["phi"] = 0.25

SPEC = {
    "name": "hyb_grow2",
    "hypers": {"m0frac": {"center": 0.125, "kind": "log"},
               "hmem": {"center": 0.5, "kind": "log1m"}},
    "fixed": dict(FIXED, armijo_c1=_eng.C1, backtracking=_eng.SHRINK, max_trials=_eng.MAX_TRIALS),
    "default": lambda prob: {"m0frac": 1.0, "hmem": 0.0},
    "source": "lineage hybrid of the second round (v2_hybrid.md). Its no-growth, no-memory arm is the published "
              "sub-sampled Newton method with non-uniform sampling that the lineage base_published implemented from "
              "Xu et al., arXiv:1607.00559 (bp_ssn_bns.py; not re-read here); added here: the growing sample, the "
              "per-class-pair blocks, the Hessian memory, the blind unit step",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _eng.run_grow(prob, cfg, seed, rec, FIXED)
