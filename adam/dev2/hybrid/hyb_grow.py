"""hyb_grow (lineage hybrid, second round, label OTHER): Newton's method on a growing sample with
importance-sampled Hessians, full gradients at the end. Engine and full description: _hyb_grow.py.

What it keeps of Adam: nothing (no first-moment accumulator, no exponential average of a second moment; the step is
-H^{-1} g with g an exact gradient of a nested subsample of the rows, then of all the rows, and H a sampled Hessian).
It is a reference of what a deterministic-gradient second-order method costs in passes + matrix passes.

In one paragraph: the rows are permuted once (seed); the sample doubles from about m0frac * n rows to n; at each
sample one Newton step is taken on the objective of that sample (regularization lam n/m), with an Armijo test on
the same sample whose evaluation gives the next gradient; the Hessian is estimated block by block
(K(K-1)/2 blocks B_kl = mean p_ik p_il x_i x_i^T) on rows drawn in proportion to p_ik p_il (|x_i|^2 + mean |x|^2),
phi * m draws per Hessian in all (charged as matrix passes on the distinct rows); once the sample is the whole
dataset the iteration is Newton's method with a full gradient (1 pass per iteration) and a sampled Hessian
(at most phi matrix passes per iteration).

Tuned hyperparameters (two): phi (Hessian draws per iteration divided by the rows of the sample; phi >= K(K-1)/2
gives the exact Hessian of the sample) and m0frac (first sample as a fraction of n; 1 = no growth = Newton with a
sampled Hessian from W = 0 on all the rows; the number of doublings is round(log2(1/m0frac))).
Box: phi centre 0.5 (ratio 4: 0.0625, 0.25, 1, 4), m0frac centre 1/8 (ratio 8: 1/64, 1/8, 1). Both centres were
chosen after looking at seed 0 of ten dense datasets of the stage A table (development data).
Default rule: phi = 0.25, m0frac = 1 (plain Newton from W = 0 with sampled Hessians: the setting that never needed
a backtrack on the binary datasets in the runs of seed 0).
Fixed constants (same on all datasets): growth 2; smallest sample 2 d (K - 1) rows; lam_j = lam n/m_j; Armijo
1e-4, halving, 40 trials (newton_cg.py); half of the Hessian draws shared equally between the blocks, half by block
mass; at most one extra iteration per sample after a backtracked step; "blind" unit step after an accepted unit
step (the iterate is moved before the evaluation that checks it: this is one pass less at the end than the
accounting of newton_exact.py, said plainly in the note; switch {"_blind": 0} gives the other accounting).
Dense data only."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _hyb_grow  # noqa: E402

FIXED = dict(_hyb_grow.DEFAULT_OPTS)
FIXED.pop("phi")
FIXED.pop("m0frac")
FIXED.pop("stages")

SPEC = {
    "name": "hyb_grow",
    "hypers": {"phi": {"center": 0.5, "kind": "log"},
               "m0frac": {"center": 0.125, "kind": "log", "ratio": 8.0}},
    "fixed": dict(FIXED, armijo_c1=_hyb_grow.C1, backtracking=_hyb_grow.SHRINK, max_trials=_hyb_grow.MAX_TRIALS),
    "default": lambda prob: {"phi": 0.25, "m0frac": 1.0},
    "source": "lineage hybrid of the second round (v2_hybrid.md); ideas: subsampled Newton with full gradients "
              "(Bollapragada, Byrd, Nocedal, arXiv:1609.08502, as read for newton_cg_sub.py), Newton on a growing "
              "sample (not opened tonight: no formula is quoted from a paper)",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _hyb_grow.run_grow(prob, cfg, seed, rec, FIXED)
