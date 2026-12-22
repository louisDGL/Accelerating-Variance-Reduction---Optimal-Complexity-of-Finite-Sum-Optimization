"""SAGA in the feature-covariance metric ("cov-SAGA" of adam/experiments/n3_mnist.py, the strongest baseline in passes of
the SAGA-to-Muon paper's comparisons): the table estimator omega of core.saga_run, right-multiplied by the inverse of
the regularized feature covariance,
    W <- W - lr * omega (Sigma + delta I)^-1,        Sigma = X^T X / n.
Sigma is built once per run through prob.weighted_gram (one matrix pass, charged) and inverted by an eigendecomposition
(as n3_mnist.cov_factor(delta, -1)); its seconds are inside the run. Dense datasets only (Sigma is d x d).

The right multiplication acts on the feature index only, so the step stays in the gauge subspace 1^T S = 0 whenever
omega does (the residual rows sum to zero over the classes): no projection is needed, as in n3.

Tuned: lr and delta. Search box: delta is centred on the mean eigenvalue of Sigma, trace(Sigma)/d (= 1 on the scaled
track; free, from prob.feature_stats); lr is centred on 2 = 1/(1/2): in the metric Sigma + delta I the data term has
curvature at most 1/2 (Hessian of logsumexp <= I/2 and Sigma (Sigma + delta I)^-1 <= I), so lr is a dimensionless step
whose scale does not depend on the data. Reference point: n3 selected (lr, delta) = (8.192, 1.6) on MNIST
(trace(Sigma)/d = 0.112 there), inside the box after the one-sided extension of delta.
No published default rule (the family is the study's baseline): default None."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402


def mean_eigenvalue(prob):
    """trace(Sigma)/d = mean over the features of their mean square (no gradient charge)."""
    return float(np.mean(prob.feature_stats()[1] ** 2))


SPEC = {
    "name": "cov_saga",
    "hypers": {"lr": {"center": 2.0, "kind": "log"},
               "delta": {"center": mean_eigenvalue, "kind": "log"}},
    "fixed": {"order": "iid", "inverse": "eigh"},    # the batch size is prob.b (128 in the main tables)
    "default": None,
    "source": "family cov-SAGA of adam/experiments/n3_mnist.py (run(), kind 'cov': S = lr * omega @ "
              "(Sigma + delta I)^-1, Sigma = X^T X / n), the feature-covariance metric of the SAGA-to-Muon paper "
              "(paper/neurips/appendix_copied.tex, 'B-SAGA in the feature-covariance metric', there with "
              "delta = 2 lam); no published default",
    "needs_dense": True,
}


def run(prob, cfg, seed, rec):
    lr, delta = float(cfg["lr"]), float(cfg["delta"])
    Sigma = prob.weighted_gram() / prob.n             # one matrix pass (charged by the primitive)
    h, V = np.linalg.eigh(Sigma)
    h = np.maximum(h, 0.0)                             # rounding can make tiny eigenvalues negative (as n3)
    M = (V * (1.0 / (h + delta))) @ V.T                # (Sigma + delta I)^-1
    del Sigma

    def step(state, W, omega, t, info):
        if t == 0:
            info["rec"].note_memory(prob.n * prob.K + prob.K * prob.d + prob.d * prob.d)   # table, mean, metric
        return lr * (omega @ M)

    return core.saga_run(prob, cfg, seed, rec, step, b=prob.b, order=SPEC["fixed"]["order"],
                         remean=cfg.get("remean", True))
