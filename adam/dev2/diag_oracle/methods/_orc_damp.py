"""Damped exact-metric engine of the ORACLE diagnostics of agent diag_oracle (not a method of the benchmark).

SAGA table estimator of core.saga_run (table filled at W = 0 and charged one pass, b = prob.b, iid or rr batches) and the
linear step S = lr Op(rho) omega, Op(rho) = (H_ref + rho e_max I)^-1 on the gauge subspace 1^T W = 0, scaled so that
the largest eigenvalue of Op(rho) H_ref is 1 (lr = 1: the damped Newton step at the solution). rho is relative to
e_max, the largest eigenvalue of H_ref: rho -> 0 gives the metric "href" of _orc.py, rho -> infinity gradient descent
at step 1/L. H_ref comes from the stored operator of metric "href" (work/metrics/<dataset>.npz), not charged.
The damping mimics the rho of sketchysaga_ssn, whose selected values are 2.4e-3 to 0.93 times e_max on the datasets
where it is the target."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core  # noqa: E402
import _orc  # noqa: E402


def damped_operator(prob, rho):
    Op = _orc.load(prob.name, "href")
    K, d = prob.K, prob.d
    Q = core.gauge_basis(K)
    Qf = np.kron(Q, np.eye(d))
    Hinv = Qf.T @ Op @ Qf
    mu, V = np.linalg.eigh(0.5 * (Hinv + Hinv.T))
    e = 1.0 / mu
    dinv = 1.0 / (e + rho * e.max())
    dinv /= (e * dinv).max()
    return Q, (V * dinv) @ V.T


def run_damp(prob, cfg, seed, rec, rho=None, order="iid"):
    K, d, n = prob.K, prob.d, prob.n
    lr = float(cfg["lr"])
    Q, M = damped_operator(prob, float(cfg["rho"]) if rho is None else float(rho))

    def step(state, W, omega, t, info):
        if t == 0:
            info["rec"].note_memory(n * K + K * d + ((K - 1) * d) ** 2)
        z = (Q.T @ omega).ravel()
        return Q @ (lr * (M @ z)).reshape(K - 1, d)

    return core.saga_run(prob, cfg, seed, rec, step, b=prob.b, order=order, remean=cfg.get("remean", True))
