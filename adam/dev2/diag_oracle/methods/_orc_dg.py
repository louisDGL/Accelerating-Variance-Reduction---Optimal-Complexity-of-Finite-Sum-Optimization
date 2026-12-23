"""Diagonal-metric engine of the ORACLE diagnostics of agent diag_oracle (not a method of the benchmark): SAGA table
estimator, step gauge(lr omega * Dinv) (linear) or gauge(lr q^passes omega * Dinv / |omega|_Dinv) (normalized), Dinv a
K x d diagonal computed at the stored W_ref (work/metrics/<dataset>_diag.npz, not charged). Works on sparse data."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

COPY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
METRICS = os.path.join(COPY, "work", "metrics")


def load_diag(name, metric, what=""):
    with np.load(os.path.join(METRICS, name + "_diag.npz")) as z:
        return z[metric + what]



def run_diag(prob, cfg, seed, rec, metric, form):
    Dinv = load_diag(prob.name, metric)
    K, d, n = prob.K, prob.d, prob.n
    lr = float(cfg["lr"])
    q = float(cfg.get("q", 1.0))

    def step(state, W, omega, t, info):
        if t == 0:
            info["rec"].note_memory(n * K + 2 * K * d)
        g = omega * Dinv
        if form == "linear":
            return core.gauge(lr * g)
        nrm = float(np.sqrt(max(np.vdot(omega, g), 0.0)))
        if nrm == 0.0:
            return np.zeros_like(W)
        return core.gauge((lr * q ** info["passes"] / nrm) * g)

    return core.saga_run(prob, cfg, seed, rec, step, b=prob.b, order="iid", remean=cfg.get("remean", True))
