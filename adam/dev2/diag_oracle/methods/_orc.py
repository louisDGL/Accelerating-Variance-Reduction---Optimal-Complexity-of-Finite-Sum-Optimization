"""Engine of the ORACLE diagnostics of agent diag_oracle (second round, 23 Dec 2026). NOT a method of the benchmark
and never a benchmark cell: it reads a metric computed from the stored solution W_ref and the data (work/metrics/
<dataset>.npz of the private copy, written by work/oracle_lib.py), and the cost of that metric is not charged.

SAGA table estimator omega (core.saga_run, common batch stream, or a non-uniform law), preconditioned by a fixed
operator Op (gauge-projected inverse metric, scaled so that the preconditioned Hessian at W_ref has largest
eigenvalue 1), with three step forms:
  linear      S = lr Op omega
  normalized  S = lr q^passes Op omega / ||omega||_Op         (length lr q^passes in the metric norm)
  clipped     S = Op omega min(lr, c / ||omega||_Op)          (linear near the solution, length c far from it)
and two samplings: uniform (core.saga_run) or "nus": b independent draws from q_i = (1 - alpha)/n + alpha L_i/sum(L),
L_i the curvature bound of sample i in the metric at W_ref, importance weights 1/(n q_i), table updated at the distinct
indices (charged once each)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

COPY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
METRICS = os.path.join(COPY, "work", "metrics")


def load(name, metric, what=""):
    with np.load(os.path.join(METRICS, name + ".npz")) as z:
        return z[metric + what]


def run_orc(prob, cfg, seed, rec, metric, form, sampling="uniform", alpha=0.5):
    Op = load(prob.name, metric)
    K, d, n = prob.K, prob.d, prob.n
    lr = float(cfg["lr"])
    q = float(cfg.get("q", 1.0))
    c = float(cfg.get("c", np.inf))

    def step(state, W, omega, t, info):
        if t == 0:
            info["rec"].note_memory(n * K + K * d + Op.size)
        g = Op @ omega.ravel()
        if form == "linear":
            s = lr * g
        else:
            nrm = float(np.sqrt(max(omega.ravel() @ g, 0.0)))
            if nrm == 0.0:
                return np.zeros_like(W)
            if form == "normalized":
                s = (lr * q ** info["passes"] / nrm) * g
            elif form == "clipped":
                s = min(lr, c / nrm) * g
            else:
                raise ValueError(form)
        return s.reshape(K, d)

    if sampling == "uniform":
        return core.saga_run(prob, cfg, seed, rec, step, b=prob.b, order="iid", remean=cfg.get("remean", True))
    Li = load(prob.name, metric, "__Li")
    return _nus_loop(prob, cfg, seed, rec, step, Li, alpha)


def _nus_loop(prob, cfg, seed, rec, step, Li, alpha):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    qlaw = (1 - alpha) / n + alpha * Li / Li.sum()
    cdf = np.cumsum(qlaw)
    cdf /= cdf[-1]
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    W = np.zeros((K, d))
    R = prob.full_residuals(W)
    mean = prob.full_backproject(R) / n
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    state, t = {}, 0
    info = {"mean": mean, "R": R, "b": b, "cfg": cfg, "prob": prob, "rec": rec}
    while not rec.stop and rec.room(b):
        draws = np.minimum(np.searchsorted(cdf, rng.random(b)), n - 1)
        idx, cnt = np.unique(draws, return_counts=True)
        info["passes"] = prob.grads / n
        cur = prob.residuals(W, idx)
        old = R[idx]
        wts = cnt / (b * n * qlaw[idx])
        est = prob.backproject((cur - old) * wts[:, None], idx)
        omega = mean + lam * W + est
        info["idx"], info["new"], info["old"] = idx, cur, old
        S = step(state, W, omega, t, info)
        mean += prob.backproject(cur - old, idx) / n
        R[idx] = cur
        W -= S
        t += 1
        if t % period == 0:
            mean[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    return W
