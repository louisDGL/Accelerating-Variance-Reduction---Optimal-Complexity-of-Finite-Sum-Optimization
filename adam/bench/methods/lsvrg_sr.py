"""Loopless SVRG with the residuals of the reference point stored: the iteration of lsvrg.py (same estimator, same
random numbers, same iterates up to rounding), charged b gradients per update instead of 2b.

Why this file exists (orchestrator, 22 Dec 2026, before any candidate ran on a held-out dataset): lsvrg.py follows the
registered cost model (Section 4 of the protocol: "the second gradient of an SVRG-type step" counts), so each update
recomputes the residuals of the batch at the reference point. For a linear model these residuals were computed by the
full gradient at the reference point and can be kept: n K floats, the memory of a SAGA table. The checker of the
added baselines pointed out that the whole SVRG family pays 2b per update for this reason. So that a method to beat
is not weak by an accounting choice, this stored variant is run next to the published form and each counts as a
method to beat. It is an implementation variant, not a form printed in the source; its memory is reported.

Tuned: lr, same box as lsvrg.py. Default: the default of lsvrg.py."""
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bench_lsvrg", os.path.join(os.path.dirname(os.path.abspath(__file__)), "lsvrg.py"))
lsvrg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lsvrg)

SPEC = {
    "name": "lsvrg_sr",
    "hypers": {"lr": dict(lsvrg.SPEC["hypers"]["lr"])},
    "fixed": dict(lsvrg.SPEC["fixed"], reference_residuals="stored (n K floats)"),
    "default": lsvrg.default,
    "source": lsvrg.SPEC["source"] + "; same iteration as lsvrg.py with the residuals of the reference point kept "
              "(n K floats) instead of recomputed: b gradients per update instead of 2b (implementation variant of "
              "the study, in the baseline's favour)",
    "needs_dense": False,
}


def run(prob, cfg, seed, rec):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    eta = cfg["lr"]
    p = min(1.0, float(cfg.get("p", b / n)))
    coin = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])   # [0] drives the batches (as lsvrg.py)
    stream = core.batches(prob, seed, b, lsvrg.SPEC["fixed"]["order"])
    W = np.zeros((K, d))
    Rw = prob.full_residuals(W)                         # residuals at the reference point, kept; charged n
    gw = prob.full_backproject(Rw) / n
    rec.note_memory(2 * K * d + n * K)                  # reference point, its full gradient, its residuals
    while not rec.stop and rec.room(b):
        idx = next(stream)
        Rx = prob.residuals(W, idx)
        g = prob.backproject(Rx - Rw[idx], idx) / len(idx) + gw + lam * W
        renew = coin.random() < p
        w = W.copy() if renew else None                 # w^{k+1} = x^k
        W -= eta * g
        rec.after_update(W)
        if renew and not rec.stop:
            if not rec.room(n):
                break
            Rw = prob.full_residuals(w)
            gw = prob.full_backproject(Rw) / n
    return W
