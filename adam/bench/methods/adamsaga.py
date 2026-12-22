"""AdamSAGA as published: Batardiere and Kwon, "Finite-sum optimization: Adaptivity to smoothness and loopless variance
reduction", arXiv:2307.12615v2, Section IV, paragraph "RMSprop and Adam with variance-reduced gradient estimator",
equation (2), read on the rendered page 7:
    m_t = beta1 m_{t-1} + (1 - beta1) g_t,
    G_t = beta2 G_{t-1} + (1 - beta2) diag(g_t g_t^T),
    x_{t+1} = x_t - eta G_t^{-1/2} m_t,
with g_t replaced by the SAGA estimator, beta1 = 0.9, beta2 = 0.999 ("we set ... beta1 = 0.9, beta2 = 0.999 for Adam",
same page), a constant eta, m_0 = G_0 = 0. As printed, (2) has NO bias correction and no epsilon; G_t^{-1/2} is
undefined where G_t = 0 (a feature absent from every batch so far), so the epsilon of the cited Adam (Kingma and Ba,
arXiv:1412.6980v9, Algorithm 1, page 2: eps = 1e-8) is added to sqrt(G_t) as the guard. No gauge projection (the
published method is generic; the study's table_adam has one).

The SAGA estimator is the minibatch one of core.saga_run (table of residuals, exact gradient of the ridge term); the
paper's experiments use minibatches (10 on covtype, page 4) and no ridge term.

Tuned: eta. The paper gives no default step: it scans eta on the grid it uses for the other methods ("their
hyperparameter is chosen on the same grid as the other algorithms", page 4), so default None. Box centred on Adam's
default step 1e-3 (Kingma and Ba, Algorithm 1)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

SPEC = {
    "name": "adamsaga",
    "hypers": {"lr": {"center": 1e-3, "kind": "log"}},
    "fixed": {"beta1": BETA1, "beta2": BETA2, "eps": EPS, "bias_correction": False, "gauge": False,
              "order": "iid"},
    "default": None,
    "source": "Batardiere and Kwon, arXiv:2307.12615v2, eq. (2) and the values beta1 = 0.9, beta2 = 0.999, "
              "rendered page 7 (read); experimental setting (minibatches, step scanned on a grid, no default) "
              "page 4 (read); eps = 1e-8 from Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2 (read)",
    "needs_dense": False,
}


def step(state, W, omega, t, info):
    if t == 0:
        state["m"], state["G"] = np.zeros_like(W), np.zeros_like(W)
        info["rec"].note_memory(info["prob"].n * info["prob"].K + 3 * W.size)    # table, mean, m, G
    m, G = state["m"], state["G"]
    m *= BETA1
    m += (1 - BETA1) * omega
    G *= BETA2
    G += (1 - BETA2) * omega * omega
    return info["cfg"]["lr"] * m / (np.sqrt(G) + EPS)


def run(prob, cfg, seed, rec):
    return core.saga_run(prob, cfg, seed, rec, step, b=prob.b, order=SPEC["fixed"]["order"],
                         remean=cfg.get("remean", True))
