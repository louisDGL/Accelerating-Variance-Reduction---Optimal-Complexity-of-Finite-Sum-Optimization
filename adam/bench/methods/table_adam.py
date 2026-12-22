"""The study's table-fed Adam, family "Adam(0.7,0.7)" of adam/experiments/n3_mnist.py: Adam with beta1 = beta2 = 0.7,
eps = 0 and the usual bias corrections, fed by the SAGA table estimator omega of core.saga_run, its step projected on
the gauge subspace 1^T S = 0 (softmax is invariant to W + 1 v^T), with the paper's geometric cooldown
    lr_t = lr_0 q^(t b / n)          (t = number of updates already made),
    S = gauge(lr_t * mhat / sqrt(vhat)),  mhat = m/(1 - beta1^(t+1)),  vhat = v/(1 - beta2^(t+1)),
and 0/0 counted as 0 where vhat = 0 (n3's adam_ratio with eps = 0). Arithmetic copied from n3_mnist.py.

Tuned: lr_0 and q, box centred on n3's MNIST selection (0.016, 0.75) (as saga_muon is centred on the paper's MNIST
selection: the step of a sign-like method is a length per coordinate, of order the entries of the solution, which
on the scaled track and on MNIST is the same order). Default: that selection used as a constant."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BETA1, BETA2, EPS = 0.7, 0.7, 0.0


def adam_ratio(st, g, t1, b1, b2, eps):
    """Bias-corrected m / (sqrt(v) + eps) after feeding g to m and v (n3_mnist.adam_ratio); eps = 0: 0/0 -> 0."""
    m, v = st["m"], st["v"]
    m *= b1
    m += (1 - b1) * g
    v *= b2
    v += (1 - b2) * g * g
    mh = m / (1 - b1 ** t1)
    vh = v / (1 - b2 ** t1)
    if eps > 0:
        return mh / (np.sqrt(vh) + eps)
    den = np.sqrt(vh)
    r = np.zeros_like(mh)
    np.divide(mh, den, out=r, where=den > 0)
    return r


SPEC = {
    "name": "table_adam",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},   # A1.6 (c): one box for every cooldown
    "fixed": {"beta1": BETA1, "beta2": BETA2, "eps": EPS, "bias_correction": True, "gauge": True,
              "order": "iid"},
    "default": lambda prob: {"lr": 0.016, "q": 0.75},    # n3's MNIST selection, used as a constant
    "source": "family Adam(0.7,0.7) of adam/experiments/n3_mnist.py (run(), kind 'adam', cooled: "
              "S = gauge(lr_0 q^(t b/n) adam_ratio(omega, beta1 = beta2 = 0.7, eps = 0))), selected there on MNIST "
              "(lr_0, q) = (0.016, 0.75); Adam with bias corrections as in Kingma and Ba, arXiv:1412.6980v9, "
              "Algorithm 1, page 2 (read)",
    "needs_dense": False,
}


def step(state, W, omega, t, info):
    n, b, cfg = info["prob"].n, info["b"], info["cfg"]
    if t == 0:
        state["m"], state["v"] = np.zeros_like(W), np.zeros_like(W)
        info["rec"].note_memory(n * info["prob"].K + 3 * W.size)          # table, mean, m, v
    q = cfg["q"]
    lr = cfg["lr"] * q ** (t * b / n) if q != 1.0 else cfg["lr"]
    return core.gauge(lr * adam_ratio(state, omega, t + 1, BETA1, BETA2, EPS))


def run(prob, cfg, seed, rec):
    return core.saga_run(prob, cfg, seed, rec, step, b=prob.b, order=SPEC["fixed"]["order"],
                         remean=cfg.get("remean", True))
