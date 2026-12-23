"""Clipped ADOPT on minibatch gradients, faithful to its paper, lineage zoo_momentum (round 2 of the Adam study,
protocol Amendment 6, A6.2: a published variant of Adam added to the methods to beat). Self-contained (no engine).

Source: Taniguchi et al., "ADOPT: Modified Adam Can Converge with Any beta2 with the Optimal Rate", arXiv:2411.02853v3,
Algorithm 2 (clipped ADOPT), Section 4, read on the HTML rendering, with the recommended constants of Table 5
(Appendix D): beta1 = 0.9, beta2 = 0.9999, eps = 1e-6, clipping value c_t = t^(1/4); Eq. (16): Clip(a, c)_i =
min(max(a_i, -c), c). Updates (t = 1, 2, ...; v_0 = g_0 o g_0 from a first batch, charged, no update; m_0 = 0):
    m_t = beta1 m_{t-1} + (1 - beta1) Clip(g_t / max(sqrt(v_{t-1}), eps), c_t)
    theta_t = theta_{t-1} - alpha_t m_t
    v_t = beta2 v_{t-1} + (1 - beta2) g_t o g_t
(The page's text rendering drops the square root in max{v, eps}; Eq. (13) of Section 3.2 has sqrt(v + eps^2), of
which max(sqrt(v), eps) is the paper's practical substitute.) The unclipped Algorithm 1 is zm_adopt.py; it diverges
on the datasets where a feature is absent from the first batch (v_0 = 0 there): the clip bounds that first step.

Step schedule: the protocol's schedule of adam.py, alpha_t = lr_0 / (1 + t / t_0), t_0 = n / b updates (protocol,
Section 6, item 12). Tuned: lr_0, box centred on 1e-3 (Adam's default alpha; the paper gives no single default).
Default rule: lr_0 = 1e-3. No variance reduction, no gauge projection, no bias correction (none in Algorithm 2).
Label: published. Charged: b gradients per update and one batch at the start; no matrix pass."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BETA1, BETA2, EPS = 0.9, 0.9999, 1e-6

SPEC = {
    "name": "zm_adopt_clip",
    "hypers": {"lr": {"center": 1e-3, "kind": "log"}},
    "fixed": {"beta1": BETA1, "beta2": BETA2, "eps": EPS, "clip": "t^(1/4)", "law": "adopt_clip",
              "schedule": "lr_0 / (1 + t / t_0), t_0 = n/b updates", "order": "iid"},
    "default": lambda prob: {"lr": 1e-3},
    "source": "Taniguchi et al., arXiv:2411.02853v3, Algorithm 2 (Section 4), Eq. (16), Table 5 of Appendix D (read on "
              "the HTML rendering); schedule of the protocol (Section 6, item 12) as adam.py",
    "needs_dense": False,
    "targets": [1e-3],
    "role": "published",
}


def run(prob, cfg, seed, rec):
    n, b, lam = prob.n, prob.b, prob.lam
    lr0, t0 = float(cfg["lr"]), n / b
    W = np.zeros((prob.K, prob.d))
    rec.note_memory(2 * W.size)
    stream = core.batches(prob, seed, b)
    if rec.stop or not rec.room(b):
        return W
    idx = next(stream)
    g0 = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
    v = g0 * g0
    m = np.zeros_like(W)
    t = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        lr = lr0 / (1.0 + t / t0)
        t += 1
        c = t ** 0.25
        m *= BETA1
        m += (1 - BETA1) * np.clip(g / np.maximum(np.sqrt(v), EPS), -c, c)
        W -= lr * m
        v *= BETA2
        v += (1 - BETA2) * g * g
        rec.after_update(W)
    return W
