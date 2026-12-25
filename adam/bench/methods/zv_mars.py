"""zv_mars: MARS-AdamW, exact form (Yuan, Liu, Wu, Zhou, Gu, "MARS: Unleashing the Power of Variance Reduction for
Training Large Models", arXiv:2411.10438v4), a published variance-reduced variant of Adam, written for the
benchmark of the Adam study by the lineage zoo_vr (protocol, Amendment 6, A6.2). Role "published".

Read on the HTML rendering of v4 (arxiv.org/html/2411.10438, fetched on 23 Dec 2026), Algorithm 2 (MARS-AdamW) and
Eqs. (3.9) to (3.12), Remark 3.3, Appendices E.4 and E.5:

    c_t = grad f(x_t, xi_t) + gamma_t beta1/(1 - beta1) (grad f(x_t, xi_t) - grad f(x_{t-1}, xi_t))   (line 4)
    if ||c_t||_2 > 1:  c~_t = c_t / ||c_t||_2   else  c~_t = c_t                                       (line 5)
    m_t = beta1 m_{t-1} + (1 - beta1) c~_t                                                             (line 6)
    v_t = beta2 v_{t-1} + (1 - beta2) c~_t^2                                                           (line 7)
    m^_t = m_t/(1 - beta1^t),  v^_t = v_t/(1 - beta2^t)                                                (line 8)
    x_{t+1} = x_t - eta_t (m^_t/(sqrt(v^_t) + eps) + lambda x_t)                                       (line 9)

Exact MARS evaluates the gradient of the batch xi_t at two iterates (Remark 3.3: "calculate the stochastic gradient
twice"): 2|B| gradients are charged per update (|B| at the first update). Constants of the paper: (beta1, beta2) =
(0.95, 0.99) and gamma = 0.025 (Appendix E.4: "we fix (beta1, beta2) = (0.95, 0.99) and gamma = 0.025 for MARS
models"; E.5: "0.025 is the best gamma ... we used gamma = 0.025 for other experiments").

Adaptations (ours, stated): the objective already contains the ridge term, so the decoupled weight decay lambda is 0
and grad f is the minibatch gradient of F (data term + lam W); the norm of line 5 is the Frobenius norm of the K x d
array; eps = 1e-8 (the value is not in the part of the paper read: the default of AdamW is used); the step schedule
is the one the protocol fixes for minibatch Adam (adam.py: eta_t = lr / (1 + t/t_0), t_0 = n/b updates; the paper
uses cosine or multi-step schedules on deep networks); batches: the common stream core.batches (iid).
Tuned (two): lr (log box centred on 1e-3, as adam.py) and gamma (log box centred on 0.1: coarse values 0.025, 0.1,
0.4, so the paper's value is in the box; gamma = 1 would be STORM's recursion with 1 - a = beta1).
Default rule: lr = 1e-3, gamma = 0.025 (the paper's gamma and Adam's default step). Dense and sparse data.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BETA1, BETA2, EPS = 0.95, 0.99, 1e-8

SPEC = {
    "name": "zv_mars",
    "hypers": {"lr": {"center": 1e-3, "kind": "log"}, "gamma": {"center": 0.1, "kind": "log"}},
    "fixed": {"beta1": BETA1, "beta2": BETA2, "eps": EPS, "clip": 1.0, "weight_decay": 0.0,
              "schedule": "lr_0 / (1 + t / t_0), t_0 = n/b updates", "order": "iid", "form": "exact (2|B| per update)"},
    "default": lambda prob: {"lr": 1e-3, "gamma": 0.025},
    "source": "Yuan et al., MARS, arXiv:2411.10438v4, Algorithm 2 and Eqs. (3.9)-(3.12), Remark 3.3, Appendices E.4 "
              "and E.5 (HTML rendering read); schedule of adam.py (protocol Section 6, item 12)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec, approx=False):
    n, b, lam = prob.n, prob.b, prob.lam
    lr0, gam, t0 = float(cfg["lr"]), float(cfg["gamma"]), n / b
    W = np.zeros((prob.K, prob.d))
    m, v = np.zeros_like(W), np.zeros_like(W)
    Wprev = None
    gprev = None
    rec.note_memory(4 * W.size)
    stream = core.batches(prob, seed, b)
    t = 0
    coef = gam * BETA1 / (1.0 - BETA1)
    while not rec.stop and rec.room(b):
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        if t == 0:
            c = g
        elif approx:                                   # MARS-approx: the previous batch at the previous iterate
            c = g + coef * (g - gprev)
        else:                                          # exact MARS: the same batch at the previous iterate
            if not rec.room(len(idx)):
                break
            gp = prob.backproject(prob.residuals(Wprev, idx), idx) / len(idx) + lam * Wprev
            c = g + coef * (g - gp)
        nc = float(np.linalg.norm(c))
        if nc > 1.0:
            c = c / nc
        lr = lr0 / (1.0 + t / t0)
        t += 1
        m *= BETA1
        m += (1 - BETA1) * c
        v *= BETA2
        v += (1 - BETA2) * c * c
        Wprev = W.copy()
        gprev = g
        W -= lr * (m / (1 - BETA1 ** t)) / (np.sqrt(v / (1 - BETA2 ** t)) + EPS)
        rec.after_update(W)
    return W
