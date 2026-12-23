"""zv_vradam: VRADAM, the variance-reduced version of Adam of Wang and Klabjan ("Divergence Results and Convergence of
a Variance Reduced Version of ADAM", arXiv:2210.05607v2), an SVRG estimator inside Adam, written for the benchmark of
the Adam study by the lineage zoo_vr (protocol, Amendment 6, A6.2). Role "published".

Read on the HTML rendering of v2 (arxiv.org/html/2210.05607v2, fetched on 23 Dec 2026), Algorithm 2 (Section 5),
Section 6.2, Appendices A and D:
  outer iteration t = 1, 2, ...: snapshot w~_t, full gradient grad F(w~_t); Option (A) (recommended, Appendix A:
  "we reinitialize the Adam states at the beginning of each outer iteration"): m = v = 0;
  inner k = 1..m:  g_k = grad F_B(w_k) - grad F_B(w~_t) + grad F(w~_t)      (the same minibatch at both points)
                   m_k = beta1 m_{k-1} + (1 - beta1) g_k,   v_k = beta2 v_{k-1} + (1 - beta2) g_k o g_k
                   m~, v~ bias-corrected with 1/(1 - beta^k)  (Option A)
                   w_{k+1} = w_k - alpha_t diag(v~_k + eps)^(-1/2) m~_k
  next snapshot: w_{m+1} (the projection on a ball is not applied in the paper's experiments, nor here).
  Section 6.2: inner loop "about the size of an epoch" (m = n/b); experiments: beta1 = 0.9, beta2 = 0.999, alpha_0
  on a grid, schedules constant, alpha_0/t or alpha_0 gamma^t with gamma in {0.6, 0.8, 0.95}.

Charged as the stored roster charges the SVRG family (README Sections 11 and 12): the published form evaluates the
batch at both points, 2|B| gradients per inner step, plus n per snapshot (the first at W_0). The file
zv_vradam_sr.py keeps the residuals of the snapshot (n K floats) and is charged |B| per inner step (implementation
variant, as lsvrg_sr.py).

Adaptations (ours, stated): eps = 1e-8 inside the root as in Algorithm 2 (the paper does not report its value: Adam's
default); m = round(n/b) inner steps; batches: the common stream core.batches (iid); a run ends when a snapshot no
longer fits in the budget (as lsvrg.py). Tuned (two): alpha_0 (log box centred on 1e-3) and the geometric decay
gamma of alpha_t = alpha_0 gamma^(t-1) per outer iteration (kind log1m centred on 0.8: coarse values 0.6, 0.8, 0.9;
the paper's grid is {0.6, 0.8, 0.95}). Default rule: alpha_0 = 1e-3, gamma = 0.8. Dense and sparse data.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

SPEC = {
    "name": "zv_vradam",
    "hypers": {"lr": {"center": 1e-3, "kind": "log"}, "gamma": {"center": 0.8, "kind": "log1m"}},
    "fixed": {"beta1": BETA1, "beta2": BETA2, "eps": EPS, "option": "A (Adam states reset at each snapshot)",
              "inner": "round(n/b)", "schedule": "alpha_0 gamma^(t-1), t = outer iteration", "order": "iid",
              "snapshot_residuals": "recomputed (2|B| per inner step)"},
    "default": lambda prob: {"lr": 1e-3, "gamma": 0.8},
    "source": "Wang and Klabjan, arXiv:2210.05607v2, Algorithm 2 (Option A), Section 6.2, Appendices A and D (HTML "
              "rendering read)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec, stored=False):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr0, gam = float(cfg["lr"]), float(cfg["gamma"])
    inner = max(1, round(n / b))
    W = np.zeros((K, d))
    stream = core.batches(prob, seed, b)
    rec.note_memory(4 * K * d + (n * K if stored else 0))
    outer, done = 0, False
    while not done and not rec.stop and rec.room(n + b):
        Ws = W.copy()                                       # snapshot
        Rs = prob.full_residuals(Ws)                        # charged n
        Gs = np.ascontiguousarray(prob.full_backproject(Rs)) / n + lam * Ws
        if not stored:
            Rs = None
        alpha = lr0 * gam ** outer
        outer += 1
        m, v = np.zeros_like(W), np.zeros_like(W)           # Option (A)
        for k in range(1, inner + 1):
            if rec.stop:
                break
            idx = next(stream)
            nb = len(idx)
            if not rec.room(nb if stored else 2 * nb):
                done = True
                break
            cur = prob.residuals(W, idx)
            old = Rs[idx] if stored else prob.residuals(Ws, idx)
            g = np.ascontiguousarray(prob.backproject(cur - old, idx)) / nb + lam * (W - Ws) + Gs
            m *= BETA1
            m += (1 - BETA1) * g
            v *= BETA2
            v += (1 - BETA2) * g * g
            W -= alpha * (m / (1 - BETA1 ** k)) / np.sqrt(v / (1 - BETA2 ** k) + EPS)
            rec.after_update(W)
    return W
