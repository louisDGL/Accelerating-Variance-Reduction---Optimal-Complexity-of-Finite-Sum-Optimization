"""Engine _zm_pub2.py of the lineage zoo_momentum (round 2): Adan with the INITIAL VALUES OF THE PAPER. Not a method
file (no SPEC). Development code (protocol, Amendments 4 to 6).

Why. The engine _zm_pub.py (round 1, law "adan") starts Adan from m = v = n = 0 and says that the paper gives no
initial values. Read again on the rendered PDF (Xie et al., arXiv:2208.06677v5, page 5, Algorithm 1 and the line
under it): "we set m_0 = g_0, v_0 = 0, v_1 = g_1 - g_0, and n_0 = g_0^2". This file implements Algorithm 1 with
these values; everything else is the law "adan" of _zm_pub.py (constants b1 = 0.02, b2 = 0.08, b3 = 0.01 in the
paper's convention, weight of the NEW term; eps = 1e-8 (the paper gives none); no restart; the protocol's schedule
of adam.py, eta_k = lr_0 / (1 + k / t_0), t_0 = n / b; the ridge term is part of the objective (lambda_k = 0)).

Algorithm 1 of the paper (page 5), k = 0, 1, ...:
    g_k the stochastic gradient at theta_k;
    m_k = (1 - b1) m_{k-1} + b1 g_k;  v_k = (1 - b2) v_{k-1} + b2 (g_k - g_{k-1});
    n_k = (1 - b3) n_{k-1} + b3 [g_k + (1 - b2)(g_k - g_{k-1})]^2;
    theta_{k+1} = theta_k - eta_k / (sqrt(n_k) + eps) o (m_k + (1 - b2) v_k);
with m_0 = g_0, v_0 = 0, n_0 = g_0^2 at k = 0 and v_1 = g_1 - g_0 at k = 1 (the line under Algorithm 1).
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
sys.path.insert(0, os.path.dirname(_HERE))
import core  # noqa: E402
import _zm_pub  # noqa: E402


def run_adan_paper(prob, cfg, seed, rec):
    c = _zm_pub.CONST["adan"]
    b1, b2, b3, eps = c["beta1"], c["beta2"], c["beta3"], c["eps"]
    n, b, lam = prob.n, prob.b, prob.lam
    lr0, t0 = float(cfg["lr"]), n / b
    W = np.zeros((prob.K, prob.d))
    rec.note_memory(4 * W.size)
    stream = core.batches(prob, seed, b)
    m = v = nn = gp = None
    k = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        lr = lr0 / (1.0 + k / t0)
        if k == 0:                                     # m_0 = g_0, v_0 = 0, n_0 = g_0^2
            m, v, nn = g.copy(), np.zeros_like(g), g * g
        else:
            dg = g - gp
            m *= (1 - b1)
            m += b1 * g
            if k == 1:                                 # v_1 = g_1 - g_0
                v[...] = dg
            else:
                v *= (1 - b2)
                v += b2 * dg
            u = g + (1 - b2) * dg
            nn *= (1 - b3)
            nn += b3 * u * u
        W -= lr * (m + (1 - b2) * v) / (np.sqrt(nn) + eps)
        gp = g
        k += 1
        rec.after_update(W)
    return W
