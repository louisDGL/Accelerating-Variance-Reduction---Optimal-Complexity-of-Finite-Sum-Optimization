"""Engine of three published step laws without a tuned step, written from the papers by the lineage stepfree
(second round of the Adam study, 23 Dec 2026). Not a method file. Each formula was read on a rendered page of the
PDF (page given). All three run on the minibatch gradient of F (data term + (lam/2)|W|^2, the regularizer is part of
the loss: no decoupled weight decay), batches of the common stream core.batches(prob, seed, prob.b) ("iid"); no
table, no variance reduction, no gauge projection; W_0 = 0.

prodigy   Mishchenko and Defazio, "Prodigy: An Expeditiously Adaptive Parameter-Free Learner", arXiv:2306.06101,
          Algorithm 3 "Prodigy (Adam version)", page 6:
              m_{k+1} = beta1 m_k + (1 - beta1) d_k g_k
              v_{k+1} = beta2 v_k + (1 - beta2) d_k^2 g_k^2
              r_{k+1} = sqrt(beta2) r_k + (1 - sqrt(beta2)) gamma_k d_k^2 <g_k, x_0 - x_k>
              s_{k+1} = sqrt(beta2) s_k + (1 - sqrt(beta2)) gamma_k d_k^2 g_k
              dhat_{k+1} = r_{k+1} / |s_{k+1}|_1,     d_{k+1} = max(d_k, dhat_{k+1})
              x_{k+1} = x_k - gamma_k d_k m_{k+1} / (sqrt(v_{k+1}) + d_k eps)
          defaults d_0 = 1e-6, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, "gamma_k (default 1 with cosine annealing)".
          No bias correction in Algorithm 3. The cosine law is not written in the paper; the usual one is used:
          gamma_k = gamma (1 + cos(pi k / T)) / 2 for k < T, T = `horizon` passes; the run ends at k = T.
dog       Ivgi, Hinder and Carmon, "DoG is SGD's Best Friend: A Parameter-Free Dynamic Step Size Schedule",
          arXiv:2302.12022, Section 3.1, page 5: x_{t+1} = x_t - eta_t g_t,
              eta_t = rbar_t / sqrt(G_t),  rbar_t = max(max_{k<=t} |x_k - x_0|, r_eps),  G_t = sum_{k<=t} |g_k|^2,
          r_eps = alpha (1 + |x_0|) with alpha = 1e-4 (Section 4.1, page 10); the iterate that the analysis bounds is
          the weighted average xbar_t = sum_{k<t} rbar_k x_k / sum_{k<t} rbar_k (equation (2), page 5): it is the
          iterate reported to the recorder (switch "average": False reports x_t).
sfadam    Defazio, Yang, Mehta, Mishchenko, Khaled and Cutkosky, "The Road Less Scheduled", arXiv:2405.15682,
          Algorithm 1 "Schedule-Free AdamW", page 13:
              y_t = (1 - beta1) z_t + beta1 x_t,      g_t = gradient at y_t
              v_t = beta2 v_{t-1} + (1 - beta2) g_t^2
              gamma_t = gamma sqrt(1 - beta2^t) min(1, t / T_warmup)
              z_{t+1} = z_t - gamma_t g_t / (sqrt(v_t) + eps) - gamma_t lambda y_t
              c_{t+1} = gamma_t^2 / sum_{i<=t} gamma_i^2,   x_{t+1} = (1 - c_{t+1}) x_t + c_{t+1} z_{t+1}
          with lambda = 0 here (the regularizer is in the loss), beta1 = 0.9 and beta2 = 0.95 (the paper's convex
          experiments, Appendix G.1, page 30: read in the extracted text of the PDF, not on the rendered page),
          eps = 1e-8 (Adam's; the paper's table does not give it). The iterate reported is x_t (the returned one).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402


def run_prodigy(prob, cfg, seed, rec, fixed):
    n, b, lam = prob.n, prob.b, prob.lam
    b1, b2, eps, d = fixed["beta1"], fixed["beta2"], fixed["eps"], fixed["d0"]
    gamma, T = float(cfg["gamma"]), max(1, int(round(float(cfg["horizon"]) * n / b)))
    sb2 = math.sqrt(b2)
    W = np.zeros((prob.K, prob.d))
    m, v, s = np.zeros_like(W), np.zeros_like(W), np.zeros_like(W)
    r = 0.0
    rec.note_memory(3 * W.size)
    stream = core.batches(prob, seed, b)
    k = 0
    while not rec.stop and rec.room(b) and k < T:
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        gk = gamma * 0.5 * (1.0 + math.cos(math.pi * k / T))
        m *= b1
        m += (1 - b1) * d * g
        v *= b2
        v += (1 - b2) * d * d * g * g
        r = sb2 * r + (1 - sb2) * gk * d * d * float(-np.vdot(g, W))        # <g_k, x_0 - x_k>, x_0 = 0
        s *= sb2
        s += (1 - sb2) * gk * d * d * g
        W -= gk * d * m / (np.sqrt(v) + d * eps)                            # d_k of this iteration
        s1 = float(np.abs(s).sum())
        if s1 > 0:
            d = max(d, r / s1)
        k += 1
        rec.after_update(W)
    return W


def run_dog(prob, cfg, seed, rec, fixed):
    n, b, lam = prob.n, prob.b, prob.lam
    W = np.zeros((prob.K, prob.d))
    rbar = float(cfg["alpha"]) * (1.0 + 0.0)                                # r_eps = alpha (1 + |x_0|), x_0 = 0
    G = 0.0
    avg = bool(fixed["average"])
    Wbar, wsum = np.zeros_like(W), 0.0
    rec.note_memory(W.size if avg else 0)
    stream = core.batches(prob, seed, b)
    while not rec.stop and rec.room(b):
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        rbar = max(rbar, float(np.linalg.norm(W)))                          # max_{k<=t} |x_k - x_0|  v  r_eps
        G += float(np.vdot(g, g))
        if avg:                                                             # xbar_{t+1} = sum_{k<=t} rbar_k x_k / sum
            wsum += rbar
            Wbar += (rbar / wsum) * (W - Wbar)
        if G > 0:
            W -= (rbar / math.sqrt(G)) * g
        rec.after_update(Wbar if avg else W)
    return Wbar if avg else W


def run_sfadam(prob, cfg, seed, rec, fixed):
    n, b, lam = prob.n, prob.b, prob.lam
    b1, b2, eps = fixed["beta1"], fixed["beta2"], fixed["eps"]
    gamma, Tw = float(cfg["lr"]), float(cfg["warmup"]) * n / b
    x = np.zeros((prob.K, prob.d))
    z, v = np.zeros_like(x), np.zeros_like(x)
    rec.note_memory(2 * x.size)
    stream = core.batches(prob, seed, b)
    t, ssum = 0, 0.0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        t += 1
        y = (1 - b1) * z + b1 * x
        g = prob.backproject(prob.residuals(y, idx), idx) / len(idx) + lam * y
        v *= b2
        v += (1 - b2) * g * g
        gt = gamma * math.sqrt(1 - b2 ** t) * (min(1.0, t / Tw) if Tw > 0 else 1.0)
        z -= gt * g / (np.sqrt(v) + eps)
        ssum += gt * gt
        c = gt * gt / ssum
        x += c * (z - x)
        rec.after_update(x)
    return x
