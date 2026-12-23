"""Engine of the zoo of published Adam variants on minibatch gradients (lineage zoo_momentum; no SPEC: not a method
file). One loop, `run_pub(prob, cfg, seed, rec, law)`, identical to the loop of adam/bench/methods/adam.py (batches of
the common stream core.batches(prob, seed, prob.b), minibatch gradient of F including lam W, the protocol's schedule
alpha_t = lr_0 / (1 + t / t_0), t = updates already made, t_0 = n / b updates), in which only the moment law changes.
`law = "adam"` is adam.py to the last bit (checked numerically: work/check_pub.py of the private copy).

Every law is the update box of its paper with the paper's constants; where the paper gives a step schedule of its own,
the protocol's schedule above is used instead (so that the only difference to adam.py is the moment law); the
regularizer lam W is part of the gradient and no extra (decoupled) weight decay is added. Read sources:
  nadam      Dozat, "Incorporating Nesterov Momentum into Adam", Stanford CS229 report 2015 (also ICLR 2016 workshop),
             Algorithm 8, page 3 (read on the rendered PDF): mu_t = mu (1 - 0.5 * 0.96^(t/250)), mu = 0.99,
             nu = 0.999, eps = 1e-8 (Section 4, page 3);
             ghat = g / (1 - prod_{i<=t} mu_i); m = mu m + (1 - mu) g; mhat = m / (1 - prod_{i<=t+1} mu_i);
             n = nu n + (1 - nu) g^2; nhat = n / (1 - nu^t); mbar = (1 - mu_t) ghat + mu_{t+1} mhat;
             theta -= eta mbar / (sqrt(nhat) + eps).
  amsgrad    Reddi, Kale, Kumar, ICLR 2018 (arXiv:1904.09237), Algorithm 2, page 5 (read on the rendered PDF):
             m = b1 m + (1 - b1) g; v = b2 v + (1 - b2) g^2; vhat = max(vhat, v); x -= alpha_t m / sqrt(vhat);
             no bias correction, no eps (0/0 counted as 0 here); constant b1 = 0.9 "in practice" (page 5);
             logistic regression on MNIST (page 7): b1 = 0.9, b2 in {0.99, 0.999}, alpha_t = alpha / sqrt(t),
             b = 128. Here b2 = 0.999 (one of the paper's two values) and the protocol's schedule.
  adabelief  Zhuang et al., NeurIPS 2020 (arXiv:2010.07468v5), Algorithm 2, Section 2.1 (read on the HTML rendering):
             m = b1 m + (1 - b1) g; s = b2 s + (1 - b2) (g - m)^2 + eps; mhat = m / (1 - b1^t),
             shat = s / (1 - b2^t); theta -= alpha mhat / (sqrt(shat) + eps); b1 = 0.9, b2 = 0.999, eps = 1e-8,
             alpha = 1e-3 (Section 3, "default parameters of Adam").
  adan       Xie et al., arXiv:2208.06677v5, Algorithm 1, Section III-B (read on the HTML rendering), betas in the
             paper's convention (weight of the NEW term): m = (1 - b1) m + b1 g; v = (1 - b2) v + b2 (g - g_prev);
             n = (1 - b3) n + b3 [g + (1 - b2)(g - g_prev)]^2; theta -= eta (m + (1 - b2) v) / (sqrt(n) + eps);
             b1 = 0.02, b2 = 0.08, b3 = 0.01 (the default of Sections V-B1, V-B2, V-C); no bias correction (Section
             III-A); no restart (not used "in all experiments except Table XXII"); eps: the paper gives no value,
             1e-8 (Adam's) is used; the initial values are not given by the paper: m = v = n = 0 and g_prev = g at
             the first update (the difference is zero there).
  adopt      Taniguchi et al., arXiv:2411.02853v3, Algorithm 1, Section 4 (read on the HTML rendering), constants of
             Table 5 (Appendix D): b1 = 0.9, b2 = 0.9999, eps = 1e-6; vanilla form (Section 5: the experiments use
             Algorithm 1, not the clipped Algorithm 2). v_0 = g_0 o g_0 from a first batch (charged, no update);
             m_1 = g_1 / max(sqrt(v_0), eps); then theta_t = theta_{t-1} - alpha_t m_t;
             v_t = b2 v_{t-1} + (1 - b2) g_t o g_t; m_{t+1} = b1 m_t + (1 - b1) g_{t+1} / max(sqrt(v_t), eps).
  ademamix   Pagliardini, Ablin, Grangier, arXiv:2409.03137v2, Algorithm 1, Section 3 (read on the HTML rendering):
             m1 = b1 m1 + (1 - b1) g; m2 = b3(t) m2 + (1 - b3(t)) g; nu = b2 nu + (1 - b2) g^2;
             m1hat = m1 / (1 - b1^t); nuhat = nu / (1 - b2^t); theta -= eta (m1hat + alpha(t) m2) / (sqrt(nuhat) + eps)
             with alpha(t) = min(t alpha / T, alpha) and
             b3(t) = min(exp(ln(b_start) ln(b3) / ((1 - t/T) ln(b3) + (t/T) ln(b_start))), b3), b_start = b1,
             T_alpha = T_b3 = T = the total number of iterations (here the budget: 100 n / b updates);
             b1 = 0.9, b2 = 0.999, b3 = 0.9999 ("we often use"), alpha = 8 (middle of "alpha in [4, 10] works
             well"), eps = 1e-8.
  lion       Chen et al., arXiv:2302.06675v4, Figure 1 program and Section 2.1 (read on the HTML rendering):
             c = interp(g, m, b1) = (1 - b1) g + b1 m; theta -= lr sign(c); m = (1 - b2) g + b2 m;
             b1 = 0.9, b2 = 0.99 (Section 5); "a suitable learning rate for Lion is typically 3-10x smaller than
             that for AdamW" (Section 5).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

CONST = {
    "adam": {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
    "nadam": {"mu": 0.99, "nu": 0.999, "eps": 1e-8, "mu_decay": 0.96, "mu_period": 250.0},
    "amsgrad": {"beta1": 0.9, "beta2": 0.999},
    "adabelief": {"beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
    "adan": {"beta1": 0.02, "beta2": 0.08, "beta3": 0.01, "eps": 1e-8},
    "adopt": {"beta1": 0.9, "beta2": 0.9999, "eps": 1e-6},
    "ademamix": {"beta1": 0.9, "beta2": 0.999, "beta3": 0.9999, "alpha": 8.0, "eps": 1e-8},
    "lion": {"beta1": 0.9, "beta2": 0.99},
}


def _safe_div(a, b):
    r = np.zeros_like(a)
    np.divide(a, b, out=r, where=b > 0)
    return r


def run_pub(prob, cfg, seed, rec, law):
    c = CONST[law]
    n, b, lam = prob.n, prob.b, prob.lam
    lr0, t0 = float(cfg["lr"]), n / b
    W = np.zeros((prob.K, prob.d))
    st = {}
    nstate = {"adam": 2, "nadam": 2, "amsgrad": 3, "adabelief": 2, "adan": 4, "adopt": 2, "ademamix": 3,
              "lion": 1}[law]
    rec.note_memory(nstate * W.size)
    stream = core.batches(prob, seed, b)
    T_total = 100.0 * n / b                    # AdEMAMix: T = total number of iterations (the budget)
    if law == "adopt":                          # v_0 = g_0 o g_0 from a first batch, no update (charged)
        if rec.stop or not rec.room(b):
            return W
        idx = next(stream)
        g0 = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        st["v"] = g0 * g0
    t = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + lam * W
        lr = lr0 / (1.0 + t / t0)
        t += 1
        if law == "adam":                       # arithmetic of adam.py
            if t == 1:
                st["m"], st["v"] = np.zeros_like(W), np.zeros_like(W)
            m, v = st["m"], st["v"]
            b1, b2 = c["beta1"], c["beta2"]
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            W -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + c["eps"])
        elif law == "nadam":
            mu, nu = c["mu"], c["nu"]
            if t == 1:
                st["m"], st["n"], st["prod"] = np.zeros_like(W), np.zeros_like(W), 1.0
            mu_t = mu * (1.0 - 0.5 * c["mu_decay"] ** (t / c["mu_period"]))
            mu_t1 = mu * (1.0 - 0.5 * c["mu_decay"] ** ((t + 1) / c["mu_period"]))
            prod_t = st["prod"] * mu_t
            prod_t1 = prod_t * mu_t1
            st["prod"] = prod_t
            m, nn = st["m"], st["n"]
            ghat = g / (1.0 - prod_t)
            m *= mu
            m += (1 - mu) * g
            mhat = m / (1.0 - prod_t1)
            nn *= nu
            nn += (1 - nu) * g * g
            nhat = nn / (1.0 - nu ** t)
            mbar = (1.0 - mu_t) * ghat + mu_t1 * mhat
            W -= lr * mbar / (np.sqrt(nhat) + c["eps"])
        elif law == "amsgrad":
            b1, b2 = c["beta1"], c["beta2"]
            if t == 1:
                st["m"], st["v"], st["vh"] = np.zeros_like(W), np.zeros_like(W), np.zeros_like(W)
            m, v, vh = st["m"], st["v"], st["vh"]
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            np.maximum(vh, v, out=vh)
            W -= lr * _safe_div(m, np.sqrt(vh))
        elif law == "adabelief":
            b1, b2, eps = c["beta1"], c["beta2"], c["eps"]
            if t == 1:
                st["m"], st["s"] = np.zeros_like(W), np.zeros_like(W)
            m, s = st["m"], st["s"]
            m *= b1
            m += (1 - b1) * g
            dlt = g - m
            s *= b2
            s += (1 - b2) * dlt * dlt
            s += eps
            W -= lr * (m / (1 - b1 ** t)) / (np.sqrt(s / (1 - b2 ** t)) + eps)
        elif law == "adan":
            b1, b2, b3, eps = c["beta1"], c["beta2"], c["beta3"], c["eps"]
            if t == 1:
                st["m"], st["v"], st["n"] = np.zeros_like(W), np.zeros_like(W), np.zeros_like(W)
                st["gp"] = g.copy()
            m, v, nn = st["m"], st["v"], st["n"]
            dg = g - st["gp"]
            m *= (1 - b1)
            m += b1 * g
            v *= (1 - b2)
            v += b2 * dg
            u = g + (1 - b2) * dg
            nn *= (1 - b3)
            nn += b3 * u * u
            W -= lr * (m + (1 - b2) * v) / (np.sqrt(nn) + eps)
            st["gp"] = g
        elif law == "adopt":
            b1, b2, eps = c["beta1"], c["beta2"], c["eps"]
            v = st["v"]
            gn = g / np.maximum(np.sqrt(v), eps)
            if t == 1:
                st["m"] = gn
            else:
                m = st["m"]
                m *= b1
                m += (1 - b1) * gn
            W -= lr * st["m"]
            v *= b2
            v += (1 - b2) * g * g
        elif law == "ademamix":
            b1, b2, b3, al, eps = c["beta1"], c["beta2"], c["beta3"], c["alpha"], c["eps"]
            if t == 1:
                st["m1"], st["m2"], st["nu"] = np.zeros_like(W), np.zeros_like(W), np.zeros_like(W)
            frac = min(t / T_total, 1.0)
            lb3, lbs = math.log(b3), math.log(b1)
            b3t = min(math.exp(lbs * lb3 / ((1 - frac) * lb3 + frac * lbs)), b3)
            alt = min(t * al / T_total, al)
            m1, m2, nu = st["m1"], st["m2"], st["nu"]
            m1 *= b1
            m1 += (1 - b1) * g
            m2 *= b3t
            m2 += (1 - b3t) * g
            nu *= b2
            nu += (1 - b2) * g * g
            W -= lr * (m1 / (1 - b1 ** t) + alt * m2) / (np.sqrt(nu / (1 - b2 ** t)) + eps)
        elif law == "lion":
            b1, b2 = c["beta1"], c["beta2"]
            if t == 1:
                st["m"] = np.zeros_like(W)
            m = st["m"]
            W -= lr * np.sign(b1 * m + (1 - b1) * g)
            m *= b2
            m += (1 - b2) * g
        else:
            raise ValueError(law)
        rec.after_update(W)
    return W
