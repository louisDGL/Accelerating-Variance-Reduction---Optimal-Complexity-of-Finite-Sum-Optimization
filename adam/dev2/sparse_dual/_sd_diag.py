"""Engine of the lineage sparse_dual (second round, development; not a method file): diagonal Adam fed by a table,
with the influence of each row on its own residual treated implicitly (what dual coordinate methods do).

    p_i      = softmax(W_t x_i) for the rows i of the batch B_t (the next rows of a fresh permutation per pass)
    rho_i    = own lr (u_t/n)(1/|B_t|) pbar_t |x_i|^2          influence of the row on its own logits through this step
    q_i      : q_i - T_i = (I + rho_i H_i)^(-1) (p_i - T_i),   H_i = diag(p_i) - p_i p_i^T  (closed form: diagonal +
               rank one), T_i = the entry of the table; it is the Newton step for q = softmax(W_t x_i - rho_i (q - T_i)),
               the probabilities of the row AFTER its own correction has moved its own logits
    g_t      = Gbar + lam W_t + (u_t/n)(1/|B_t|) sum_{i in B_t} (q_i - T_i) x_i^T;    then T_i <- q_i, Gbar follows
    m_t      = beta1 m_{t-1} + (1 - beta1) g_t                                        Adam's first moment
    V_t      = beta2 V_{t-1} + (1 - beta2) S_t                                        Adam's second moment, S below
    W_{t+1}  = W_t - lr m^_t / (V^_t + lam)^expo                                      Adam's step, lam in place of eps

The table holds residuals r = p - onehot(y) and starts at zero (no initial pass); Gbar = R^T X / n; u_t = rows not
yet visited in the running pass (visit weight, lineage design_adam_sparse). S_t (second "curv") = the diagonal of
(1/n) sum_i (diag(p) - p p^T) (x) x_i x_i^T at the table points (the second moment of the per-sample gradient with the
label drawn from the model = the diagonal of the Hessian; a row not written yet counts at p = 1/K): free, exact.
pbar_t = <S_t, P_t> / mean_i(tr(H_i) |x_i|^2), P_t = (V^_t + lam)^(-expo): the mean of x_i^T P x_i / |x_i|^2 over rows
and classes weighted by curvature; free. The fixed point is unchanged by rho (p_i = T_i gives q_i = p_i).

own = 0 is the explicit method (msi_half_v2's diagonal shape). second "grad2", estimator "minibatch", eps, schedule "inv",
gauge False: PLAIN_ADAM = adam.py (checked). own_iters > 1: more Newton steps on the equation of q (ablation).
store "explicit": the table receives p_i while the step uses q_i (ablation: destroys the method)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEFAULTS = {"estimator": "visit", "second": "curv", "own": 1.0, "own_iters": 1, "store": "implicit", "expo": 0.5,
            "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "schedule": "const", "gauge": True}
PLAIN_ADAM = {"estimator": "minibatch", "second": "grad2", "own": 0.0, "expo": 0.5, "beta1": 0.9, "beta2": 0.999,
              "bias": True, "eps": 1e-8, "schedule": "inv", "gauge": False}
LAST = {}


def damped(P, T, rho, iters=1):
    """D = q - T: `iters` Newton steps from u = 0 for u = rho (softmax(log P - u) - T), u = rho D (the stationarity
    of a strongly convex function of u); iters = 1: (I + rho (diag P - P P^T))^(-1) (P - T), Sherman-Morrison."""
    r = rho[:, None]
    a = 1.0 / (1.0 + r * P)
    aq = a * P
    aG = a * (P - T)
    D = aG + r * aq * (P * aG).sum(axis=1, keepdims=True) / aq.sum(axis=1, keepdims=True)
    if iters <= 1:
        return D
    lp = np.log(np.maximum(P, 1e-300))
    U, q = r * D, P
    for _ in range(iters - 1):
        Z = lp - U
        Z -= Z.max(axis=1, keepdims=True)
        q = np.exp(Z)
        q /= q.sum(axis=1, keepdims=True)
        a = 1.0 / (1.0 + r * q)
        aG, aq = a * (U - r * (q - T)), a * q
        U = U - (aG + r * aq * (q * aG).sum(axis=1, keepdims=True) / aq.sum(axis=1, keepdims=True))
    Z = lp - U
    Z -= Z.max(axis=1, keepdims=True)
    q = np.exp(Z)
    q /= q.sum(axis=1, keepdims=True)
    return q - T


def step_rule(prob, c=2.0, expo=0.5):
    """lr such that a row of mean squared norm has rho = c at the first batch of a pass, P taken at W_0 = 0:
    lr = c b / (pbar_0 mean |x|^2). Free (prob.feature_stats: no charge, its time counts)."""
    rows2, colrms = prob.feature_stats()
    D0 = colrms ** 2 * ((prob.K - 1.0) / prob.K ** 2)
    pbar = float((D0 * (D0 + prob.lam) ** -expo).sum()) / float(D0.sum())
    return c * prob.b / (pbar * float(rows2.mean()))


def run_diag(prob, cfg, seed, rec, opts):
    o = dict(DEFAULTS)
    for k, v_ in list(opts.items()) + [(k[1:], x) for k, x in cfg.items() if k.startswith("_")]:
        if k not in DEFAULTS:
            raise KeyError(k)
        o[k] = v_
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr, b1, b2, p = float(cfg["lr"]), float(o["beta1"]), float(o["beta2"]), float(o["expo"])
    eps, own, bias = float(o["eps"]), float(o["own"]), bool(o["bias"])
    table, curv = o["estimator"] == "visit", o["second"] == "curv"
    W, m, v = np.zeros((K, d)), np.zeros((K, d)), np.zeros((K, d))
    mem = 3 * K * d
    if table:
        R, Gbar = np.zeros((n, K)), np.zeros((K, d))
        rows2, colrms = prob.feature_stats()
        c0 = (K - 1.0) / (K * K)
        C, S = np.full((n, K), c0), np.tile(colrms ** 2 * c0, (K, 1))
        tr = float(S.sum())                            # mean_i tr(H_i) |x_i|^2
        pbar = float((S * (S + lam) ** -p).sum()) / tr
        mem += 2 * n * K + 2 * K * d + n
    rec.note_memory(mem)
    stream = core.batches(prob, seed, b, "rr" if table else "iid")
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    t = pos = 0
    while not rec.stop and rec.room(b):
        idx = next(stream)
        nb = len(idx)
        cur = prob.residuals(W, idx)
        if table:
            if pos >= n:
                pos = 0
            w = (n - pos) / n / nb                     # weight of a row in g_t
            old = R[idx]
            new = cur
            if own > 0:
                P = prob.probabilities(cur, idx)
                rho = (own * lr * w * pbar) * rows2[idx]
                new = old + damped(P, P - (cur - old), rho, int(o["own_iters"]))
            dl = prob.backproject(new - old, idx)
            g = Gbar + lam * W + w * dl
            if own > 0 and o["store"] == "explicit":
                new = cur
                dl = prob.backproject(new - old, idx)
            Gbar += dl / n
            R[idx] = new
            Q = prob.probabilities(new, idx)
            cn = Q * (1.0 - Q)
            S += prob.backproject(cn - C[idx], idx, squared=True) / n
            tr += float((cn - C[idx]).sum(axis=1) @ rows2[idx]) / n
            C[idx] = cn
            pos += nb
        else:
            g = prob.backproject(cur, idx) / nb + lam * W
        eta = lr / (1.0 + t / (n / b)) if o["schedule"] == "inv" else lr
        t += 1
        m *= b1
        m += (1 - b1) * g
        mh = m / (1 - b1 ** t) if (bias and b1 > 0) else m
        v *= b2
        if curv:
            v += (1 - b2) * np.maximum(S, 0.0)
        else:
            v += (1 - b2) * g * g
        vh = v / (1 - b2 ** t) if (bias and b2 > 0) else v
        if curv:
            vh = vh + lam
        den = np.sqrt(vh) if p == 0.5 else vh ** p
        step = eta * mh / (den + eps)
        if o["gauge"]:
            core.gauge(step)
        W -= step
        if table:
            pbar = float((S / den).sum()) / max(tr, 1e-300)
            if t % period == 0:                        # drift control, as core.saga_run (not charged)
                Gbar[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t})
    return W
