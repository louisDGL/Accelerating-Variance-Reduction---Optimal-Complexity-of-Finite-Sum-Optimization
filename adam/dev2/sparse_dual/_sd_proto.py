"""Prototype of the lineage sparse_dual (development only): the diagonal shape of _msi_two.py with an implicit
own-row residual. Every option is a cfg key. Not a method file."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEF = {"lr": 1.0, "beta1": 0.9, "beta2": 0.5, "bias": True, "p": 0.5, "imp": 0.0, "wt": "visit", "store": "imp",
       "prec": "diag", "own": "pbar", "trace": False, "newton": 8, "first": 1.0, "remean": True, "eps": 0.0}
LAST = {}


def implicit(P, Pold, rho, iters):
    """D = q - Pold where q = softmax(log P - rho (q - Pold)), rho (m,): Newton on the convex problem in u = rho D."""
    r = rho[:, None]
    lp = np.log(np.maximum(P, 1e-300))
    U = np.zeros_like(P)
    q = P
    for _ in range(iters):
        G = U - r * (q - Pold)
        if np.abs(G).max() < 1e-10:
            break
        a = 1.0 / (1.0 + r * q)
        AG = a * G
        Aq = a * q
        den = Aq.sum(1, keepdims=True)
        U = U - (AG + r * Aq * (q * AG).sum(1, keepdims=True) / den)
        Z = lp - U
        Z -= Z.max(1, keepdims=True)
        E = np.exp(Z)
        q = E / E.sum(1, keepdims=True)
    if iters == 1:
        return U / np.maximum(r, 1e-300)
    return q - Pold


def run(prob, cfg, seed, rec):
    o = dict(DEF); o.update(cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr, b1, b2, p, bias = float(o["lr"]), float(o["beta1"]), float(o["beta2"]), float(o["p"]), o["bias"]
    beta = float(o["imp"])
    rows2, colrms = prob.feature_stats()
    W, m, v = np.zeros((K, d)), np.zeros((K, d)), np.zeros((K, d))
    R, Gbar = np.zeros((n, K)), np.zeros((K, d))
    c0 = (K - 1.0) / K ** 2
    Cd, Dg = np.full((n, K), c0), np.tile(colrms ** 2 * c0, (K, 1))
    c1 = c0 * K * rows2.mean()                       # sum_i c_i |x_i|^2 / n, all classes
    stream = core.batches(prob, seed, b, "rr")
    P = None
    t = pos = 0
    tr = []
    period = max(1, round(n / b))
    vv = o["prec"]
    while not rec.stop and rec.room(b):
        idx = next(stream); nb = len(idx)
        if pos >= n: pos = 0
        u = n - pos
        cur = prob.residuals(W, idx)
        old = R[idx]
        # weight of one row in the step
        if o["wt"] == "visit": w = u / n / nb
        elif o["wt"] == "sag": w = 1.0 / n
        elif o["wt"] == "vs": w = u / n / nb + 1.0 / n
        elif o["wt"] == "half": w = max(0.5, u / n) / nb
        else: w = float(o["wt"]) / nb
        if beta > 0 or o["trace"]:
            if vv == "scalar" or P is None:
                pb = 1.0 / lam ** (1.0 if vv == "scalar" else p)
                if vv != "scalar":
                    P0 = 1.0 / (Dg + lam) ** p
                    pb = float((Dg * P0).sum()) / c1
            elif o["own"] == "pbar":
                pb = float((Dg * P).sum()) / c1       # curvature-weighted mean of x_i^T P x_i / |x_i|^2: free
            else:
                pb = 1.0 / lam ** p
            ref = {"w": w, "total": 1.0 / n / lam / lr / pb if lr * pb > 0 else 0}["w"]
            rho = lr * ref * pb * rows2[idx]
            if o["trace"] and t % max(1, period // 8) == 0:
                Pr = prob.probabilities(cur, idx)
                h = 1 - (Pr * Pr).sum(1)
                x = rho * h
                tr.append([prob.grads / n, pb * lam ** p, float(np.median(x)), float(np.quantile(x, .9)), float(x.max()), float(np.median(rho))])
        if beta > 0:
            Pr = prob.probabilities(cur, idx)
            D = implicit(Pr, Pr - (cur - old), beta * rho, int(o["newton"]))
        else:
            D = cur - old
        new = old + D if o["store"] == "imp" else cur
        dl = prob.backproject(D, idx)
        g = Gbar + lam * W + w * dl
        Gbar += (dl if o["store"] == "imp" else prob.backproject(cur - old, idx)) / n
        R[idx] = new
        Pn = prob.probabilities(new, idx)
        cn = Pn * (1 - Pn)
        Dg += prob.backproject(cn - Cd[idx], idx, squared=True) / n
        c1 += float(((cn - Cd[idx]).sum(1) * rows2[idx]).sum()) / n
        Cd[idx] = cn
        pos += nb
        t += 1
        m *= b1; m += (1 - b1) * g
        mh = m / (1 - b1 ** t) if bias and b1 > 0 else m
        if vv == "scalar":
            W -= lr / lam * mh
        else:
            v *= b2; v += (1 - b2) * Dg
            vh = v / (1 - b2 ** t) if b2 > 0 else v
            P = 1.0 / (np.maximum(vh, 0) + lam) ** p
            S = lr * mh * P
            core.gauge(S)
            W -= S
        if t % (period * core.REMEAN_PASSES) == 0:
            Gbar[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    LAST.clear(); LAST["trace"] = tr
    return W
