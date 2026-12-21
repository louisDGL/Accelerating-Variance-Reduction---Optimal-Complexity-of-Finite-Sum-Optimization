"""Table-based (SAGA) Adam-type methods on the matrix finite sums of muon/lab (agent N2 of the Adam study).

All methods share one loop: the index stream of muon/lab (`vrmuon._draws`, seeded by `np.random.default_rng(seed)`,
independent uniform batches of b distinct indices, or one index at b = 1) and the SAGA table of muon/lab
(`vrmuon.VRMuon(estimator='saga', placement='euclid')`: an n x K table of loss residuals, zbar = rtab^T X / n kept
incrementally and resynchronized every n iterations, regularizer gradient lam W exact). Its stages `pieces` (m, c)
and `commit` (table update at the pre-step point) are called unchanged, so the table, the estimator
omega = zbar + lam W + (1/b) sum_{j in B} (r_j(W) - rtab_j) x_j^T and the gradient accounting are those of the lab.

Methods of this file (`run(prob, method, cfg, seed, passes)`), W <- W - step:
  'adam-vr'      m = beta1 m + (1 - beta1) omega, v = beta2 v + (1 - beta2) omega^2 (entrywise), bias-corrected
                 (Kingma and Ba) unless cfg['bc'] is False, step = lr_t m_hat / (sqrt(v_hat) + eps); eps = 0 is
                 guarded (0/0 -> 0). beta1 = beta2 = 0 is the sign of omega (the paper's sign control).
  'adam-rawv'    as 'adam-vr' but v averages the squares of the RAW minibatch gradient
                 g = (1/b) sum_{j in B} r_j(W) x_j^T + lam W, which does not vanish at W_*.
  'adam-sgd'     plain minibatch Adam (no table): m and v from g (initial cost 0).
  'table-metric' SAGA with a constant step in the diagonal metric (V + delta)^(-p):
                 step = gamma omega * M, M = (V + delta)^(-p) / mean((V + delta)^(-p)) (the metric is normalized to
                 mean one, so gamma = c / R2 is in the units of SAGA's step and only the SHAPE of the metric is
                 tested), V = (1/n) sum_i (r_i x_i^T + lam W)^2 = (R o R)^T (X o X) / n + 2 lam W o zbar + lam^2 W o W
                 (table residuals R, current W: the entrywise second moment of the per-sample gradients that the
                 table holds, ridge included; at W_* it is their variance), delta = delta_rel * mean(V);
                 refresh 'pass' (V recomputed from the table every n / b iterations, frozen in between) or 'inc'
                 ((R o R)^T (X o X) updated with every table write, V recomputed at every step).
  'saga'         step = gamma omega (validation of the loop against muon/lab's SAGA).
  'sign'         step = lr_t sign(omega) (validation; for softmax as vrmuon: center(sign(center(omega)))).
Learning rate of the fixed-length methods: lr_t = lr q^(t b / n) (q = 1: constant), as vrmuon's schedule
'geometric' (lr_t computed from the iteration counter t before the step), times vrmuon's scale max(1, K/d)^(1/2).
Softmax: the gradient of every sample sums to zero over the K rows; as vrmuon does for its sign control, every
estimator is centered over the rows before entering m and v and the step is centered again, so that 1^T W = 0 is
kept (W_0 = 0) and the gauge direction, which only lam controls, is never excited by an entrywise map.

Methods run through muon/lab (`vrmuon.vr_muon`): 'lab-saga' (Euclidean SAGA / damped B-SAGA, gamma, theta),
'lab-recipe' (fixed-length step, map orth in {'svd' (the paper's SAGA-Muon recipe), 'sign'}, geometric cooldown),
'lab-cov' (SAGA in the feature-covariance metric, c_metric, metric_floor, theta).

Output of `run`: dict(passes, rel, status, ...): relative squared distance ||W - W_*||_F^2 / ||W_0 - W_*||_F^2
recorded every max(1, n // (10 b)) iterations (0.1 pass at b = 1, one iteration at b >= n/10), passes = per-sample
gradient evaluations / n (initial full gradient of the table: 1 pass). status: 'ok' (budget spent), 'stop' (rel below
stop_rel), 'diverged' (non-finite or rel > 1e8).
"""
from __future__ import annotations

import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MUON = os.path.join(_ROOT, "muon")
for _p in (_ROOT, _MUON):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lab import vrmuon  # noqa: E402  (muon/lab, read-only)

OWN = ("adam-vr", "adam-rawv", "adam-sgd", "table-metric", "saga", "sign")
LAB = ("lab-saga", "lab-recipe", "lab-cov")
DIVERGE = 1e8


def _center(prob, M):
    return M - M.mean(axis=0, keepdims=True) if prob.loss == "softmax" else M


def _record_every(prob, b):
    return max(1, prob.n // (10 * b))


def run(prob, method, cfg, seed=0, passes=60.0, stop_rel=None, W0=None, D0=None):
    """One run (see the module docstring). cfg: dict of the method's parameters; b = cfg['b']. D0 overrides the
    normalization ||W_0 - W_*||_F^2 of the relative squared distance (needed for runs started at or near W_*)."""
    if method in LAB:
        return _run_lab(prob, method, cfg, seed, passes, stop_rel, W0)
    if method not in OWN:
        raise ValueError(f"unknown method {method!r}")
    n, K, d, lam, X = prob.n, prob.K, prob.d, prob.lam, prob.X
    b = int(cfg["b"])
    W = np.zeros((K, d)) if W0 is None else np.array(W0, dtype=np.float64, copy=True)
    Ws = prob.W_star
    D0 = float(np.vdot(W - Ws, W - Ws)) if D0 is None else float(D0)
    est = "sgd" if method == "adam-sgd" else "saga"
    algo = vrmuon.VRMuon(prob, estimator=est, batch=b, placement="euclid", gamma=1.0)
    st = algo.init_state(W)
    ge = algo.init_cost
    n_iters = int(np.ceil(passes * n / b - ge / b))
    rng = np.random.default_rng(seed)
    rec = _record_every(prob, b)
    scale = max(1.0, K / d) ** 0.5
    soft = prob.loss == "softmax"
    # parameters
    lr = float(cfg.get("lr", 0.0))
    q = float(cfg.get("q", 1.0))
    beta1, beta2 = float(cfg.get("beta1", 0.0)), float(cfg.get("beta2", 0.0))
    eps = float(cfg.get("eps", 0.0))
    bc = bool(cfg.get("bc", True))
    gamma = cfg.get("gamma")
    if gamma is not None:
        gamma = float(gamma)
    adam = method in ("adam-vr", "adam-rawv", "adam-sgd")
    if adam:
        mbuf = np.zeros((K, d))
        vbuf = np.zeros((K, d))
        b1t = b2t = 1.0
    if method == "table-metric":
        p = float(cfg["p"])
        refresh = cfg.get("refresh", "pass")
        delta_rel = float(cfg.get("delta_rel", 1e-6))
        X2 = X * X
        A = (st.rtab * st.rtab).T @ X2 / n
        per_pass = max(1, n // b)
        Mfix = None
    passes_rec, rel_rec = [ge / n], [float(np.vdot(W - Ws, W - Ws)) / D0]
    status = "ok"
    t = 0
    info = {"buf": None, "Sbar": None}
    for B, coin in vrmuon._draws(rng, n, b, n_iters, False, None, "iid"):
        m0, c, aux = algo.pieces(W, st, B, coin)
        g = m0 + c                                   # SAGA estimator (or minibatch gradient for 'adam-sgd')
        if soft:
            g = g - g.mean(axis=0, keepdims=True)
        if adam:
            if method == "adam-rawv":                # raw minibatch gradient at W
                if b == 1:
                    graw = np.outer(aux[0], X[B]) + lam * W
                else:
                    graw = aux.T @ X[B] / b + lam * W
                if soft:
                    graw = graw - graw.mean(axis=0, keepdims=True)
                sq = graw * graw
            else:
                sq = g * g
            mbuf *= beta1
            mbuf += (1.0 - beta1) * g
            vbuf *= beta2
            vbuf += (1.0 - beta2) * sq
            if bc:
                b1t *= beta1
                b2t *= beta2
                mh = mbuf / (1.0 - b1t)
                vh = vbuf / (1.0 - b2t)
            else:
                mh, vh = mbuf, vbuf
            den = np.sqrt(vh)
            if eps > 0.0:
                D = mh / (den + eps)
            else:
                D = np.divide(mh, den, out=np.zeros_like(mh), where=den > 0)
            if soft:
                D = D - D.mean(axis=0, keepdims=True)
            S = (lr * q ** (t * b / n) * scale) * D
        elif method == "table-metric":
            if refresh == "inc" or Mfix is None or t % per_pass == 0:
                V = A + 2.0 * lam * W * st.zbar + (lam * lam) * W * W
                V = np.maximum(V, 0.0)
                Pm = (V + delta_rel * float(V.mean())) ** (-p)
                Mfix = Pm / float(Pm.mean())
            S = gamma * (g * Mfix)
            if soft:
                S = S - S.mean(axis=0, keepdims=True)
        elif method == "saga":
            S = gamma * (m0 + c)
        else:                                        # 'sign'
            D = np.sign(g)
            if soft:
                D = D - D.mean(axis=0, keepdims=True)
            S = (lr * q ** (t * b / n) * scale) * D
        if method == "table-metric":
            Bi = np.atleast_1d(B)
            old = st.rtab[Bi].copy()
        ge += algo.commit(W, st, B, coin, aux, info)
        if method == "table-metric":
            if st.t % algo.resync_every == 0:
                A = (st.rtab * st.rtab).T @ X2 / n
            else:
                new = st.rtab[Bi]
                A += (new * new - old * old).T @ X2[Bi] / n
        W = W - S
        t += 1
        if t % rec == 0 or t == n_iters:
            E = W - Ws
            r = float(np.vdot(E, E)) / D0
            passes_rec.append(ge / n)
            rel_rec.append(r)
            if not np.isfinite(r) or r > DIVERGE:
                status = "diverged"
                break
            if stop_rel is not None and r <= stop_rel:
                status = "stop"
                break
    return dict(passes=np.array(passes_rec), rel=np.array(rel_rec), status=status, W=W, t=t)


def _run_lab(prob, method, cfg, seed, passes, stop_rel, W0):
    n, K, d = prob.n, prob.K, prob.d
    b = int(cfg["b"])
    W = np.zeros((K, d)) if W0 is None else np.array(W0, dtype=np.float64, copy=True)
    D0 = float(np.vdot(W - prob.W_star, W - prob.W_star))
    if method == "lab-saga":
        conf = dict(estimator="saga", placement="euclid", batch=b, gamma=float(cfg["gamma"]),
                    theta=float(cfg.get("theta", 1.0)))
    elif method == "lab-recipe":
        conf = dict(estimator="saga", batch=b, length="const", orth=cfg["orth"], lr=float(cfg["lr"]),
                    schedule="geometric", lr_decay=float(cfg["q"]))
    else:                                            # 'lab-cov'
        conf = dict(estimator="saga", placement="metric", metric_source="cov", batch=b,
                    c_metric=float(cfg["c_metric"]), metric_floor=float(cfg.get("metric_floor", 0.0)),
                    theta=float(cfg.get("theta", 1.0)))
    n_iters = int(np.ceil(passes * n / b - 1.0 * n / b))
    stop = None if stop_rel is None else stop_rel * D0
    res = vrmuon.vr_muon(prob, W, n_iters, seed=seed, stop_dist2=stop, record_every=_record_every(prob, b),
                         max_grad_evals=passes * n, **conf)
    rel = np.asarray(res["dist2_F"], dtype=np.float64) / D0
    pas = np.asarray(res["grad_evals"], dtype=np.float64) / n
    st = res.get("stopped")
    status = "diverged" if (st == "diverged" or not np.isfinite(rel[-1]) or rel[-1] > DIVERGE) else \
        ("stop" if st == "stop_dist2" else "ok")
    return dict(passes=pas, rel=rel, status=status, W=res["W"], t=int(res["iters"][-1]))


def passes_to(res, tol):
    """First recorded number of passes at which rel <= tol (inf if never)."""
    k = np.nonzero(res["rel"] <= tol)[0]
    return float(res["passes"][k[0]]) if len(k) else float("inf")


def summarize(res, tol, budget, tail=20.0):
    """Scalar summary of a run: passes to tol, lowest rel, final rel, median rel over the last `tail` passes."""
    rel, pas = res["rel"], res["passes"]
    fin = np.isfinite(rel)
    out = dict(status=res["status"], passes_to=passes_to(res, tol),
               floor_min=float(np.min(rel[fin])) if fin.any() else float("nan"),
               final=float(rel[-1]),
               end_passes=float(pas[-1]))
    sel = pas >= pas[-1] - tail
    out["tail_median"] = float(np.median(rel[sel])) if res["status"] != "diverged" else float("nan")
    return out
