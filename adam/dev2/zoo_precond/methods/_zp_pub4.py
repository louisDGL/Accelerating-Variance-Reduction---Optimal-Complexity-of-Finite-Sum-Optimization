"""Engine of the zoo_precond lineage, version 4 (no SPEC: not a method file). Identical to _zp_pub2.py (frozen)
except for one more estimator, est "visit_imp" (exploration, 23 Dec 2026, 23:35):
    each update draws b - b//2 rows as the next block of a running permutation (core.batches "rr" with that block
    size) and b//2 rows by independent draws from q_i = alpha/n + (1 - alpha) a_i / sum(a), a_i = |T_i| |x_i| (the
    norm of the stored gradient of row i: residual row times feature norm; alpha = 1/2; q refreshed every
    max(1, round(n/(20 b))) updates; uniform while the table is zero), with
        g_t = Gbar + lam W + (|P| c_P + |I| c_I)/(|P| + |I|),
        c_P = rho_t mean_{i in P} (r_i - T_i) x_i^T   (visit weight of adam_visit, rho_t from the permutation),
        c_I = mean_{k in I} (r_k - T_k) x_k^T / (n q_k)  (importance weights);
    the residuals are requested once for the distinct rows (charged), the table and Gbar are updated for them. The
    batch law is that of tad_floor (lineage design_adam_diag: half permutation, half by stored gradient norms) and of
    the "strat" order of _wcs.py; its combination with visit weights is ours (the rows refreshed by the importance
    half are not counted as visited by rho_t). The row norms come from prob.feature_stats() (no charge, time counted).

Docstring of _zp_pub2.py:

Engine of the zoo_precond lineage, version 2 (no SPEC: not a method file). Identical to _zp_pub.py (which is
frozen: submitted files are immutable) except for one switch of the "soap" algorithm:

    full_threshold  (default 0: off) when rotate is True and K d <= full_threshold, the rotation acts on the
                    flattened K d vector instead of the Kronecker pair (Q_L, Q_R): one factor
                    P = beta2 P + (1 - beta2) vec(g) vec(g)^T (K d x K d), its eigenbasis Q (eigendecomposition after
                    the first update, then one power step and a QR every f updates, as SOAP's Algorithm 4), and Adam
                    run on Q^T vec(g): the full-matrix version of SOAP's rotation (the EMA analogue of full-matrix
                    AdaGrad, Duchi, Hazan, Singer 2011, which SOAP's and Shampoo's papers cite as the structured
                    target; not opened in this session). For K = 2 the gradient lies in the gauge subspace and the
                    full factor equals the Kronecker one up to the class side, so the switch matters for K >= 3.
    beta2_frac      (default None: beta2 as given) when set, beta2 = 1 - b/(beta2_frac n), clipped to
                    [beta2_min, beta2_max] = [0.9, 0.999]: the exponential averages of V and of the factors average
                    over a fixed fraction `beta2_frac` of a pass (horizon 1/(1 - beta2) = beta2_frac n/b updates).

Original docstring of _zp_pub.py follows.

Engine of the zoo_precond lineage (no SPEC: not a method file): published variants of Adam that change the second
moment, written from their papers, and their table-fed versions.

One loop, `run_zp(prob, cfg, seed, rec, opts)`. Every algorithm receives the same gradient g_t (switch "est") and
differs only in how it builds its preconditioner. W is the (K, d) weight matrix of the softmax model (one "layer").

Gradient g_t (switch "est")
    "minibatch"  minibatch gradient of F: backproject(residuals(W, B), B)/|B| + lam W, batches of the common stream
                 core.batches(prob, seed, b, order).
    "visit"      the SAGA table with visit weights of adam_visit (engine _tas.py of the lineage design_adam_sparse,
                 file Q/inbox/...adam_visit/_tas.py, read on 23 Dec 2026): table T of residuals starting at ZERO (no
                 pass charged), a fresh permutation per pass (order "rr"), and
                 g_t = Gbar + lam W + rho_t (1/|B|) sum_{i in B} (r_i(W) - T_i) x_i^T,
                 rho_t = (n - rows of the running pass visited before B)/n; then Gbar += (1/n) sum (r_i - T_i) x_i^T,
                 T_B = r_B. The table mean is recomputed from the table every core.REMEAN_PASSES passes (as _tas.py).

Algorithms (switch "algo"); every constant is in opts (the SPEC["fixed"] of the method file); cfg holds the tuned
values ("lr" and one of "k", "gamma", "eps", "beta2", "q").
    "adam"        Kingma and Ba, Algorithm 1: m, v, bias corrections, W -= lr_t mhat/(sqrt(vhat) + eps).
                  With est "minibatch", order "iid", sched "inv", (0.9, 0.999, 1e-8) it is adam.py to the last bit.
    "adahessian"  Yao et al. (AAAI 2021, arXiv:2006.00719v3), Algorithm 1 and Eqs. (9)-(12), page 7: Hutchinson
                  diagonal D = z o (H z), z Rademacher, one Hessian-vector product per iteration on the minibatch
                  (charged |B| gradients by prob.hess_vec_residuals; Hz includes the exact lam z of the regularizer),
                  spatial averaging with block size 1 (the setting of their recommendation-system experiment, page
                  16; a weight matrix of a linear model has no spatial structure), m_t and v_t of Eq. (12):
                  m_t = bias-corrected EMA of g, v_t = (sqrt(bias-corrected EMA of D o D))^k, theta -= eta m_t/v_t.
                  eps_guard (not printed in Algorithm 1) only guards a division by an exact zero.
    "sophia"      Liu et al. (ICLR 2024, arXiv:2305.14342v4), Algorithm 3 (page 3) with the Gauss-Newton-Bartlett
                  estimator, Algorithm 2: every k steps (t mod k = 1), on a subset of `gnb_frac` of the minibatch
                  (page 10: 240 of 480 for Sophia-G), labels yhat ~ softmax(logits), ghat = gradient of the mean loss
                  with the sampled labels, hhat = |subset| ghat o ghat; h_t = beta2 h_{t-k} + (1 - beta2) hhat;
                  m_t = beta1 m + (1 - beta1) g; theta -= eta_t clip(m_t / max(gamma h_t, eps), 1). The regularizer
                  is part of F, so its exact Hessian lam is added to hhat (the paper decouples weight decay instead).
                  The GNB pass is charged: the residuals of the subset are requested again (|subset| gradients), the
                  cost of the second backward pass with sampled labels (the paper's "5% overhead", page 3).
    "shampoo"     Gupta, Koren, Singer (ICML 2018, arXiv:1802.09568v2), Algorithm 1 (page 3): L_0 = eps I_K,
                  R_0 = eps I_d, L += G G^T, R += G^T G, W -= eta L^(-1/4) Gbar R^(-1/4), with the two adjustments
                  of their experiments (page 13): roots recomputed every `root_every` steps (they used 20 to 100),
                  momentum on the gradient in the step, Gbar = 0.9 Gbar + 0.1 G. A dimension larger than
                  `diag_threshold` uses the diagonal variant (Section 5, page 12: threshold "around 1200";
                  Appendix A, Algorithm 3): R kept as its diagonal eps + sum of the squared columns of G.
    "soap"        Vyas et al. (ICLR 2025, arXiv:2409.11321v2), Algorithm 3 (page 6) with bias corrections (page 7,
                  item 4): M = beta1 M + (1 - beta1) G (original space), G' = Q_L^T G Q_R, M' = Q_L^T M Q_R,
                  V = beta2 V + (1 - beta2) G' o G', N' = Mhat'/(sqrt(Vhat) + eps), W -= eta Q_L N' Q_R^T; then
                  L = bs L + (1 - bs) G G^T, R = bs R + (1 - bs) G^T G (bs = shampoo_beta, None: beta2 as Algorithm
                  3 writes it); every f steps Q <- QR(P Q) (Algorithm 4). First iteration (page 6, item 2): the
                  eigenvectors are initialized by an eigendecomposition; here L and R are first fed with G_1, then
                  eigendecomposed, then the first step is taken (the paper ignores the boundary). A dimension larger
                  than `diag_threshold` keeps the identity rotation (page 7, item 3). `rotate` False: Q_L = Q_R = I,
                  which is Adam (page 7, item 3: "if we fix both Q_L and Q_R to be identity ... we would recover
                  Adam"); with the switches of PLAIN below it is adam.py to the last bit.

Step law (switch "sched"; t = updates already made): "inv" eta_t = lr/(1 + t b/n) (the schedule of adam.py, fixed by
the protocol, Section 6 item 12, for minibatch Adam and SGD), "const" eta_t = lr, "geo" eta_t = lr q^(t b/n).
gauge: True projects the step on 1^T S = 0 (as table_adam.py); False for the published methods.

Charges: |B| gradients per update for the gradient (residuals of the batch); AdaHessian |B| more (Hessian-vector
product); Sophia |subset| more every k updates; nothing else touches the data (the Kronecker factors of Shampoo and
SOAP are built from G, a K x d array, without access to the data: no matrix pass). Memory noted.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

# the documented switch setting that is plain minibatch Adam (adam.py, Kingma and Ba Algorithm 1, protocol schedule)
PLAIN = {"algo": "soap", "rotate": False, "est": "minibatch", "order": "iid", "beta1": 0.9, "beta2": 0.999,
         "eps": 1e-8, "bias": True, "sched": "inv", "gauge": False, "shampoo_beta": None, "freq": 10,
         "diag_threshold": 1200}

DEFAULTS = {"algo": "adam", "rotate": True, "est": "minibatch", "order": "iid", "beta1": 0.9, "beta2": 0.999,
            "eps": 1e-8, "bias": True, "sched": "inv", "gauge": False,
            # adahessian
            "k": 1.0, "eps_guard": 1e-30,
            # sophia
            "gamma": 0.05, "hess_every": 10, "gnb_frac": 0.5, "add_lam": True,
            # shampoo
            "root_every": 50, "momentum": 0.9, "diag_threshold": 1200,
            # soap
            "shampoo_beta": None, "freq": 10, "full_threshold": 0,
            "beta2_frac": None, "beta2_min": 0.9, "beta2_max": 0.999}

LAST = {}


def options(opts, cfg):
    o = dict(DEFAULTS)
    o.update(opts)
    for k, v in cfg.items():
        if k.startswith("_"):
            if k[1:] not in o:
                raise ValueError(f"unknown switch {k}")
            o[k[1:]] = v
    for k in ("k", "gamma", "eps", "beta2"):
        if k in cfg:
            o[k] = float(cfg[k])
    if o["est"] == "visit" and o["order"] != "rr":
        raise ValueError("est 'visit' needs order 'rr'")
    return o


def _inv_root(P, p, floor=0.0):
    """P^(-1/p) for a symmetric positive semi-definite P (eigendecomposition; eigenvalues floored at `floor`)."""
    w, U = np.linalg.eigh(P)
    w = np.maximum(w, floor)
    with np.errstate(divide="ignore"):
        s = np.where(w > 0, w ** (-1.0 / p), 0.0)
    return (U * s) @ U.T


def _eigvecs(P):
    w, U = np.linalg.eigh(P)
    return U[:, ::-1].copy()          # descending eigenvalues (the order does not change the method)


def run_zp(prob, cfg, seed, rec, opts):
    o = options(opts, cfg)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    algo, est = o["algo"], o["est"]
    b1, b2, eps = float(o["beta1"]), float(o["beta2"]), float(o["eps"])
    if o["beta2_frac"] is not None:
        b2 = min(float(o["beta2_max"]), max(float(o["beta2_min"]), 1.0 - b / (float(o["beta2_frac"]) * n)))
    lr0, q = float(cfg["lr"]), float(cfg.get("q", 1.0))
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    W = np.zeros((K, d))
    m, v = np.zeros_like(W), np.zeros_like(W)
    extra = 2 * K * d
    table = est in ("visit", "visit_imp")
    imp = est == "visit_imp"
    if imp:
        xnorm = np.sqrt(prob.feature_stats()[0])
        alpha = 0.5
        bp, bi = b - b // 2, b // 2
        qlaw = np.full(n, 1.0 / n)
        refresh = max(1, round(n / (20 * b)))
    if table:
        T = np.zeros((n, K))
        mean = np.zeros((K, d))
        extra += n * K + K * d
    # algorithm state
    if algo == "shampoo":
        epsS = float(o["eps"])
        L = epsS * np.eye(K)
        Rdiag = d > int(o["diag_threshold"])
        Rm = epsS * np.ones(d) if Rdiag else epsS * np.eye(d)
        Li = np.eye(K)
        Ri = np.ones(d) if Rdiag else np.eye(d)
        extra += 2 * K * K + (2 * d if Rdiag else 2 * d * d)
    if algo == "soap":
        rot = bool(o["rotate"])
        bs = b2 if o["shampoo_beta"] is None else float(o["shampoo_beta"])
        rotR = rot and d <= int(o["diag_threshold"])
        rotL = rot and K <= int(o["diag_threshold"])
        full = rot and K * d <= int(o["full_threshold"])
        if full:
            rotR = False
            Pf = np.zeros((K * d, K * d))
            Qf = np.eye(K * d)
            extra += 2 * (K * d) ** 2
        elif rot:
            L = np.zeros((K, K))
            QL = np.eye(K)
            Rm = np.zeros((d, d)) if rotR else None
            QR = np.eye(d) if rotR else None
            extra += 2 * K * K + (2 * d * d if rotR else 0)
    if algo == "sophia":
        h = np.zeros_like(W)
        extra += K * d
    rec.note_memory(extra)
    period = max(1, round(n / b)) * core.REMEAN_PASSES
    stream = core.batches(prob, seed, (bp if imp else b), o["order"])
    t, pos = 0, 0
    clipped = []
    while not rec.stop and rec.room(b):  # (visit_imp: a batch charges at most b distinct rows)
        idx = next(stream)
        nb = len(idx)
        if imp:
            if t % refresh == 0:
                a = np.sqrt((T * T).sum(axis=1)) * xnorm
                sa = float(a.sum())
                qlaw = alpha / n + (1 - alpha) * a / sa if sa > 0 else np.full(n, 1.0 / n)
                qlaw /= qlaw.sum()
            P = idx
            I = rng.choice(n, bi, p=qlaw)
            U, inv = np.unique(np.concatenate([P, I]), return_inverse=True)
            curU = prob.residuals(W, U)
            dU = curU - T[U]
            dP = dU[inv[:len(P)]]
            dI = dU[inv[len(P):]] * (1.0 / (n * qlaw[I]))[:, None]
            rho = (n - pos) / n
            cP = np.ascontiguousarray(prob.backproject(dP, P)) * (rho / len(P))
            cI = np.ascontiguousarray(prob.backproject(dI, I)) / len(I)
            g = mean + lam * W + (len(P) * cP + len(I) * cI) / (len(P) + len(I))
            mean += np.ascontiguousarray(prob.backproject(dU, U)) / n
            T[U] = curU
            pos += len(P)
            if pos >= n:
                pos = 0
            cur = None
        else:
            cur = prob.residuals(W, idx)
        if imp:
            pass
        elif not table:
            g = prob.backproject(cur, idx) / len(idx) + lam * W
        else:
            old = T[idx]
            delta = np.ascontiguousarray(prob.backproject(cur - old, idx))
            rho = (n - pos) / n
            g = mean + lam * W + (rho / nb) * delta
            mean += delta / n
            T[idx] = cur
            pos += nb
            if pos >= n:
                pos = 0
        if o["sched"] == "inv":
            lr = lr0 / (1.0 + t / (n / b))
        elif o["sched"] == "geo":
            lr = lr0 * q ** (t * b / n) if q != 1.0 else lr0
        else:
            lr = lr0
        t += 1
        if algo == "adam":
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            step = lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        elif algo == "adahessian":
            z = rng.integers(0, 2, size=W.shape).astype(np.float64) * 2.0 - 1.0
            Hz = np.ascontiguousarray(prob.backproject(prob.hess_vec_residuals(W, z, idx, R=cur), idx)) / nb + lam * z
            D = z * Hz
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * D * D
            den = np.sqrt(v / (1 - b2 ** t))
            kp = float(o["k"])
            if kp != 1.0:
                den = den ** kp
            step = lr * (m / (1 - b1 ** t)) / (den + float(o["eps_guard"]))
        elif algo == "sophia":
            m *= b1
            m += (1 - b1) * g
            if t % int(o["hess_every"]) == 1 or int(o["hess_every"]) == 1:
                ns = max(1, int(round(float(o["gnb_frac"]) * nb)))
                sub = np.sort(rng.choice(idx, ns, replace=False))
                Rs = prob.residuals(W, sub)                  # charged: the second backward pass of the GNB estimator
                P = prob.probabilities(Rs, sub)
                u = rng.random(ns)
                yhat = np.minimum((np.cumsum(P, axis=1) < u[:, None]).sum(axis=1), K - 1)
                E = P
                E[np.arange(ns), yhat] -= 1.0
                gh = np.ascontiguousarray(prob.backproject(E, sub)) / ns
                hh = ns * gh * gh
                if o["add_lam"]:
                    hh += lam
                h *= b2
                h += (1 - b2) * hh
            ratio = m / np.maximum(float(o["gamma"]) * h, eps)
            clipped.append(float(np.mean(np.abs(ratio) >= 1.0)))
            step = lr * np.clip(ratio, -1.0, 1.0)
        elif algo == "shampoo":
            G = g
            L += G @ G.T
            if Rdiag:
                Rm += np.einsum("kd,kd->d", G, G)
            else:
                Rm += G.T @ G
            m *= float(o["momentum"])
            m += (1 - float(o["momentum"])) * G
            if (t - 1) % int(o["root_every"]) == 0:
                Li = _inv_root(L, 4)
                Ri = Rm ** -0.25 if Rdiag else _inv_root(Rm, 4)
            step = lr * ((Li @ m) * Ri if Rdiag else Li @ m @ Ri)
        elif algo == "soap":
            G = g
            if not rot:
                m *= b1
                m += (1 - b1) * G
                v *= b2
                v += (1 - b2) * G * G
                if o["bias"]:
                    step = lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
                else:
                    step = lr * m / (np.sqrt(v) + eps)
            elif full:
                gv = G.ravel()
                if t == 1:
                    Pf = (1 - bs) * np.outer(gv, gv)
                    Qf = _eigvecs(Pf)
                Gp = Qf.T @ gv
                m *= b1
                m += (1 - b1) * G
                Mp = Qf.T @ m.ravel()
                vf = v.reshape(-1)
                vf *= b2
                vf += (1 - b2) * Gp * Gp
                if o["bias"]:
                    Np = (Mp / (1 - b1 ** t)) / (np.sqrt(vf / (1 - b2 ** t)) + eps)
                else:
                    Np = Mp / (np.sqrt(vf) + eps)
                step = lr * (Qf @ Np).reshape(K, d)
                if t > 1:
                    Pf *= bs
                    Pf += (1 - bs) * np.outer(gv, gv)
                if t % int(o["freq"]) == 0:
                    Qf, _ = np.linalg.qr(Pf @ Qf)
            else:
                if t == 1:                                    # boundary: feed the factors, then eigendecompose
                    L = (1 - bs) * (G @ G.T)
                    QL = _eigvecs(L)
                    if rotR:
                        Rm = (1 - bs) * (G.T @ G)
                        QR = _eigvecs(Rm)
                Gp = QL.T @ G
                if rotR:
                    Gp = Gp @ QR
                m *= b1
                m += (1 - b1) * G
                Mp = QL.T @ m
                if rotR:
                    Mp = Mp @ QR
                v *= b2
                v += (1 - b2) * Gp * Gp
                if o["bias"]:
                    Np = (Mp / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
                else:
                    Np = Mp / (np.sqrt(v) + eps)
                Nn = QL @ Np
                if rotR:
                    Nn = Nn @ QR.T
                step = lr * Nn
                if t > 1:
                    L *= bs
                    L += (1 - bs) * (G @ G.T)
                    if rotR:
                        Rm *= bs
                        Rm += (1 - bs) * (G.T @ G)
                if t % int(o["freq"]) == 0:
                    QL, _ = np.linalg.qr(L @ QL)
                    if rotR:
                        QR, _ = np.linalg.qr(Rm @ QR)
        else:
            raise ValueError(algo)
        if o["gauge"]:
            core.gauge(step)
        W -= step
        if table and t % period == 0:
            mean[...] = np.ascontiguousarray(prob.full_backproject(T)) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "options": o, "beta2_used": b2,
                 "clipped_fraction_mean": (float(np.mean(clipped)) if clipped else None)})
    return W
