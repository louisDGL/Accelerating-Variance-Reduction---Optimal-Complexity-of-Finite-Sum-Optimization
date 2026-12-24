"""_sn_tay: Adam's recurrences fed by a SECOND-ORDER TABLE (lineage smalln). Dense data, D = (K-1) d moderate.

Row i of the table holds the residual r_i and the log-probabilities l_i of the last iterate where the row was
visited, and a stored curvature C_i = sum_{a<c} U_i,ac (e_a - e_c)(e_a - e_c)^T (edge form; exact when U_i,ac =
p_a p_c). The table predicts the residual of the row at any W: r_i + C_i (W x_i - l_i) (C_i kills constants, so the
log-probabilities stand for the logits). Mean over the rows, without any access to the data:
    T(W) = Gbar + H[W] - c,   H = (1/n) sum_i C_i (x) x_i x_i^T,   c = (1/n) sum_i (C_i l_i) x_i^T
    g_t  = T(W_t) + lam W_t + (u_t/n)(1/b) sum_{i in B_t} (r_i(W_t) - prediction of the table) x_i^T
    m_t  = beta1 m + (1 - beta1) g_t;   V_t = beta2 V + (1 - beta2) H;   W <- W - lr (V + lam I)^(-p) m^
The fixed point is right whatever U is. U starts at its value at W_0 = 0 (p = 1/K, no label read) on s0 rows drawn by
their norms (weights 1/probability), 0 elsewhere. When a visited row's curvature is brought up to date the change of
its Gram terms is paid (prob.weighted_gram: items/n matrix passes); `frac` = expected number of items paid per
visited row (thresholded unbiased sampling of the changes, never below zero), `tol`: changes below tol times the mean
curvature are not paid."""
import math, os, sys
import numpy as np
import scipy.linalg
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEF = {"beta1": 0.0, "beta2": 0.0, "expo": 1.0, "gate": False, "s0": 4.0, "frac": 1.0, "tol": 0.0, "clip": 1.0, "flush": 20,
       "taylor": True, "floor": 0.0, "ramp": 1.0, "theta": False, "frac1": None, "tolrel": True, "imp": 0.0, "vmem": 0.0, "damp": 0.0, "th0": 1.0, "rho": 0.0, "impc": 0.5, "e0": 1.0, "tolmode": "mean", "trav": 0.0, "tr": 0.0, "mu": 0.0, "late": "visit", "thw": True, "thb": 0.8}
MORE = {}
LAST = {}


def run_tay(prob, cfg, seed, rec, opts):
    o = dict(DEF); o.update(opts); o.update({k[1:]: v for k, v in cfg.items() if k[0] == "_"})
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    lr, b1, b2, p = float(cfg["lr"]), float(o["beta1"]), float(o["beta2"]), o["expo"]
    K1, D = K - 1, (K - 1) * d
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rows2, colrms = prob.feature_stats()
    if p == "psi":
        p = 1.0 - 0.5 * (1.0 - rows2.mean() ** 2 / (rows2 * rows2).mean())
    Q = core.gauge_basis(K)
    ia, ic = np.triu_indices(K, 1); L = len(ia)
    qs = Q[ia] - Q[ic]                                              # L x (K-1)
    E = np.zeros((L, K)); E[np.arange(L), ia] = 1.0; E[np.arange(L), ic] = -1.0
    W = np.zeros((K, d)); m = np.zeros((K, d))
    R, Gbar = np.zeros((n, K)), np.zeros((K, d))
    LP = np.full((n, K), -math.log(K))
    U = np.zeros((n, L)); c = np.zeros((K, d)); H = np.zeros((K1, d, K1, d))
    rec.note_memory(2 * n * K + n * L + 4 * K * d + 3 * D * D)

    def pay(rows, dU):
        """H, c, U follow the change dU (len(rows) x L); one Gram matrix per pair on the rows that change."""
        nonlocal H
        ls, Gs = [], []
        for l in range(L):
            sel = np.flatnonzero(dU[:, l])
            if len(sel):
                Gs.append(prob.weighted_gram(rows[sel], dU[sel, l] / n).ravel()); ls.append(l)
        if ls:
            qq = np.einsum("la,lc->lac", qs[ls], qs[ls]).reshape(len(ls), -1)
            H += (qq.T @ np.array(Gs)).reshape(K1, K1, d, d).transpose(0, 2, 1, 3)
        c[...] += prob.backproject(((LP[rows] @ E.T) * dU) @ E, rows) / n
        U[rows] += dU

    # curvature at W_0 on s0 D rows
    s0 = min(n, int(round(o["s0"] * d))) if K == 2 else min(n, int(round(o["s0"] * d)))
    pi0 = np.minimum(1.0, s0 * (0.5 / n + 0.5 * rows2 / rows2.sum()))
    rows = np.flatnonzero(rng.random(n) < pi0) if s0 < n else np.arange(n)
    Sig = prob.weighted_gram(rows, (1.0 / pi0[rows] if s0 < n else np.ones(n)) / n)
    U[rows] = (1.0 / K ** 2) * ((1.0 / pi0[rows]) if s0 < n else np.ones(n))[:, None]
    for a in range(K1):
        H[a, :, a, :] = Sig / K
    period = max(1, round(n / b)); every = max(1, round(n / (o["flush"] * b)))
    V = H.copy(); kf = 0
    psi = 1.0 - rows2.mean() ** 2 / (rows2 * rows2).mean()
    b_imp = int(round(b * (float(o["impc"]) * psi if o["imp"] == "psi" else float(o["imp"]))))
    stream = core.batches(prob, seed, b - b_imp, "rr")
    seen = np.zeros(n, dtype=bool)
    seen2 = np.zeros(n, dtype=bool); e2 = a2 = 0.0; scal = 1.0
    npass = 0
    pend = []; t = pos = 0; op = None; next_f = 0; Sprev = None; t0 = 0
    wbar = 1.0 / K ** 2 * rows2.mean(); nclip = nres = 0; th_n = th_d = 0.0; theta = float(o["th0"]); tlast = 0; H0 = H.reshape(D, D).copy()
    wrow = rows2 / (2.0 * K)                                       # per row: sum_l p_a p_c |x|^2/(K - 1), at the table point
    while not rec.stop and rec.room(b):
        if b_imp:                                                     # importance refreshes of the table
            if t % max(1, round(n / (20 * b))) == 0:
                kp = wrow * (K - 1.0) + 0.0; aa = kp + kp.sum() / rows2.sum() * rows2
                Ci = np.cumsum(0.1 / n + 0.9 * aa / aa.sum())
            ri = np.unique(np.minimum(np.searchsorted(Ci, rng.random(b_imp) * Ci[-1], side="right"), n - 1))
            cu = prob.residuals(W, ri); lq = np.log(np.maximum(prob.probabilities(cu, ri), 1e-300))
            pd = ((lq - LP[ri]) @ E.T * U[ri]) @ E
            bo = prob.backproject(np.hstack([cu - R[ri], pd]), ri)
            Gbar += bo[:K] / n; c += bo[K:] / n
            wrow[ri] = rows2[ri] * 0.5 * np.maximum(1.0 - (np.exp(lq) ** 2).sum(1), 0.0) / (K - 1.0)
            R[ri] = cu; LP[ri] = lq; pend.append(ri); seen[ri] = True
        idx = next(stream); nb = len(idx)
        if pos >= n: pos = 0
        npass += pos == 0
        cur = prob.residuals(W, idx)
        lp = np.log(np.maximum(prob.probabilities(cur, idx), 1e-300))
        dl = cur - R[idx]
        wl = (n - pos) / n / nb if (o['late'] == 'visit' or npass <= 1) else 1.0 / n
        wrow[idx] = rows2[idx] * 0.5 * np.maximum(1.0 - (np.exp(lp) ** 2).sum(1), 0.0) / (K - 1.0)
        pred = ((lp - LP[idx]) @ E.T * U[idx]) @ E                    # C_i (l_i(W) - l_i)
        g = Gbar + lam * W
        if o["taylor"]:
            WQ = Q.T @ W
            g += Q @ (H.reshape(D, D) @ WQ.ravel()).reshape(K1, d) - c
            if o["theta"]:                                            # coefficient of the control variate, measured
                sv = seen[idx]
                if sv.any():
                    wt = rows2[idx][sv][:, None] if o["thw"] else 1.0; tb = o["thb"]
                    th_n = tb * th_n + (1 - tb) * float((dl[sv] * pred[sv] * wt).sum())
                    th_d = tb * th_d + (1 - tb) * float((pred[sv] ** 2 * wt).sum())
                    if th_d > 0: theta = min(1.0, max(0.0, th_n / th_d))
                seen[idx] = True
                g += (theta - 1.0) * (Q @ (H.reshape(D, D) @ WQ.ravel()).reshape(K1, d) - c)
            both = prob.backproject(np.hstack([dl - theta * pred, dl, pred]), idx)
            g += both[:K] * wl; Gbar += both[K:2 * K] / n; c += both[2 * K:] / n
        else:
            both = prob.backproject(np.hstack([dl, pred]), idx)
            g += both[:K] * wl; Gbar += both[:K] / n; c += both[K:] / n
        LPold = LP[idx].copy() if "trace" in o else None
        R[idx] = cur; LP[idx] = lp; pend.append(idx); pos += nb
        if t >= next_f:
            if pend:
                rr = np.unique(np.concatenate(pend)); pend = []
                P = np.exp(LP[rr]); tgt = P[:, ia] * P[:, ic]; dU = tgt - U[rr]
                v = np.abs(dU) * rows2[rr][:, None]
                thr = o["tol"] * o["e0"] * float(wrow.mean())
                if o["tolmode"] == "rel":                             # (1 +- tol) relative accuracy of every row's curvature
                    thr = np.maximum(thr, o["tol"] * tgt * rows2[rr][:, None])
                dU[v <= thr] = 0.0; v[dU == 0] = 0.0
                frac = o["frac1"] if (o["frac1"] is not None and t * b <= n) else o["frac"]
                if o["rho"] > 0: frac = min(frac, o["rho"] * D / n)
                budget = frac * len(rr)
                if frac > 0 and np.count_nonzero(v) > budget:
                    # theta with sum min(1, v/theta) = budget
                    s = np.sort(v[v > 0])[::-1]; cs = np.cumsum(s[::-1])[::-1]
                    k = np.arange(len(s)); th = cs / np.maximum(budget - k, 1e-300)
                    j = np.flatnonzero((budget - k > 0) & (s <= th)); th = th[j[0]] if len(j) else s[-1]
                    pr = np.minimum(1.0, v / th)
                    with np.errstate(all="ignore"):
                        pr = np.maximum(pr, np.where((dU < 0) & (U[rr] > 0), -dU / U[rr], 0.0))
                    keep = rng.random(v.shape) < pr
                    dU = np.where(keep, dU / np.maximum(pr, 1e-300), 0.0)
                if frac > 0:
                    pay(rr, dU)
            if o["vmem"] > 0:
                b2 = math.exp(-(t - tlast) * b / (n * o["vmem"])); tlast = t
            V = H.copy() if b2 == 0 else b2 * V + (1 - b2) * H
            A = V.reshape(D, D)
            if o["damp"] > 0:
                A = A + o["damp"] * (1.0 - theta) * H0
            if o["mu"] > 0:
                A = A + o["mu"] * H0
            op = cf = None
            if p == 1.0:
                try:
                    cf = scipy.linalg.cho_factor(A + lam * np.eye(D), lower=True, check_finite=False)
                except np.linalg.LinAlgError:
                    cf = None
            if cf is None:
                h, Ev = np.linalg.eigh(0.5 * (A + A.T))
                op = (Ev * (np.maximum(h, 0.0) + lam) ** -p) @ Ev.T
            next_f = t + min(every, max(1, t))
        t += 1
        if o["gate"] and Sprev is not None and np.vdot(g, Sprev) < 0:
            m[...] = 0.0; t0 = t - 1; nres += 1
        m *= b1; m += (1 - b1) * g
        mh = m / (1 - b1 ** (t - t0)) if b1 > 0 else m
        Mr = (Q.T @ mh).ravel()
        N = Q @ (op @ Mr if cf is None else scipy.linalg.cho_solve(cf, Mr, check_finite=False)).reshape(K1, d)
        eta = lr if o["ramp"] == 1.0 else 1.0 - (1.0 - lr) * o["ramp"] ** (t * b / n)
        ln = math.sqrt(max(float(np.vdot(N @ Sig, N)), 0.0))
        rad = o["clip"] if o["trav"] == 0 else min(1.0, o["trav"] * b / n)   # the logits move by at most trav per pass
        if o["tr"] > 0:                                               # trust region on the prediction error of the table
            sv = seen2[idx]
            if sv.any():
                e2 = 0.8 * e2 + 0.2 * float(((dl - pred)[sv] ** 2 * rows2[idx][sv][:, None]).sum())
                a2 = 0.8 * a2 + 0.2 * float((dl[sv] ** 2 * rows2[idx][sv][:, None]).sum())
                scal *= o["tr"] ** ((b / n) * (1.0 if e2 < 0.5 * a2 else -1.0 if e2 > a2 else 0.0))
                scal = min(scal, 8.0)
            seen2[idx] = True; rad = min(1.0, rad * scal)
        if eta * ln > rad:
            eta = rad / ln; nclip += 1
        if "trace" in o:
            e2 = float(((dl - pred) ** 2 * rows2[idx][:, None]).sum()); a2 = float((dl ** 2 * rows2[idx][:, None]).sum())
            o["trace"].append((t, (prob.grads / n), prob.objective(W) - prob.fref, theta, ln, eta * ln, e2, a2, float(np.abs(lp - LPold).max()), float(wrow.mean()), float(np.trace(H.reshape(D, D)))))
        Sprev = eta * N
        W -= Sprev
        rec.after_update(W)
    LAST.update({"clipped": nclip, "resets": nres, "updates": t})
    return W
