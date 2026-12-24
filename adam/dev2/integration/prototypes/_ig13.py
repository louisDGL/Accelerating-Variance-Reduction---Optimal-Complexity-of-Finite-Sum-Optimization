"""_ig4: the second-order table for problems with few updates per pass (from `run_matrix` of _sn_gate.py, lineage smalln) with the first pass and the
re-reading rule of the orchestrator's prototype _hq.py.  Development code.

Row i of the table: residual R_i, log-probabilities l_i and curvature U_i (one weight per pair of classes) at its last visit.
    g_t = Gbar + lam W + theta (H[W] - c) + (u_t/n) mean over the batch of (residual - R_i - theta C_i (l_i(W) - l_i)) x_i^T
    m_t = beta1 m + (1-beta1) g_t,   V_t = beta2 V + (1-beta2) H,   W <- W - eta (V_t + lam I)^(-p_t) m^
Parts (each can be switched off):
  pm      first pass: exponent p_t = 1 - 1/2 / (1 + rows seen / (pm D)), scaled by the mean eigenvalue; 0: exponent 1
  a0      first pass: eta = max(lr, a0 / (t + 1 + 2 D / b)), at most 1; 0: eta = lr
  tau0    the rows whose logits have moved by more than tau0 (1 + log(1 / (2 kappa_i))) since their last visit are read again at once; 0: no
  fresh   first pass: V is the curvature of the rows seen so far, scaled to n rows (True) or the table with its sample at W_0 (False)"""
import math, os, sys
import numpy as np
import scipy.linalg
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402
import _sn_gate as sg  # noqa: E402

DEF = {"lr": 0.25, "beta1": 0.5, "beta2": 0.5, "s0": 4.0, "tol": 0.3, "e0": 0.1, "frac": 1.0, "imp": 0.0, "trav": 5.0, "trav1": 3.0,
       "pm": 100.0, "a0": 5.0, "tau0": 1.0, "om": 1.0, "qcap": 0.5, "fresh": False, "burn": 0, "ridge": 0.0, "sens": True, "shr": 0.0,
       "met": "sigma",   # how a move is measured: "sigma" all classes alike; "curv" each class pair weighted by its curvature
       "logr": True,     # the radius of a row grows with its margin (False: tau0 / ell_i alone)
       "wt": "visit",    # weight of the batch in the estimate: "visit" u_t/n, "one" 1 (SAGA), "sag" b/n (SAG)
       "pend": 1.0,      # exponent after the first pass (and limit of its growth)
       "tau4": 0.0,      # > 0: tau0 = tau4 (n / D)^(1/4)
       "taub": 0.0,      # > 0: tau0 = taub sqrt(n / (16 b))
       "rpu": 0.0,       # > 0: at most max(1/4, rpu D / n) paid pairs per computed row
       "cal": "no",      # "row", "mean": the path length is converted into a change of the logits by the ratio measured on the rows read again
       "eps": 0.0,       # > 0: the radius of a row is the change s of its logits with kappa (e^s - 1 - s) = eps: largest error of the second-order prediction (self-concordance)
       "round": False,   # the payment rule is unbiased: a change v below the tolerance is paid with probability v / tolerance and divided by it
       "dfix": False,    # the diagonal of the sampled second moment of the data is replaced by the exact one (free: feature_stats)
       "pfl": "mean",    # changes of curvature x norm^2 are ignored below tol times: "mean" e0 x their mean over the rows; "ridge" n lam
       "rad": "log",     # radius of a row: "log" tau0 (1 + log(1/(2 kappa))); "ridge" tau0 + log+(n lam/(kappa |x|^2)); "lev" tau0 + log+(clev n kbar/(kappa |x|^2))
       "clev": 0.1, "nref": 20.0,
       "thfix": -1.0,    # >= 0: the coefficient of the second-order correction is this constant
       "exact": False,   # the estimator predicts a row with its exact stored curvature, H keeps the sampled one
       "thin": 0.0}      # thin L > 0: after the first round, row i is visited every 1 + log(mean a / a_i) / L rounds, a_i = kappa_i |x_i|^2
LAST = {}


def run_few(prob, cfg, seed, rec, opts):
    o = dict(DEF); o.update(opts)
    n, K, d, lam, b, lr = prob.n, prob.K, prob.d, prob.lam, prob.b, float(cfg.get("lr", o["lr"]))
    if o.get("cpp"): lr = min(0.5, float(o["cpp"]) * b / n)                 # a constant step per pass
    b1, b2, K1, D = float(o["beta1"]), float(o["beta2"]), K - 1, (K - 1) * d
    if o["tau4"] > 0: o["tau0"] = float(o["tau4"]) * (n / D) ** 0.25
    if o["taub"] > 0: o["tau0"] = float(o["taub"]) * math.sqrt(n / (16.0 * b))
    if o["rpu"] > 0: o["frac"] = min(1.0, max(0.25, float(o["rpu"]) * D / n))
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rows2 = prob.feature_stats()[0]; ell0 = np.sqrt(rows2 / rows2.mean()); ell = ell0.copy()
    Q = core.gauge_basis(K); ia, ic = np.triu_indices(K, 1); L = len(ia)
    E = np.zeros((L, K)); E[np.arange(L), ia] = 1.0; E[np.arange(L), ic] = -1.0; EQ = E @ Q
    W, m = np.zeros((K, d)), np.zeros((K, d))
    R, LP, U = np.zeros((n, K)), np.full((n, K), -math.log(K)), np.zeros((n, L))
    Gbar, c, H = np.zeros((K, d)), np.zeros((K, d)), np.zeros((D, D))
    wrow = rows2 / (2.0 * K); kap = np.full(n, 1.0 - 1.0 / K); tvis = np.zeros(n); travel = 0.0
    rec.note_memory(2 * n * K + n * L + 5 * n + 4 * K * d + 3 * D * D + d * d)
    s0 = min(n, int(round(float(o["s0"]) * d)))
    pi0 = np.minimum(1.0, s0 * (0.5 / n + 0.5 * rows2 / rows2.sum())) if s0 < n else np.ones(n)
    rows = np.flatnonzero(rng.random(n) < pi0); Sigma = prob.weighted_gram(rows, 1.0 / (n * pi0[rows]))
    if o["dfix"]:                                                          # keep the sampled correlations, put the exact mean squares on the diagonal
        ex = prob.feature_stats()[1] ** 2; sd_ = np.diag(Sigma).copy(); add = np.maximum(ex - sd_, 0.0); Sigma = Sigma + np.diag(add)
    fresh = bool(o["fresh"]); V = np.kron(np.eye(K1) / K, Sigma); nseen = 0; V00 = V.copy(); tr00 = float(np.trace(V00))
    if not fresh: U[rows] = 1.0 / (K * K * pi0[rows])[:, None]; H[...] = V

    def bring_up_to_date(rr):
        P = np.exp(LP[rr]); new = P[:, ia] * P[:, ic]; a = rows2[rr][:, None]; dU = new - U[rr]; v = np.abs(dU) * a
        ref = float(o["tol"]) * np.maximum(new * a, {"mean": float(o["e0"]) * float(wrow.mean()), "ridge": n * lam, "min": min(float(o["e0"]) * float(wrow.mean()), n * lam)}[o["pfl"]]); bud = float(o["frac"]) * len(rr)
        if o["round"]:
            pr = np.minimum(1.0, v / ref)
            if pr.sum() > bud: dU = sg.sampled_change(dU, U[rr], v, bud, rng)
            else: pr = np.maximum(pr, np.where((dU < 0) & (U[rr] > 0), -dU / np.maximum(U[rr], 1e-300), 0.0)); dU = np.where(rng.random(v.shape) < pr, dU / np.maximum(pr, 1e-300), 0.0)
        else:
            dU[v <= ref] = 0.0; v[dU == 0] = 0.0
            if np.count_nonzero(v) > bud: dU = sg.sampled_change(dU, U[rr], v, bud, rng)
        ls, Gs = [], []
        for l in range(L):
            sel = np.flatnonzero(dU[:, l])
            if len(sel): Gs.append(prob.weighted_gram(rr[sel], dU[sel, l] / n).ravel()); ls.append(l)
        if ls:
            qq = np.einsum("la,lc->lac", EQ[ls], EQ[ls]).reshape(len(ls), -1)
            H[...] += (qq.T @ np.array(Gs)).reshape(K1, K1, d, d).transpose(0, 2, 1, 3).reshape(D, D)
            c[...] += prob.backproject(((LP[rr] @ E.T) * dU) @ E, rr) / n; U[rr] += dU

    period, every = max(1, round(n / b)), max(1, round(n / (float(o["nref"]) * b))); every_q = max(1, round(n / (50 * b)))
    b_imp = int(round(b * float(o["imp"]) * sg.psi_of(rows2))); law_every = every
    order = rng.permutation(n); todo = np.ones(n, dtype=bool); nleft = n; pos = 0; nround = 0; seen = np.zeros(n, dtype=bool)
    nR, credit = n, None
    pending, theta, tn, td = [], 1.0, 0.0, 0.0; t = next_f = next_q = clipped = nq = 0; queue = np.zeros(0, dtype=np.int64); bG = 0; rad_q = math.inf; sp = 0.0
    fac = op = None; hbar = 1.0; pt = 1.0; rho = 1.0; cn = cd = 0.0; twice = np.zeros(n, dtype=bool)
    while not rec.stop and rec.room(b):
        if pos >= nR:
            pos = 0; nround += 1; order = rng.permutation(n)
            if o["thin"] > 0:
                a = kap * rows2; pi = 1.0 / (1.0 + np.maximum(0.0, -np.log(np.maximum(a / a.mean(), 1e-300))) / float(o["thin"]))
                credit = (rng.random(n) if credit is None else credit) + pi; keep = credit >= 1.0; credit -= keep
                order = order[keep[order]]; todo[:] = False; todo[order] = True
            else: todo[:] = True
            nR = nleft = len(order)
        if o["tau0"] > 0 and t >= next_q and seen.any():               # ---- rows read too far from here
            sr = np.flatnonzero(seen); els = ell[sr] if o["cal"] == "no" else np.maximum(rho * ell0[sr], ell[sr] * twice[sr] if o["cal"] == "row" else 0.0); qk = float(o["eps"]) / np.maximum(kap[sr], 1e-300) if o["eps"] > 0 else None
            if o["rad"] == "ridge": ra = (o["tau0"] + np.maximum(0.0, np.log(n * lam / np.maximum(kap[sr] * rows2[sr], 1e-300)))) / np.maximum(els, 1e-12)
            elif o["rad"] == "lev": ra = (o["tau0"] + np.maximum(0.0, np.log(float(o["clev"]) * n * float(kap[sr].mean()) / np.maximum(kap[sr] * rows2[sr], 1e-300)))) / np.maximum(els, 1e-12)
            else: ra = np.log1p(np.sqrt(2.0 * qk) + qk) / np.maximum(els, 1e-12) if qk is not None else o["tau0"] * (1.0 + (np.maximum(0.0, np.log(0.5 / np.maximum(kap[sr], 1e-12))) if o["logr"] else 0.0)) / np.maximum(els, 1e-12)
            rad_q = o["om"] * b / max(float((1.0 / ra).sum()), 1e-300); over = travel + sp * every_q - tvis[sr] - ra; j = np.flatnonzero(over > 0)
            cap = int(o["qcap"] * b * every_q)
            if len(j) > cap: j = j[np.argpartition(-(over[j] / ra[j]), cap)[:cap]]
            queue = rng.permutation(sr[j]); bG = min(int(o["qcap"] * b), int(math.ceil(len(queue) / every_q))); next_q = t + every_q; nq += len(queue)
        gi = queue[:bG]; queue = queue[len(gi):]
        if b_imp:
            if t % law_every == 0: a = wrow + wrow.sum() / rows2.sum() * rows2; Ci = np.cumsum(0.1 / n + 0.9 * a / a.sum())
            gi = np.union1d(gi, np.minimum(np.searchsorted(Ci, rng.random(b_imp) * Ci[-1], side="right"), n - 1))
        nG = len(gi); nleft -= int(np.count_nonzero(todo[gi])); todo[gi] = False
        sl = order[pos:pos + max(1, b - nG)]; pos += len(sl); idx = sl[todo[sl]]; todo[idx] = False; nb = len(idx); idx = np.concatenate([idx, gi])
        if len(idx) == 0: continue
        cur = prob.residuals(W, idx); lp = np.log(np.maximum(prob.probabilities(cur, idx), 1e-300)); dl = cur - R[idx]; dz = lp - LP[idx]
        pred = ((dz @ E.T) * U[idx]) @ E; sv = seen[idx]; pe = pred
        if o["exact"]: P0 = np.exp(LP[idx]); pe = ((dz @ E.T) * (P0[:, ia] * P0[:, ic] * sv[:, None])) @ E
        if o["sens"]:
            oi = idx[sv]; zz = dz[sv]
            if o["met"] != "sigma":                                      # root mean square of the changes of z_a - z_c, weights p_a p_c (no cancellation)
                pm_ = 0.5 * (np.exp(lp[sv]) + np.exp(LP[oi])); pp = np.maximum(pm_[:, ia] * pm_[:, ic], 1e-300); zz = zz @ E.T
                mv = np.sqrt((0.5 if o["met"] == "curv" else 1.0) * (pp * zz ** 2).sum(1) / pp.sum(1))
            else: mv = np.abs(zz).max(1, initial=0.0)
            dist = travel - tvis[oi]
            if o["cal"] == "no": ell[oi] = np.maximum(ell0[oi], mv / np.maximum(dist, 1e-12))
            else:
                ell[oi] = mv / np.maximum(dist, 1e-12); cn = 0.95 * cn + 0.05 * float((mv ** 2).mean() if len(mv) else 0.0); cd = 0.95 * cd + 0.05 * float(((ell0[oi] * dist) ** 2).mean() if len(mv) else 0.0)
                if cd > 0: rho = math.sqrt(cn / cd)
        if sv.any():
            wt = rows2[idx][sv][:, None]; tn = 0.8 * tn + 0.2 * float((dl[sv] * pe[sv] * wt).sum()); td = 0.8 * td + 0.2 * float((pe[sv] ** 2 * wt).sum())
            if td > 0: theta = min(1.0, max(0.0, tn / td))
            if o["thfix"] >= 0: theta = float(o["thfix"])
        g = Gbar + lam * W + theta * (Q @ (H @ (Q.T @ W).ravel()).reshape(K1, d) - c)
        both = np.hstack([dl, pred, pe]) if o["exact"] else np.hstack([dl, pred]); cc = 3 if o["exact"] else 2; e0_ = (cc - 1) * K
        bm = prob.backproject(both[:nb], idx[:nb]) if nb else np.zeros((cc * K, d)); bg = prob.backproject(both[nb:], idx[nb:]) if nG else np.zeros((cc * K, d))
        if nb: g += (bm[:K] - theta * bm[e0_:e0_ + K]) * ((nleft / n if o["wt"] == "visit" else 1.0 if o["wt"] == "one" else nb / n) / nb); nleft -= nb
        g += (bg[:K] - theta * bg[e0_:e0_ + K]) / n; tot = bm + bg; Gbar += tot[:K] / n; c += tot[K:2 * K] / n
        R[idx], LP[idx] = cur, lp; kap[idx] = np.maximum(1.0 - (np.exp(lp) ** 2).sum(axis=1), 0.0); wrow[idx] = rows2[idx] * 0.5 * kap[idx] / K1; tvis[idx] = travel
        pending.append(idx); twice[idx] = seen[idx]; seen[idx] = True
        first = nround == 0
        if t >= next_f or (op is not None and not first and pt < float(o["pend"])):                                               # ---- second moment
            if pending: bring_up_to_date(np.unique(np.concatenate(pending))); pending = []
            nseen = int(np.count_nonzero(seen))
            if fresh and first:
                V = H * (n / nseen); w0 = o["shr"] * D / (o["shr"] * D + nseen)
                if w0 > 0: V = (1.0 - w0) * V + (w0 * float(np.trace(V)) / tr00) * V00      # shrunk towards the second moment of the data, scaled to the same trace
            else: V = b2 * V + (1.0 - b2) * H if b2 > 0 else H
            pt = min(float(o["pend"]), 1.0 - 0.5 / (1.0 + (t + 1) * b / (float(o["pm"]) * D))) if first and o["pm"] > 0 else float(o["pend"])
            lam_t = max(lam, o["ridge"] / ((t + 1) * b)) if first else lam
            if pt < 1.0:
                h, Ev = np.linalg.eigh(0.5 * (V + V.T)); h = np.maximum(h, 0.0) + lam_t; hbar = float(h.mean()); op = (Ev * (h ** -pt * hbar ** (pt - 1.0))) @ Ev.T
            else:
                op = None
                try: fac = scipy.linalg.cho_factor(V + lam_t * np.eye(D), lower=True, check_finite=False)
                except np.linalg.LinAlgError: h, Ev = np.linalg.eigh(0.5 * (V + V.T)); op = (Ev / np.maximum(h, lam_t)) @ Ev.T
            next_f = t + min(every, max(1, t))
        eta = max(lr, min(1.0, float(o["a0"]) / (t + 1 + 2.0 * D / b))) if first and o["a0"] > 0 else lr
        t += 1; m *= b1; m += (1.0 - b1) * g
        r = (Q.T @ (m / (1.0 - b1 ** t) if b1 > 0 else m)).ravel()
        N = Q @ (op @ r if op is not None else scipy.linalg.cho_solve(fac, r, check_finite=False)).reshape(K1, d)
        if o["met"] == "curv": rN = (Q.T @ N).ravel(); ln = eta * math.sqrt(max(float(rN @ (V @ rN)), 0.0) / max(float(kap[seen].mean()), 1e-300))
        elif o["met"] == "prior":                                       # classes weighted by their mean probability in the table
            if t < 16 or t % every_q == 0: pbar = np.exp(LP[seen]).mean(0)
            ln = eta * math.sqrt(max(2.0 * float(pbar @ ((N @ Sigma) * N).sum(1)), 0.0))
        else: ln = eta * math.sqrt(max(float(np.vdot(N @ Sigma, N)), 0.0))
        rad = min(1.0, max(float(o["trav"]) * b / n, float(o["trav1"]) / t if first else 0.0))
        if o["tau0"] > 0: rad = min(rad, max(rad_q, float(o["trav1"]) / t if first else 0.0))
        if ln > rad: eta *= rad / ln; ln = rad; clipped += 1
        W -= eta * N; travel += ln; sp = 0.7 * sp + 0.3 * ln
        if t % (period * core.REMEAN_PASSES) == 0: Gbar[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    LAST.clear(); LAST.update({"rounds": nround, "updates": t, "clipped": clipped, "theta": theta, "queued_per_row": round(nq / n, 2), "travel": travel, "paid_per_row": nq / n, "rho": rho})
    return W


def run_mc(prob, cfg, seed, rec, opt):
    return run_few(prob, {}, seed, rec, {k: v for k, v in opt.items() if k != "dbg"})
