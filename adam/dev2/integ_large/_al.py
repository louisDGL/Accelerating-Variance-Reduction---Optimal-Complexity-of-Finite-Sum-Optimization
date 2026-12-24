"""_al: Adam fed by a table of residuals, for dense data (lineage integ_large; development code).  Compact rewriting of the matrix shape of sd_lean's engine
(_sd_gate3.py) with an exact own-row solve, a bound on the step, a measured sensitivity of the rows and a second moment that reads only rows already visited.

Row i of the table: residual R_i (0 at the start), curvature kappa_i = 1 - |p_i|^2, squared length q_i in the metric of the travel (at least |x_i|^2).
    Y_t = W_t - beta1 S_{t-1}                                                                         look-ahead (Y = W after a reset)
    batch: the next rows of a permutation and b_imp = b psi/2 rows drawn from p ~ (kappa + mean kappa) q; weight w_i of a row = 1/(b n Q_i), Q the density of the mixture
    D_i   = softmax(l_i - rho_i D_i) - (R_i + e_{y_i}),  rho_i = lr w_i x_i^T P x_i, solved exactly    change of the entry AFTER the row's own move
    g_t = Gbar + lam Y_t + sum_B w_i D_i x_i^T;   R_i += D_i;  Gbar follows
    m_t = beta1 m_{t-1} + (1 - beta1) g_t         set to 0 first when <g_t, S_{t-1}> < 0
    V   = beta2 V + (1 - beta2) (curvature of the last rows visited), at updates 8, 16, 32, ... and then every half pass
    W_{t+1} = W_t - S_t,  S_t = lr (V^ + lam I)^(-p) m^_t,   p = 1 - psi/2,   lr = min(c b / tr(V P), 1 / max eig(V P))
heavy > 0: rows with kappa_i q_i above heavy times the mean keep their curvature in the table (second order entries): g_t gets their predicted change."""
import math, os, sys
import numpy as np
from scipy.special import wrightomega
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEF = {"c": 0.12, "beta1": 0.9, "beta2": 0.5, "mu": 4.0, "share": 0.5, "first": 8, "cap": 0.5, "pairs": 2.0, "own": -1, "top": 1.0, "sens": 0.5, "gate": True, "clip": 1.0,
       "pm": 0.0, "expo": None, "heavy": 0.0, "htol": 0.3, "theta": True, "win": True, "burn": 0, "kron": 512, "s0": 4.0, "dfl": 0.5, "lawev": 20}
LAST = {}
HOOK = None


def own_row(lp, T, rho):
    """D = softmax(lp - rho D) - T, exactly, row by row.  With q = T + D: rho q_k + log(rho q_k) = log rho + rho T_k + lp_k - nu, so rho q_k = omega(a_k - nu)
    (Wright omega); nu is the root of sum_k omega(a_k - nu) = rho, found by Newton's method, monotone from the left of the root."""
    r = np.maximum(rho, 1e-8)[:, None]; a = np.log(r) + r * T + lp; nu = a.max(1, keepdims=True) - r - np.log(r)
    for _ in range(30):
        w = wrightomega(a - nu); st = (w.sum(1, keepdims=True) - r) / (w / (1.0 + w)).sum(1, keepdims=True); nu = nu + st
        if float(np.abs(st).max()) < 1e-10 * float(np.abs(nu).max() + 1): break
    w = wrightomega(a - nu)
    return w / w.sum(1, keepdims=True) - T


def newton_row(P, v, rho):
    """First Newton step of the same equation: (I + rho (diag P - P P^T))^(-1) v."""
    a = 1.0 / (1.0 + rho[:, None] * P); aq = a * P; av = a * v
    return av + rho[:, None] * aq * (P * av).sum(1, keepdims=True) / aq.sum(1, keepdims=True)


def run_al(prob, cfg, seed, rec, opts):
    o = dict(DEF); o.update(opts)
    n, K, d, lam, b, c = prob.n, prob.K, prob.d, prob.lam, prob.b, float(cfg.get("c", o["c"]))
    b1, b2, K1, D = float(o["beta1"]), float(o["beta2"]), K - 1, (K - 1) * d
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rows2 = prob.feature_stats()[0]; m1 = float(rows2.mean()); psi = 1.0 - m1 * m1 / float((rows2 * rows2).mean())
    p_end = 1.0 - 0.5 * psi if o["expo"] is None else float(o["expo"]); b_imp = int(round(b * float(o["share"]) * psi)); bp = b - b_imp
    kron = D > int(o["kron"]); dim = d if kron else D; s_rows = int(min(n, max(2 * b, round(float(o["mu"]) * (1.0 + psi) * dim))))
    Q = core.gauge_basis(K); ia, ic = np.triu_indices(K, 1); L = len(ia); E = np.zeros((L, K)); E[np.arange(L), ia] = 1.0; E[np.arange(L), ic] = -1.0
    EQ = E @ Q; QQ = np.einsum("la,lc->lac", EQ, EQ).reshape(L, -1)
    W, m, Gbar, S = np.zeros((K, d)), np.zeros((K, d)), np.zeros((K, d)), None
    R, kap, q2 = np.zeros((n, K)), np.full(n, 1.0 - 1.0 / K), rows2.copy()
    tvis, seen, vis, nv = np.zeros(n), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n)
    heavy = float(o["heavy"]) > 0 and not kron
    if heavy: U = np.zeros((n, L)); Hh = np.zeros((D, D)); ch = np.zeros((K, d))
    rec.note_memory(n * K + 6 * n + 4 * K * d + 3 * dim * dim + d * d + (n * L + D * D if heavy else 0))
    dfl = float(o["dfl"])
    if dfl > 0:                                                        # exact diagonal of the curvature at the table points (free: squares of rows already loaded)
        c2 = prob.feature_stats()[1] ** 2; Q2 = Q * Q
        if kron: Dg = c2 * (1.0 - 1.0 / K)
        else: Cd = np.full((n, K1), 1.0 / K); Dg = np.tile(c2 / K, (K1, 1))

    def gram_sum(rr, u):
        """sum over the pairs of classes l of (e_a - e_c)(e_a - e_c)^T (x) X[rr]^T diag(u[:, l]) X[rr]; one charge per nonzero weight."""
        ls = [l for l in range(L) if u[:, l].any()]; Gs = []
        for l in ls: sel = np.flatnonzero(u[:, l]); Gs.append(prob.weighted_gram(rr[sel], u[sel, l]).ravel())
        return (QQ[ls].T @ np.array(Gs)).reshape(K1, K1, d, d).transpose(0, 2, 1, 3).reshape(D, D) if ls else np.zeros((D, D))

    def factor(p_t):
        """P = (V^ + lam I)^(-p); lev = tr(V P), top = largest eigenvalue of V P, pbar = tr(V P) / tr V."""
        nonlocal op, den, Ea, Eb, lev, top, pbar, hbar
        if kron:
            Bf = B / wV; di = np.arange(d)
            if dfl > 0: Bf[di, di] = np.maximum(Bf[di, di], dfl * Dg / float(kap.mean()))
            a, Ea = np.linalg.eigh(A / wV); h, Eb = np.linalg.eigh(Bf); h = np.outer(np.maximum(a, 0.0), np.maximum(h, 0.0)); den = (h + lam) ** -p_t; hd = h * den
        else:
            M = V / wV + (Hh if heavy else 0.0); di = np.arange(D)
            if dfl > 0: M[di, di] = np.maximum(M[di, di], dfl * Dg.ravel())
            h, Ev = np.linalg.eigh(0.5 * (M + M.T)); h = np.maximum(h, 0.0); w_ = (h + lam) ** -p_t; op = (Ev * w_) @ Ev.T; hd = h * w_
        lev, top, pbar, hbar = float(hd.sum()), float(hd.max()), float(hd.sum()) / max(float(h.sum()), 1e-300), float(h.mean()) + lam

    # ---- the second moment at W_0: I/K (x) Sigma
    s0 = min(n, int(round(float(o["s0"]) * d * (1.0 + psi)))); pi0 = np.minimum(1.0, s0 * (0.5 / n + 0.5 * rows2 / rows2.sum())) if s0 < n else np.ones(n)
    rr = np.flatnonzero(rng.random(n) < pi0); Sigma = prob.weighted_gram(rr, 1.0 / (n * pi0[rr])); wV = 1.0 - b2
    op = den = Ea = Eb = None; lev = top = pbar = hbar = 1.0
    if kron: A, B = (1.0 - b2) * np.eye(K1) / K, (1.0 - b2) * Sigma
    else: V = (1.0 - b2) * np.kron(np.eye(K1) / K, Sigma)
    pt = lambda t: min(p_end, 1.0 - 0.5 / (1.0 + max(1, t) * b / (float(o["pm"]) * dim))) if o["pm"] > 0 and t * b < n else p_end
    factor(pt(0)); period = max(1, round(n / b)); law_every = max(1, round(n / (o["lawev"] * b))); cap = max(1, round(float(o["cap"]) * period))
    order = rng.permutation(n); pos = t = 0; next_f, gap_f = int(o["first"]), int(o["first"]); wb = max(1, int(math.ceil(s_rows / b)))
    window, trav, sp, cal0, cal1, bprod, bias, nres, nclip, tn, td, th, npaid = [], 0.0, 0.0, 0.0, 0.0, 1.0, True, 0, 0, 0.0, 0.0, 1.0, 0
    while not rec.stop and rec.room(b):
        if pos >= n: pos = 0; vis[:] = False; order = rng.permutation(n)
        if t % law_every == 0: a_ = (kap + kap.mean()) * q2; pl = 0.1 / n + 0.9 * a_ / a_.sum(); Cl = np.cumsum(pl)
        if t >= next_f:                                                # ---- second moment: the last rows visited, each weighted by its expected number of visits
            rr, cnt = np.unique(np.concatenate(window[-wb:]), return_counts=True); nw = len(window[-wb:]); w = cnt / (n * nw * (bp / n + b_imp * pl[rr]))
            if heavy: keep = ~U[rr].any(1); rr, w = rr[keep], w[keep]
            Pr = np.maximum(prob.probabilities(R[rr], rr), 0.0)
            if kron:
                PQ = Pr @ Q; Ar = (Q.T * (w @ Pr)) @ Q - (PQ * w[:, None]).T @ PQ; wk = w * np.maximum(1.0 - (Pr * Pr).sum(1), 0.0); kb = float(wk.sum()); A = b2 * A + (1 - b2) * Ar; B = b2 * B + (1 - b2) * prob.weighted_gram(rr, wk) / max(kb, 1e-300)
            else:
                u = Pr[:, ia] * Pr[:, ic] * w[:, None]
                if o["pairs"] < L: thr = u.sum(1, keepdims=True) / float(o["pairs"]); u = np.where(rng.random(u.shape) * thr < u, np.maximum(u, thr), 0.0)
                V = b2 * V + (1.0 - b2) * gram_sum(rr, u)
            wV = b2 * wV + (1.0 - b2); factor(pt(t)); next_f = t + gap_f; gap_f = min(cap, 2 * gap_f); window = window[-wb:]
        lr = min(c * b / lev, float(o["top"]) / top) if o["top"] > 0 else c * b / lev
        # ---- the batch and its weights
        ip = order[pos:pos + bp]; nt = len(ip) + b_imp; pos_ = pos; pos += len(ip)
        if b_imp:
            idx, cnt = np.unique(np.concatenate([ip, np.minimum(np.searchsorted(Cl, rng.random(b_imp) * Cl[-1], side="right"), n - 1)]), return_counts=True)
            w = cnt / (n * nt * ((len(ip) / nt) * (~vis[idx]) / (n - pos_) + (b_imp / nt) * pl[idx]))
        else: idx = ip; cnt = np.ones(len(ip)); w = np.full(len(ip), (n - pos_) / n / len(ip))
        vis[ip] = True; Y = W if S is None else W - b1 * S
        cur = prob.residuals(Y, idx); P = np.maximum(prob.probabilities(cur, idx), 1e-300); lp = np.log(P); T = np.maximum(prob.probabilities(R[idx], idx), 0.0); lT = np.log(np.maximum(T, 1e-300))
        if o["sens"]:                                                  # ---- measured sensitivity of the logits of a row to the travel
            old = seen[idx] & (trav - tvis[idx] > 3.0 * sp); j = idx[old]
            if len(j):
                dz = lp[old] - lT[old]; s2 = ((dz.max(1) - dz.min(1)) / (trav - tvis[j])) ** 2; f = math.exp(-len(j) / (0.05 * n)); cal0 = f * cal0 + float((w[old] * s2).sum()); cal1 = f * cal1 + float(w[old].sum())
                if cal0 > 0: q2[j] = np.maximum(np.maximum(rows2[j], float(o["sens"]) * q2[j]), m1 * s2 * cal1 / cal0)
        dl = cur - R[idx]; rho = lr * w * pbar * q2[idx]; pred = 0.0
        if heavy:
            pred = ((((lp - lT) @ E.T) * U[idx]) @ E); hv = U[idx].any(1)
            if o["theta"] and hv.any(): qh = rows2[idx][hv][:, None]; tn = 0.9 * tn + float((dl[hv] * pred[hv] * qh).sum()); td = 0.9 * td + float((pred[hv] ** 2 * qh).sum()); th = min(1.0, max(0.0, tn / td)) if td > 0 else 1.0
        if o["own"]:
            v = dl - th * pred if heavy else dl; Dn = newton_row(P, v, rho) + (th * pred if heavy else 0.0); j = np.flatnonzero(rho * np.abs(v).max(1) > 0.2) if o["own"] < 0 else []
            if len(j): lj = lp[j] + (rho[j, None] * th * pred[j] if heavy else 0.0); Dn[j] = own_row(lj, T[j], rho[j])
        else: Dn = dl
        g = Gbar + lam * Y
        if heavy:
            both = prob.backproject(np.hstack([w[:, None] * (Dn - th * pred), Dn, pred]), idx); g += th * (Q @ (Hh @ (Q.T @ Y).ravel()).reshape(K1, d) - ch)
        else: both = prob.backproject(np.hstack([w[:, None] * Dn, Dn]), idx)
        g += both[:K]; Gbar += both[K:2 * K] / n; R[idx] += Dn; Pn = np.maximum(prob.probabilities(R[idx], idx), 0.0); kn = np.maximum(1.0 - (Pn * Pn).sum(1), 0.0)
        if dfl > 0:
            if kron: Dg += prob.backproject((kn - kap[idx])[:, None], idx, squared=True)[0] / n
            else: PQ = Pn @ Q; cn = Pn @ Q2 - PQ * PQ; Dg += prob.backproject(cn - Cd[idx], idx, squared=True) / n; Cd[idx] = cn
        kap[idx] = kn; tvis[idx] = trav; seen[idx] = True; window.append(idx)
        if len(window) > 4 * wb + 64: window = window[-wb:]
        if heavy:                                                      # ---- the curvatures kept in the table
            ch += both[2 * K:] / n; a = kap * q2; u = Pn[:, ia] * Pn[:, ic]; hv = a[idx] > float(o["heavy"]) * float(a.mean()); u = np.where(hv[:, None] & (u > 0.05 * u.sum(1, keepdims=True)), u, 0.0)
            dU = u - U[idx]; dU[np.abs(dU) <= float(o["htol"]) * np.maximum(u, U[idx])] = 0.0; lo = ~hv & U[idx].any(1) & (a[idx] > 0.3 * float(o["heavy"]) * float(a.mean())); dU[lo] = 0.0
            j = np.flatnonzero(dU.any(1))
            if len(j):
                # c = mean of C_i l_i x_i^T at the logits of the entry: the change of U on the entry's present logits; the shift of the logits is in `pred` + own move
                lj = np.log(np.maximum(Pn, 1e-300)); Hh += gram_sum(idx[j], dU[j] / n); ch += prob.backproject(((lj @ E.T) * np.where(dU != 0, dU, 0.0)) @ E, idx) / n; U[idx] += dU; npaid += int(np.count_nonzero(dU))
            mv = (((np.log(np.maximum(Pn, 1e-300)) - lp) @ E.T) * (U[idx] - dU)) @ E; ch += prob.backproject(mv, idx) / n      # the own move of the logits
        # ---- first moment and step
        if o["gate"] and S is not None and float(np.vdot(g, S)) < 0: m[...] = 0.0; bias = False; nres += 1
        m *= b1; m += (1.0 - b1) * g; bprod *= b1; mh = m / (1.0 - bprod) if bias else m
        Mr = Q.T @ mh; N = Q @ (Ea @ ((Ea.T @ Mr @ Eb) * den) @ Eb.T if kron else (op @ Mr.ravel()).reshape(K1, d))
        ln = lr * math.sqrt(max(float(np.vdot(N @ Sigma, N)), 0.0)); eta = lr
        if ln > float(o["clip"]): eta *= float(o["clip"]) / ln; ln = float(o["clip"]); nclip += 1
        S = eta * N
        if HOOK is not None: HOOK(dict(locals()))
        W -= S; trav += ln; sp = 0.8 * sp + 0.2 * ln; t += 1
        if not o["gate"]: S = None
        if t % (period * core.REMEAN_PASSES) == 0: Gbar[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    LAST.clear(); LAST.update({"updates": t, "clipped": nclip, "resets": nres, "travel": trav, "theta": th, "lr": lr, "paid_per_row": npaid / n, "psi": psi, "queued_per_row": 0})
    return W


def run_mc(prob, cfg, seed, rec, opt):
    return run_al(prob, {}, seed, rec, {k: v for k, v in opt.items() if k != "dbg"})
