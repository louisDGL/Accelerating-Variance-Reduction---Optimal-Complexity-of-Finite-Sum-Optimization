"""Engine of al_1 (lineage integ_large, second round of the Adam study): Adam fed by a table of residuals, for dense data with few features.

Row i of the table holds its residual R_i (0 at the start), the curvature kappa_i = 1 - |p_i|^2, a squared length q_i (|x_i|^2 at the start) and, for the few HEAVY rows
only, one curvature weight p_ia p_ic per pair of classes: C_i = sum_pairs p_ia p_ic (e_a - e_c)(e_a - e_c)^T.  Running sums over the table, updated with the batch:
    Gbar = mean_i R_i x_i^T,   H = mean_i C_i (x) x_i x_i^T and c = mean_i C_i l_i x_i^T over the heavy rows (l_i the logits of the row at its last visit).

One update, b = 128 rows (all symbols are those of the code):
    Y = W - beta1 S                                                              look-ahead; S the last step, Y = W at the start and after a reset
    rows: the next b - b_imp rows of the pass's permutation and b_imp = share b psi rows drawn from pl ~ (kappa + mean kappa) q;
          w_i = 1/(n b Q_i), Q_i the density of this mixture over the rows not yet visited in the pass (visit weight)
    q_i = max(|x_i|^2, q_i/2, mean|x|^2 s_i^2 / mean s^2), s_i = change of the logits of row i since its last visit / travel of the iterates meanwhile
    e_i = th C_i (l_i(Y) - l_i)                                                  predicted change of the residual (heavy rows; 0 for the others), th in [0, 1] a regression
    D_i = softmax(l_i(Y) - rho_i (D_i - e_i)) - (R_i + e_{y_i}), rho_i = lr w_i (tr V^P / tr V^) q_i     change of the entry AFTER the row's own move; solved exactly
    g = Gbar + th (H[Y] - c) + lam Y + sum_B w_i (D_i - e_i) x_i^T;   R_i += D_i;  the sums and, for heavy rows, C_i follow
    m = beta1 m + (1 - beta1) g   (m = 0 first when <g, S> < 0)
    V = beta2 V + (1 - beta2) (curvature of the last max(2 b, (1 + psi) (K-1) d) rows visited, heavy ones left out)          at updates 8, 16, 32, ... and then every quarter of a pass
    V^ = V / (1 - beta2^k) + (n / rows seen) H, its diagonal at least half of the exact diagonal of the table's curvature
    S = lr (V^ + lam I)^(-p) m^,   p = 1 - psi_e psi,   lr = min(c b / tr(V^P), 1 / max eig(V^P));   |S|_Sigma <= 1;   W = W - S
psi = 1 - (mean |x|^2)^2 / mean |x|^4 measures the dispersion of the row lengths (0 for equal lengths).  A row is heavy when kappa_i q_i > heavy times the mean.
Charges: b gradients per update (residuals), one gradient per row of the start value of V, 1/n matrix pass per (row, pair of classes) of every Gram product.
The switches of DEF below exist for the ablation; al_1 changes only c."""
import math, os, sys
import numpy as np
from scipy.special import wrightomega
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEF = {"c": 0.12, "beta1": 0.9, "beta2": 0.5, "psi_e": 1.0 / 3.0, "expo": None, "mu": 1.0, "share": 0.5, "heavy": 3.0, "theta": True, "own": -1, "top": 1.0, "sens": 0.5,
       "gate": True, "clip": 1.0, "dfl": 0.5, "ltr": False, "hscale": True, "pairs": 2.0, "htol": 0.3, "kron": 512, "first": 8, "cap": 0.25, "s0": 4.0}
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
    """First Newton step of the same equation, (I + rho (diag P - P P^T))^(-1) v: used when the row hardly moves itself (rho |v| <= 0.2)."""
    a = 1.0 / (1.0 + rho[:, None] * P); aq = a * P; av = a * v
    return av + rho[:, None] * aq * (P * av).sum(1, keepdims=True) / aq.sum(1, keepdims=True)


def run_al(prob, cfg, seed, rec, opts):
    o = dict(DEF); o.update(opts)
    n, K, d, lam, b, c = prob.n, prob.K, prob.d, prob.lam, prob.b, float(cfg.get("c", o["c"]))
    b1, b2, K1, D, dfl, hvy = float(o["beta1"]), float(o["beta2"]), K - 1, (K - 1) * d, float(o["dfl"]), float(o["heavy"])
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rows2 = prob.feature_stats()[0]; m1 = float(rows2.mean()); psi = 1.0 - m1 * m1 / float((rows2 * rows2).mean())
    p = 1.0 - float(o["psi_e"]) * psi if o["expo"] is None else float(o["expo"]); b_imp = int(round(b * float(o["share"]) * psi)); bp = b - b_imp
    kron = D > int(o["kron"]); dim = d if kron else D; s_rows = int(min(n, max(2 * b, round(float(o["mu"]) * (1.0 + psi) * dim)))); heavy = hvy > 0 and not kron
    Q = core.gauge_basis(K); Q2 = Q * Q; ia, ic = np.triu_indices(K, 1); L = len(ia); E = np.zeros((L, K)); E[np.arange(L), ia] = 1.0; E[np.arange(L), ic] = -1.0
    EQ = E @ Q; QQ = np.einsum("la,lc->lac", EQ, EQ).reshape(L, -1)
    W, m, Gbar, S = np.zeros((K, d)), np.zeros((K, d)), np.zeros((K, d)), None
    R, kap, q2 = np.zeros((n, K)), np.full(n, 1.0 - 1.0 / K), rows2.copy()
    tvis, seen, vis = np.zeros(n), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    if heavy: U = np.zeros((n, L)); H = np.zeros((D, D)); ch = np.zeros((K, d))
    c2 = prob.feature_stats()[1] ** 2                                   # exact diagonal of the curvature at the table points (no access to other rows)
    if kron: Dg = c2 * (1.0 - 1.0 / K)
    else: Cd = np.full((n, K1), 1.0 / K); Dg = np.tile(c2 / K, (K1, 1))
    rec.note_memory(n * K + 6 * n + 4 * K * d + 3 * dim * dim + d * d + (0 if kron else n * K1) + (n * L + D * D + K * d if heavy else 0))

    def gram_sum(rr, u):
        """sum over the pairs of classes l of (e_a - e_c)(e_a - e_c)^T (x) X[rr]^T diag(u[:, l]) X[rr]; one charge per nonzero weight."""
        ls = [l for l in range(L) if u[:, l].any()]; Gs = []
        for l in ls: sel = np.flatnonzero(u[:, l]); Gs.append(prob.weighted_gram(rr[sel], u[sel, l]).ravel())
        return (QQ[ls].T @ np.array(Gs)).reshape(K1, K1, d, d).transpose(0, 2, 1, 3).reshape(D, D) if ls else np.zeros((D, D))

    def factor():
        """P = (V^ + lam I)^(-p) from the eigenvectors of V^; tr(V^P), its largest eigenvalue, tr(V^P) / tr V^."""
        nonlocal op, den, Ea, Eb, trvp, top, pbar
        if kron:
            Bf = B / wV; j = np.arange(d)
            if dfl > 0: Bf[j, j] = np.maximum(Bf[j, j], dfl * Dg / float(kap.mean()))
            a, Ea = np.linalg.eigh(A / wV); h, Eb = np.linalg.eigh(Bf); h = np.outer(np.maximum(a, 0.0), np.maximum(h, 0.0)); den = (h + lam) ** -p; hd = h * den
        else:
            M = V / wV; j = np.arange(D)
            if heavy: M = M + H * (n / max(1, int(np.count_nonzero(seen))) if o["hscale"] else 1.0)       # first pass: the rows seen stand for all rows
            if dfl > 0: M[j, j] = np.maximum(M[j, j], dfl * Dg.ravel())
            h, Ev = np.linalg.eigh(0.5 * (M + M.T)); h = np.maximum(h, 0.0); w_ = (h + lam) ** -p; op = (Ev * w_) @ Ev.T; hd = h * w_
        trvp = float(np.vdot(op, V)) / wV if heavy and o["ltr"] else float(hd.sum()); top, pbar = float(hd.max()), float(hd.sum()) / max(float(h.sum()), 1e-300)

    # ---- V at W_0 is I/K (x) Sigma
    s0 = min(n, int(round(float(o["s0"]) * d * (1.0 + psi)))); pi0 = np.minimum(1.0, s0 * (0.5 / n + 0.5 * rows2 / rows2.sum())) if s0 < n else np.ones(n)
    rr = np.flatnonzero(rng.random(n) < pi0); Sigma = prob.weighted_gram(rr, 1.0 / (n * pi0[rr])); wV = 1.0 - b2; op = den = Ea = Eb = None; trvp = top = pbar = 1.0
    if kron: A, B = (1.0 - b2) * np.eye(K1) / K, (1.0 - b2) * Sigma
    else: V = (1.0 - b2) * np.kron(np.eye(K1) / K, Sigma)
    factor(); period = max(1, round(n / b)); law_every = max(1, round(n / (20 * b))); cap = max(1, round(float(o["cap"]) * period))
    order = rng.permutation(n); pos = t = 0; next_f = gap_f = int(o["first"]); wb = max(1, int(math.ceil(s_rows / b)))
    window, trav, sp, cal0, cal1, bprod, bias, tn, td, th = [], 0.0, 0.0, 0.0, 0.0, 1.0, True, 0.0, 0.0, 1.0; nres = nclip = npaid = 0
    while not rec.stop and rec.room(b):
        if pos >= n: pos = 0; vis[:] = False; order = rng.permutation(n)
        if b_imp and t % law_every == 0: a_ = (kap + kap.mean()) * q2; pl = 0.1 / n + 0.9 * a_ / a_.sum(); Cl = np.cumsum(pl)
        if t >= next_f:                                                 # ---- second moment: the last rows visited, each weighted by its expected number of visits
            nw = min(wb, len(window)); rr, cnt = np.unique(np.concatenate(window[-wb:]), return_counts=True); w = cnt / (n * nw * (bp / n + (b_imp * pl[rr] if b_imp else 0.0)))
            if heavy: keep = ~U[rr].any(1); rr, w = rr[keep], w[keep]
            Pr = np.maximum(prob.probabilities(R[rr], rr), 0.0)
            if kron:
                PQ = Pr @ Q; Ar = (Q.T * (w @ Pr)) @ Q - (PQ * w[:, None]).T @ PQ; wk = w * np.maximum(1.0 - (Pr * Pr).sum(1), 0.0); kb = max(float(wk.sum()), 1e-300)
                A = b2 * A + (1.0 - b2) * Ar; B = b2 * B + (1.0 - b2) * prob.weighted_gram(rr, wk) / kb
            else:
                u = Pr[:, ia] * Pr[:, ic] * w[:, None]
                if o["pairs"] < L: thr = u.sum(1, keepdims=True) / float(o["pairs"]); u = np.where(rng.random(u.shape) * thr < u, np.maximum(u, thr), 0.0)   # unbiased: about two pairs per row
                V = b2 * V + (1.0 - b2) * gram_sum(rr, u)
            wV = b2 * wV + (1.0 - b2); factor(); next_f = t + gap_f; gap_f = min(cap, 2 * gap_f); window = window[-wb:]
        lr = min(c * b / max(trvp, 1e-300), float(o["top"]) / top) if o["top"] > 0 else c * b / max(trvp, 1e-300)
        # ---- the batch and its weights
        ip = order[pos:pos + bp]; nt = len(ip) + b_imp; left = n - pos; pos += len(ip)
        if b_imp:
            idx, cnt = np.unique(np.concatenate([ip, np.minimum(np.searchsorted(Cl, rng.random(b_imp) * Cl[-1], side="right"), n - 1)]), return_counts=True)
            w = cnt / (n * nt * ((len(ip) / nt) * (~vis[idx]) / left + (b_imp / nt) * pl[idx]))
        else: idx = ip; w = np.full(len(ip), left / n / len(ip))
        vis[ip] = True; Y = W if S is None else W - b1 * S
        cur = prob.residuals(Y, idx); P = np.maximum(prob.probabilities(cur, idx), 1e-300); lp = np.log(P); T = np.maximum(prob.probabilities(R[idx], idx), 0.0); lT = np.log(np.maximum(T, 1e-300))
        if o["sens"]:                                                   # ---- measured sensitivity of the logits of a row to the travel
            old = seen[idx] & (trav - tvis[idx] > 3.0 * sp); j = idx[old]
            if len(j):
                dz = lp[old] - lT[old]; s2 = ((dz.max(1) - dz.min(1)) / (trav - tvis[j])) ** 2; f = math.exp(-len(j) / (0.05 * n)); cal0 = f * cal0 + float((w[old] * s2).sum()); cal1 = f * cal1 + float(w[old].sum())
                if cal0 > 0: q2[j] = np.maximum(np.maximum(rows2[j], float(o["sens"]) * q2[j]), m1 * s2 * cal1 / cal0)
        # ---- the change of the entries, after the row's own move
        dl = cur - R[idx]; rho = lr * w * pbar * q2[idx]; e = 0.0
        if heavy:
            pred = (((lp - lT) @ E.T) * U[idx]) @ E; hv = U[idx].any(1)
            if o["theta"] and hv.any(): qh = rows2[idx][hv][:, None]; tn = 0.9 * tn + float((dl[hv] * pred[hv] * qh).sum()); td = 0.9 * td + float((pred[hv] ** 2 * qh).sum()); th = min(1.0, max(0.0, tn / td)) if td > 0 else 1.0
            e = th * pred
        if o["own"]:
            v = dl - e; Dn = newton_row(P, v, rho) + e; j = np.flatnonzero(rho * np.abs(v).max(1) > 0.2) if o["own"] < 0 else []
            if len(j): Dn[j] = own_row(lp[j] + (rho[j, None] * e[j] if heavy else 0.0), T[j], rho[j])
        else: Dn = dl
        both = prob.backproject(np.hstack([w[:, None] * (Dn - e), Dn] + ([pred] if heavy else [])), idx); g = Gbar + lam * Y + both[:K]
        if heavy: g += th * (Q @ (H @ (Q.T @ Y).ravel()).reshape(K1, d) - ch)
        Gbar += both[K:2 * K] / n; R[idx] += Dn; Pn = np.maximum(prob.probabilities(R[idx], idx), 0.0); kn = np.maximum(1.0 - (Pn * Pn).sum(1), 0.0)
        if kron: Dg += prob.backproject((kn - kap[idx])[:, None], idx, squared=True)[0] / n
        else: PQ = Pn @ Q; cn = Pn @ Q2 - PQ * PQ; Dg += prob.backproject(cn - Cd[idx], idx, squared=True) / n; Cd[idx] = cn
        kap[idx] = kn; tvis[idx] = trav; seen[idx] = True; window.append(idx)
        if len(window) > 4 * wb + 64: window = window[-wb:]
        if heavy:                                                       # ---- the curvatures kept in the table: heavy rows, pairs above 5 % of the row's sum, changes above htol
            lj = np.log(np.maximum(Pn, 1e-300)); a = kap * q2; am = hvy * float(a.mean()); u = Pn[:, ia] * Pn[:, ic]; hv = a[idx] > am; Uo = U[idx]
            u = np.where(hv[:, None] & (u > 0.05 * u.sum(1, keepdims=True)), u, 0.0); dU = u - Uo; dU[np.abs(dU) <= float(o["htol"]) * np.maximum(u, Uo)] = 0.0
            dU[~hv & Uo.any(1) & (a[idx] > 0.3 * am)] = 0.0; j = np.flatnonzero(dU.any(1)); zc = pred + ((((lj - lp) @ E.T) * Uo) @ E)                # C_old times the shift of the entry's logits
            if len(j): H += gram_sum(idx[j], dU[j] / n); U[idx] = Uo + dU; npaid += int(np.count_nonzero(dU)); zc += ((lj @ E.T) * dU) @ E
            ch += prob.backproject(zc, idx) / n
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
    LAST.clear(); LAST.update({"updates": t, "clipped": nclip, "resets": nres, "travel": trav, "theta": th, "lr": lr, "paid_per_row": npaid / n, "psi": psi})
    return W


def run_mc(prob, cfg, seed, rec, opt):
    return run_al(prob, cfg, seed, rec, {k: v for k, v in opt.items() if k != "dbg"})
