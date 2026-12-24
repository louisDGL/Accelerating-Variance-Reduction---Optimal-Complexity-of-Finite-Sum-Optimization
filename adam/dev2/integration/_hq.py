"""_hx: Adam's recurrences fed by a table that remembers the curvature of the rows that matter (orchestrator, 24 Dec 2026, second prototype).
Dense data, D = (K-1) d moderate.  Row i of the table: residual R_i, log-probabilities l_i at its last visit, curvatures U_il >= 0 of the pairs of classes
l = (a, c) (0: not paid).  C_i = sum_l U_il (e_a - e_c)(e_a - e_c)^T.
    g_t = Gbar + lam W + (H_h[W] - c_h) + weighted sum over the batch of (r_i(W) - R_i - C_i (l_i(W) - l_i)) x_i^T
          (weight of a row: number of rows of its group not yet visited in the present cycle, over n times the number of rows of the group in the batch)
    m_t = beta1 m + (1-beta1) g,   V_t = H_h + memory (beta2) of the curvature of sampled unpaid rows,   W <- W - lr (V_t + lam I)^(-1) m^
Rules: which curvatures are paid (choose_tau), which rows have a short cycle of their own (choose_group), how far one update may go (trust radius: the stored
log-probabilities predict how much the residual of a visited row should have changed; the radius is the travel at which this prediction is off by a share rho)."""
import math, os, sys
import numpy as np
import scipy.linalg
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEF = {"c": 3.0, "beta1": 0.0, "gate": False, "beta2": 0.5, "burn": 8, "burn_lr": 1.0, "a0": 3.0, "k0": 2.0, "trav0": 3.0, "expo0": None, "c0": 45.0,
       "rows_mult": 8.0, "rows_min": 512, "pairs": 2.0, "first": 2, "growth": 2.0, "cap": 0.5, "price": 2.0, "share2": True,
       "pay": True, "chi": 1.0, "tol": 0.5, "flush": 20, "rmin": 3e-5, "group": True, "gmax": 0.25, "gset": 8,
       "thin": 0.0, "tmax": 3.0, "trust": True, "rho": 0.2, "rad0": 3.0, "clip": 1.0, "ridge": 1.0, "dfloor": 1.0, "queue": True, "sens": True, "ommin": 0.0, "tau0": 1.0, "om": 1.0, "qcap": 0.5, "qset": 50, "grule": "noise", "gk": 3.0, "gmul": 1.0, "gw": "visit", "pm": 0.0, "kappa": 0.0, "sat": False, "kap0": 0.0, "std": False, "sec": 0.0, "secdec": 0.5, "life": False, "nu0": 1.0, "theta": False, "thV": False, "zth": False, "thmem": 0.05, "diagn": 0, "dbg": False}
LAST = {}


def speed(r):
    """Predicted decrease (natural log) of the gap per pass for a noise r (map of work/sched.py, exact curvature, best step)."""
    return np.maximum(1.56 + 0.5 * np.log(1.0 / r) - 1.25 * r, 0.05)


def choose_tau(v, D, n, o, nu2=0.0):
    """v: (rows seen, pairs), mean over the rows of sum_l v_il = D. Pays the m largest curvatures, m maximizing speed(r_m) / (1 + chi m/n)."""
    ns = len(v); s = np.sort(v[v > 1e-3 * D / v.shape[1]].ravel())[::-1].astype(np.float64)
    tail = np.concatenate([np.cumsum((s * s)[::-1])[::-1], [0.0]]); m = np.arange(len(s) + 1)
    r = (tail + nu2 * (tail[0] - tail)) / ns / (n * D) + o["rmin"]
    E = speed(r) / (1.0 + o["chi"] * m / ns * ((0.25 + min(1.0, math.sqrt(nu2) / o["tol"])) if o["life"] else 1.0)); j = int(np.argmax(E))
    return (s[j] if j < len(s) else 0.0) if j > 0 else math.inf, j / ns, 1 / r[0], 1 / r[j]


def choose_group(a, D, n, o):
    """The m rows of largest a get a share f of each batch: r(m, f) = (light part/(1-f)^2 + heavy part (m/(n f))^2), decrease per pass (1-f) speed(r)."""
    q = np.sort(a)[::-1].astype(np.float64) * (D / a.mean()); cs = np.concatenate([[0.0], np.cumsum(q * q)]); tot = cs[-1]; z = 1.0 / (n * n * D)
    best = (float(speed(tot * z + o["rmin"])), 0, 0.0); ms = np.unique(np.clip(np.round(n * np.geomspace(2e-4, 0.3, 40)).astype(int), 4, n - 1))
    for f in (1 / 32, 1 / 16, 1 / 8, 3 / 16, 1 / 4, 3 / 8, 1 / 2):
        if f <= o["gmax"]:
            r = ((tot - cs[ms]) / (1 - f) ** 2 + cs[ms] * np.minimum(1.0, ms / (n * f)) ** 2) * z + o["rmin"]
            E = (1 - f) * speed(r); j = int(np.argmax(E))
            if E[j] > best[0] + 0.02: best = (float(E[j]), int(ms[j]), f)
    return best[1], best[2]


def radius(kap, ell, o):
    """A stored row can be trusted while its logits have moved by less than about 1 + its margin log(1/(2 kap)); ell: its length over the root mean square."""
    return o["tau0"] * (1.0 + np.maximum(0.0, np.log(0.5 / np.maximum(kap, 1e-12)))) / ell


def run_hx(prob, cfg, seed, rec, opts):
    o = dict(DEF); o.update(opts)
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    c = float(cfg.get("c", o["c"])); b1, b2 = float(o["beta1"]), float(o["beta2"]); K1, D = K - 1, (K - 1) * d
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rows2 = prob.feature_stats()[0]; rowsE = rows2
    if o["std"]:                                                       # row norms in units of the root mean square of each feature; charged as one product of the data with a vector
        cols = prob.feature_stats()[1]; s2 = cols * cols; rows2 = (prob._X * prob._X) @ (1.0 / (s2 + 1e-3 * s2.mean())); prob.grads += n / (2.0 * K)
    Q = core.gauge_basis(K); ia, ic = np.triu_indices(K, 1); L = len(ia); qs = Q[ia] - Q[ic]; QQ = np.einsum("la,lc->lac", qs, qs).reshape(L, -1)
    E = np.zeros((L, K)); E[np.arange(L), ia] = 1.0; E[np.arange(L), ic] = -1.0
    W = np.zeros((K, d)); m = np.zeros((K, d)); R = np.zeros((n, K)); LP = np.full((n, K), -math.log(K)); U = np.zeros((n, L))
    Gbar = np.zeros((K, d)); ch = np.zeros((K, d)); Hh = np.zeros((K1, d, K1, d)); VL = np.zeros((K1, d, K1, d)); wt = 0.0
    kap = np.full(n, 1.0 - 1.0 / K); seen = np.zeros(n, dtype=bool); vv = np.zeros((n, L), dtype=np.float32); Tq = np.zeros((K1, d)); wq = np.zeros((n, K1))
    tvis = np.zeros(n); rec.note_memory(2 * n * K + 2 * n * L + n * K1 + 5 * K * d + 4 * D * D)

    def grams(rows, w):
        """sum over the pairs of (q_l q_l^T) (x) X[rows]^T diag(w[:, l]) X[rows]; one charge per nonzero weight."""
        Gs, ls = [], []
        for l in range(L):
            sel = np.flatnonzero(w[:, l])
            if len(sel): Gs.append(prob.weighted_gram(rows[sel], w[sel, l]).ravel()); ls.append(l)
        return (QQ[ls].T @ np.array(Gs)).reshape(K1, K1, d, d).transpose(0, 2, 1, 3) if ls else 0.0

    period = max(1, round(n / b)); burn = int(min(o["burn"], max(1, n // (4 * b)))); every = max(1, round(n / (o["flush"] * b)))
    s0 = min(n, int(max(o["rows_min"], o["rows_mult"] * D)))
    next_v, gap_v, vis, first_v = 0, int(o["first"]), [], True
    next_f, pend, tau, share, tau_at = burn + every, [], math.inf, 0.0, [n / 16, n / 8, n / 4, n / 2]
    inG = np.zeros(n, dtype=bool); Gl = np.zeros(0, dtype=np.int64); bG = posG = 0; next_g = burn; every_g = max(1, round(n / (o["gset"] * b)))
    order = rng.permutation(n); todo = np.ones(n, dtype=bool); nleft = n_k = n; pos = 0; nround = 0; credit = rng.random(n); tw = np.ones(n)
    ell0 = np.sqrt(rows2 / rows2.mean()); ell = ell0.copy(); next_q = burn + 1; every_q = max(1, round(n / (o["qset"] * b))); sp_ = 0.0; queue = np.zeros(0, dtype=np.int64); rad_q = math.inf; nq = 0
    was_half = None; was_p = 1.0; invr = n / D; travel = 0.0; zn = zd = 0.0; zeta = 0.0; th_n = th_d = 0.0; theta = th_op = 1.0; Sec = np.zeros((D, D)); gprev = None; nsec = 0; ya = yb = yc = 0.0; nu2 = o["nu0"]; un = ud = 0.0
    t = t0 = nclip = nres = paid = nfeed = 0; Sprev = None; lam_op = math.inf; op = cf = None; Sig = None; phi_l = 1.0; burn_idx = core.batches(prob, seed, b, "rr")
    while not rec.stop and rec.room(b):
        nb0 = b
        if pos >= n_k:                                                 # ---- a new round
            pos = 0; nround += 1; sel = np.arange(n)
            if o["thin"] > 0:
                a = rows2 * kap; T = np.minimum(1.0 + np.maximum(0.0, np.log(a.mean() / np.maximum(a, 1e-300))) / o["thin"], o["tmax"])
                credit += 1.0 / T; sel = np.flatnonzero(credit >= 1.0 - 1e-9); credit[sel] -= 1.0; tw[:] = T
            order = rng.permutation(sel); n_k = len(sel); todo[:] = False; todo[order] = True; todo[inG] = False; nleft = int(todo.sum())
        if o["queue"] and t >= next_q:                                 # ---- rows whose radius of validity is exceeded, or will be before the next look
            sr = np.flatnonzero(was); ra = radius(kap[sr], ell[sr], o); rad_q = o["om"] * b / max(float((1.0 / ra).sum()), 1e-300)
            if o["ommin"] > 0 and len(ra): rad_q = min(rad_q, o["ommin"] * float(ra.min()))
            over = travel + sp_ * every_q - tvis[sr] - ra; j = np.flatnonzero(over > 0); cap = int(o["qcap"] * b * every_q)
            if len(j) > cap: j = j[np.argpartition(-(over[j] / ra[j]), cap)[:cap]]
            queue = rng.permutation(sr[j]); bG = min(int(o["qcap"] * b), int(math.ceil(len(queue) / every_q))); next_q = t + every_q; nq += len(queue)
        if o["group"] and not o["queue"] and t >= next_g:                                 # ---- the rows with a short cycle of their own
            if o["grule"] == "norm":                                   # visits in proportion to the length of the row: k_i = gmul sqrt(a_i / mean a), for the rows with k_i >= gk
                ki = o["gmul"] * np.sqrt(rows2 * kap / max(float((rows2 * kap).mean()), 1e-300)); hv_ = np.flatnonzero(ki >= o["gk"]); mg = min(len(hv_), n // 2)
                kg = float(np.sort(ki)[::-1][:mg].mean()) if mg else 0.0; fg = min(o["gmax"], mg * kg / (mg * kg + n - mg)) if mg else 0.0
                if mg: fg = max(fg, 1.0 / b)
            else: mg, fg = choose_group(rows2 * kap, D, n, o)
            bG = int(round(fg * b)); next_g = t + every_g
            Gl = np.argpartition(-(rows2 * kap), mg)[:mg] if mg else np.zeros(0, dtype=np.int64)
            inG[:] = False; inG[Gl] = True; Gl = rng.permutation(Gl); posG = 0; nleft = int(np.count_nonzero(todo & ~inG))
        newop = False
        if t >= next_v:                                                # ---- second moment: the curvature of a sample of the unpaid rows
            if first_v:
                take = rng.random(n) < np.minimum(1.0, s0 * (0.5 / n + 0.5 * rows2 / rows2.sum())); rows = np.flatnonzero(take)
                w = 1.0 / np.minimum(1.0, s0 * (0.5 / n + 0.5 * rows2 / rows2.sum()))[rows] / n
                Sig = prob.weighted_gram(rows, w); S = np.zeros_like(VL); first_v = False; next_v = int(o["first"])
                for x in range(K1): S[x, :, x, :] = Sig / K
            else:                                                      # rows visited since the last feed: their gradients are paid already
                pool = np.unique(np.concatenate(vis)); vis = []; g_ = inG[pool]; nG_ = int(inG.sum())
                wr = np.where(g_, nG_ / max(1, np.count_nonzero(g_)), tw[pool] * (n - nG_) / max(1e-9, float(tw[pool][~g_].sum()))) / n
                P = np.exp(LP[pool]); u = P[:, ia] * P[:, ic] * (U[pool] == 0) * wr[:, None]; z = u * rows2[pool][:, None]; ztot = float(z.sum())
                full = float((P[:, ia] * P[:, ic] * (wr * rows2[pool])[:, None]).sum()); phi_l = ztot / max(full, 1e-300)
                bud = o["pairs"] * s0 * (phi_l ** 2 if o["share2"] else 1.0)
                if np.count_nonzero(z) > bud and ztot > 0:             # at most `bud` pairs, by thresholded sampling (unbiased)
                    q = np.sort(z[z > 0])[::-1]; cs = np.cumsum(q[::-1])[::-1]; k = np.arange(len(q)); bud = max(bud, 1.0)
                    th = cs / np.maximum(bud - k, 1e-300); j = np.flatnonzero((bud - k > 0) & (q <= th)); th = th[j[0]] if len(j) else q[-1]
                    pr = np.minimum(1.0, z / th); u = np.where(rng.random(z.shape) < pr, u / np.maximum(pr, 1e-300), 0.0)
                S = grams(pool, u); cost = np.count_nonzero(u) / n
                gap_v = int(gap_v * o["growth"]) if t > o["first"] else gap_v
                next_v = t + max(1, min(gap_v, int(round(max(o["cap"], o["price"] * cost) * period))))
            bk = 0.0 if t * b < n else b2                              # first pass: only the last sample (the curvature changes fast)
            VL = bk * VL + (1 - bk) * S; wt = bk * wt + (1 - bk); newop = True; nfeed += 1; Sec *= o["secdec"]
        if t >= next_f and pend:                                       # ---- curvatures that are paid one by one
            rr = np.unique(np.concatenate(pend)); pend = []; seen[rr] = True; P = np.exp(LP[rr]); tgt = P[:, ia] * P[:, ic]; vv[rr] = tgt * rows2[rr][:, None]
            ns = int(seen.sum()); newtau = False
            if o["pay"] and ((tau_at and ns >= tau_at[0]) or t >= next_tau):
                while tau_at and ns >= tau_at[0]: tau_at.pop(0)
                next_tau = t + max(1, period // 2) if not tau_at else math.inf
                scale = D / max(float(vv[seen].sum()) / ns, 1e-300); tau, share, r_all, r_paid = choose_tau(vv[seen] * scale, D, n, o, (nu2 if o["life"] else 0.0)); tau /= scale; newtau = True; invr = float(r_paid)
                if o["dbg"]: print(f"dbg t={t} {prob.grads / n:.2f}+{prob.matrix:.2f} share {share:.4f} 1/r {r_all:.1f} -> {r_paid:.1f} group {len(Gl)} x {bG} light {phi_l:.2f} zeta {zeta:.3f} travel {travel:.1f}", flush=True)
            if newtau and tau < math.inf:
                ex = np.setdiff1d(np.flatnonzero(seen & (vv.max(1) > tau) & ~U.any(1)), rr, assume_unique=True)
                if len(ex): rr = np.concatenate([rr, ex]); P = np.exp(LP[rr]); tgt = P[:, ia] * P[:, ic]
            if tau < math.inf:
                dU = tgt - U[rr]; dU = np.where(np.abs(dU) * rows2[rr][:, None] > tau * np.where(U[rr] > 0, o["tol"], 1.0), dU, 0.0); q = np.flatnonzero(dU.any(1))
                if len(q):
                    Hh = Hh + grams(rr[q], dU[q] / n); ch += prob.backproject(((LP[rr[q]] @ E.T) * dU[q]) @ E, rr[q]) / n
                    U[rr[q]] += dU[q]; paid += int(np.count_nonzero(dU)); newop = True
            next_f = t + every
        lam_t = max(lam, o["ridge"] / ((t + 1) * b)) if nround == 0 else lam   # with m rows seen, the ridge that m rows would have
        half = nround == 0 and o["expo0"] is not None
        pt = 1.0 - 0.5 / (1.0 + (t + 1) * b / (o["pm"] * D)) if o["pm"] > 0 and nround == 0 else 1.0      # V is trusted as much as the rows behind it
        if newop or half != was_half or (o["pm"] > 0 and (pt == 1.0) != (was_p == 1.0)) or lam_op > 1.25 * lam_t or (o["thV"] and abs(theta - th_op) > 0.15 * th_op):
            th_op = max(theta, 0.05) if o["thV"] else 1.0
            lam_op = lam_t; A = (VL / wt + th_op * Hh).reshape(D, D) + Sec; ns = int(was.sum()) if t else 0
            if o["dfloor"] > 0 and t > burn: A = A + np.diag(th_op * np.maximum(o["dfloor"] * (Tq * (n / max(1, ns))).ravel() - np.einsum("ii->i", (VL / wt + Hh).reshape(D, D)), 0.0))
            was_half = half; was_p = pt
            if pt < 1.0:
                h, Ev = np.linalg.eigh(0.5 * (A + A.T)); h = np.maximum(h, 0.0) + lam_op; op = (Ev * (h ** -pt * h.mean() ** (pt - 1.0))) @ Ev.T; cf = None
            elif half: h, Ev = np.linalg.eigh(0.5 * (A + A.T)); op = (Ev * (np.maximum(h, 0.0) + lam_op) ** -0.5) @ Ev.T; cf = None
            else: cf = scipy.linalg.cho_factor(A + lam_op * np.eye(D), lower=True, check_finite=False)
        if t < burn:                                                   # ---- burn-in: plain minibatch steps, not written in the table
            idx = next(burn_idx); cur = prob.residuals(W, idx); g = prob.backproject(cur, idx) / len(idx) + lam * W
            LP[idx] = np.log(np.maximum(prob.probabilities(cur, idx), 1e-300)); kap[idx] = np.maximum(1.0 - (np.exp(LP[idx]) ** 2).sum(1), 0.0); vis.append(idx)
            if t == 0: was = np.zeros(n, dtype=bool); next_tau = math.inf
        else:                                                          # ---- the estimator
            nG = 0
            if o["queue"]:
                gi = queue[:bG]; queue = queue[len(gi):]; nG = len(gi); nleft -= int(np.count_nonzero(todo[gi])); todo[gi] = False
                sl = order[pos:pos + b - nG]; pos += len(sl); idx = sl[todo[sl]]; todo[idx] = False; nm = len(idx)
                if nG: idx = np.concatenate([idx, gi])
            else:
                sl = order[pos:pos + b - bG]; pos += len(sl); idx = sl[todo[sl] & ~inG[sl]] if bG else sl; todo[idx] = False; nm = len(idx)
            if bG and not o["queue"]: gi = Gl[posG:posG + bG]; nG = len(gi); uG = len(Gl) - posG; posG += nG; idx = np.concatenate([idx, gi])
            if bG and not o["queue"] and posG >= len(Gl): Gl = rng.permutation(Gl); posG = 0
            if len(idx) == 0: continue
            cur = prob.residuals(W, idx); P = np.maximum(prob.probabilities(cur, idx), 1e-300); lp = np.log(P); q2 = rows2[idx]
            dl = cur - R[idx]; dz = lp - LP[idx]
            if o["queue"] and o["sens"]:                               # measured sensitivity of the logits of a row to the travel (at least its relative length)
                oi = was[idx]; ell[idx[oi]] = np.maximum(ell0[idx[oi]], (np.abs(dz[oi]).max(1)) / np.maximum(travel - tvis[idx[oi]], 1e-12))
            pred = ((dz @ E.T) * U[idx]) @ E; old = was[idx]
            if old.any():                                              # how far the stored state predicts the change of the residual
                P0 = np.exp(LP[idx]); pj = P0 * dz; pj -= P0 * pj.sum(1, keepdims=True); f = math.exp(-len(idx) / (0.05 * n)); si = travel - tvis[idx]
                un = f * un + float((((dl - pj) ** 2).sum(1) * q2)[old].sum()); ud = f * ud + float(((dl ** 2).sum(1) * q2)[old].sum()); nu2 = min(1.0, un / ud) if ud > 0 else 0.0
                if o["zth"]:                                           # the part of the change that a common factor of the stored curvatures does not explain
                    ya = f * ya + float(((dl * dl).sum(1) * q2)[old].sum()); yb = f * yb + float(((dl * pj).sum(1) * q2)[old].sum()); yc = f * yc + float(((pj * pj).sum(1) * q2)[old].sum())
                    zd = f * zd + float(((dl ** 2).sum(1) * q2 * si * si)[old].sum()); zeta = math.sqrt(max(ya - yb * yb / max(yc, 1e-300), 0.0) / zd) if zd > 0 else 0.0
                    if o["sat"]: zeta /= max(yb * max(yb, 0.0) / max(ya * yc, 1e-300), 0.05)
                else:
                    zn = f * zn + float((((dl - pj) ** 2).sum(1) * q2)[old].sum()); zd = f * zd + float(((dl ** 2).sum(1) * q2 * si * si)[old].sum())
                    zeta = math.sqrt(zn / zd) if zd > 0 else 0.0
                    if o["sat"]: zeta /= max(1.0 - nu2, 0.05)              # the measure saturates when the residuals do: near nu2 = 1 the true radius is much smaller
            if o["theta"] and tau < math.inf:
                f = math.exp(-len(idx) / (o["thmem"] * n)); th_n = f * th_n + float((dl * pred * q2[:, None]).sum()); th_d = f * th_d + float((pred * pred * q2[:, None]).sum())
                theta = min(1.0, max(0.0, th_n / th_d)) if th_d > 0 else 1.0
            R[idx] = cur; LP[idx] = lp; kap[idx] = np.maximum(1.0 - (P ** 2).sum(1), 0.0); tvis[idx] = travel
            PQ = P @ Q; wn = P @ (Q * Q) - PQ * PQ; Tq += prob.backproject(wn - wq[idx], idx, squared=True) / n; wq[idx] = wn; was[idx] = True
            g = Gbar + lam * W
            if tau < math.inf: g = g + theta * (Q @ (Hh.reshape(D, D) @ (Q.T @ W).ravel()).reshape(K1, d) - ch)
            both = np.hstack([dl, pred])
            bm = prob.backproject(both[:nm], idx[:nm]) if nm else np.zeros((2 * K, d)); bg = prob.backproject(both[nm:], idx[nm:]) if nG else 0.0
            if nm: g = g + (bm[:K] - theta * bm[K:]) * (nleft / n / nm); nleft -= nm
            if nG: g = g + (bg[:K] - theta * bg[K:]) * ((uG if o["gw"] == "visit" and not o["queue"] else nG) / n / nG)
            tot_ = bm + bg; Gbar += tot_[:K] / n; ch += tot_[K:] / n; pend.append(idx); vis.append(idx)
        if o["kappa"] > 0: c = max(1.7, float(cfg.get("kappa", o["kappa"])) * invr)      # lr = kappa b / D_eff, D_eff = n r the noise that is left
        # ---- secant test: the change of the estimator along the last step shows a curvature that V does not have
        if o["sec"] > 0 and gprev is not None and not half:
            sy = -float(np.vdot(Sprev, g - gprev)); sVs = lr_e * float(np.vdot(Sprev, mprev))
            if sy > o["sec"] * sVs > 0:
                qv = lr_e * (Q.T @ mprev).ravel(); up = ((sy - sVs) / (sVs * sVs)) * np.outer(qv, qv); Sec += up; A = A + up; nsec += 1
                cf = scipy.linalg.cho_factor(A + lam_op * np.eye(D), lower=True, check_finite=False)
        # ---- first moment, step
        lr = min(1.0, c * b / n_k) if o["queue"] else min(1.0, c * (b - bG) / n_k)
        if nround == 0:
            lr = max(lr, min(1.0, o["a0"] / (t + 1 + o["k0"] * D / b), o["kap0"] * b / D if o["kap0"] > 0 else 1.0)) if not half else o["c0"] * b / n
        t += 1
        if o["gate"] and Sprev is not None and np.vdot(g, Sprev) < 0: m[...] = 0.0; t0 = t - 1; nres += 1
        m *= b1; m += (1 - b1) * g; mh = m / (1 - b1 ** (t - t0)) if b1 > 0 else m; Mr = (Q.T @ mh).ravel()
        N = Q @ (op @ Mr if cf is None else scipy.linalg.cho_solve(cf, Mr, check_finite=False)).reshape(K1, d); ln = math.sqrt(max(float(np.vdot(N @ Sig, N)), 0.0))
        rad = o["clip"]
        if o["trust"]:                                                 # travel (root mean square change of the logits) allowed in one update
            rad_p = math.sqrt(o["rho"]) / zeta if zeta > 0 else o["rad0"]      # per pass
            rad = min(rad, max(o["trav0"] / t, o["rad0"] * b / n)) if nround == 0 else min(rad, rad_p * (b - bG) / n_k)
        if o["queue"]: rad = min(o["clip"], max(o["trav0"] / t, rad_q) if nround == 0 else rad_q)
        if lr * ln > rad: lr = rad / ln; nclip += 1
        sp_ = 0.7 * sp_ + 0.3 * lr * ln if t > burn + 1 else lr * ln
        travel += lr * ln; Sprev = lr * N; W -= Sprev; gprev = g; mprev = mh; lr_e = lr
        if o["diagn"] and t % int(o["diagn"]) == 0:                    # DIAGNOSIS ONLY: reads the data without charge
            Pn = core.softmax_rows(prob._X @ W.T); At = np.zeros((D, D))
            for x in range(L): At += np.kron(np.outer(qs[x], qs[x]), (prob._X * (Pn[:, ia[x]] * Pn[:, ic[x]])[:, None]).T @ prob._X / n)
            gt = prob.value_and_grad(W)[1]; Bh = (VL / wt).reshape(D, D); Hhm = Hh.reshape(D, D)
            ev = scipy.linalg.eigh(At + lam * np.eye(D), A + lam_op * np.eye(D), eigvals_only=True) if not half or cf is not None else np.zeros(9)
            print(f"diagn t={t} round {nround} pos {pos}/{n_k} gap {(prob.objective(W) - prob.fref):.2e} |g-true|/|true| {np.linalg.norm(g - gt) / np.linalg.norm(gt):.2f} V^-1H: " + " ".join(f"{x:.2f}" for x in np.quantile(ev, [0, .02, .1, .25, .5, .75, .9, .98, 1]))
                  + f" traces: H {np.trace(At):.3g} light {np.trace(Bh):.3g} heavy {np.trace(Hhm):.3g} theta {theta:.2f} step {lr * ln:.3f}/{rad:.3f} zeta {zeta:.2f}", flush=True)
            if o.get("dgrows"):                                        # which rows make the error of the stored model at the present point
                Wo = W + Sprev; cu = core.residual_rows(prob._X @ Wo.T, prob._y); Pn = np.maximum(prob.probabilities(cu), 1e-300); lpn = np.log(Pn)
                er = np.where(was[:, None], R + ((lpn - LP) @ E.T * U) @ E * theta - cu, -cu); en = np.sqrt((er ** 2).sum(1) * rows2) / n; j = np.argsort(-en)[:6]
                tot = np.linalg.norm(er.T @ prob._X / n); gt = np.linalg.norm(prob.value_and_grad(Wo)[1]); eb = np.linalg.norm(g - lam * Wo - cu.T @ prob._X / n)
                print(f"   |grad| {gt:.2e} error of g {eb:.2e}, of the stored model {tot:.2e}; first rows: " + "; ".join(f"{en[i]:.1e} y{prob._y[i]} k {1 - (np.exp(LP[i]) ** 2).sum():.3f}->{1 - (Pn[i] ** 2).sum():.3f} dz {np.abs(lpn[i] - LP[i]).max():.1f} U {U[i].max():.2f} G{int(inG[i])}" for i in j), flush=True)
        rec.after_update(W)
    LAST.clear(); LAST.update({"updates": t, "clipped": nclip, "resets": nres, "paid_per_row": paid / n, "feeds": nfeed, "rounds": nround, "zeta": zeta, "travel": travel, "secants": nsec, "queued_per_row": round(nq / n, 2)})
    if o["dbg"]: print("dbg end", LAST, f"passes {prob.grads / n:.2f}+{prob.matrix:.2f}", flush=True)
    return W


def run_mc(prob, cfg, seed, rec, opt):
    return run_hx(prob, {}, seed, rec, opt)
