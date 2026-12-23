"""Engine of the lineage "hybrid" (second round, 23 Dec 2026): Newton's method on a growing sample with
importance-sampled Hessians ("grow-Newton"). Label of every method built on it: other (no first moment, no
exponential average: nothing of Adam's recurrences is kept; it is a deterministic-gradient second-order method).

Algorithm (W_0 = 0; everything is deterministic given the seed, which fixes one permutation of the rows and the
draws of the Hessian rows):
  sample sizes m_0 < m_1 < ... < m_J = n, m_j = ceil(n / growth^(J - j)) (not below m_min = rows_per_param d (K-1)),
  S_j = the first m_j rows of the permutation (nested samples).
  Stage objective F_j(W) = (1/m_j) sum_{i in S_j} loss_i(W) + (lam_j/2) |W|^2, lam_j = lam (n/m_j)^rho
  (rho = 1: the regularization of a sample of m rows is 1/m when lam = 1/n; rho = 0: lam everywhere). F_J = F.
  Iteration at stage j:
    1. G = grad F_j(W) from the residuals of the rows of S_j at W (already computed: see 4 and 5).
    2. H = an unbiased estimate of the Hessian of F_j at W plus lam_j I. The data part of the Hessian is
       sum_{k<l} B_kl (x) (e_k - e_l)(e_k - e_l)^T with B_kl = (1/m) sum_{i in S} p_ik p_il x_i x_i^T (d x d, PSD).
       Each block B_kl is estimated on its own rows, drawn with replacement with probability proportional to
       a_i (|x_i|^2 + mean |x|^2), a_i = p_ik p_il (probabilities known from the residuals: no charge), and
       weighted by 1/(m s q_i) (counted primitive prob.weighted_gram on the distinct rows drawn: len(rows)/n
       matrix passes). The estimate is PSD whatever the draws. Budget: phi * m_j draws per Hessian in all, half
       shared equally between the K(K-1)/2 blocks and half in proportion to the block masses sum_i a_i |x_i|^2;
       a block that receives at least m_j draws is computed exactly on the m_j rows.
       "calib" option: the exact diagonal of every block, (1/m) sum_i a_i x_i^2, is read from one squared
       backprojection of the weights (prob.backproject(..., squared=True): no charge in the harness, its time
       counts), and each sampled block is rescaled on both sides so that its diagonal is the exact one (a
       feature that no drawn row carries gets its exact diagonal entry): still PSD, and a rare feature can no
       longer have zero sampled curvature.
    3. p = -H^{-1} G (Cholesky), trial point W + alpha p from alpha = 1, Armijo test on F_j (c1 = 1e-4, halving):
       the trial costs one evaluation of the m_j rows (m_j component gradients), whose residuals give the next
       gradient. "blind" option: when the previous iteration accepted the unit step at its first trial, the trial
       point is taken as the iterate (rec.after_update) BEFORE its evaluation, and moved back along p if the test
       fails; otherwise the iterate moves only to accepted points (the accounting of newton_exact.py).
    4. After an accepted unit step the sample grows to S_{j+1}: the m_{j+1} - m_j new rows are evaluated at the new
       iterate (charged), the old ones are already known. After a backtracked step the stage is kept for one more
       iteration (max_stay = 1), then the sample grows whatever the step.
Charges: every evaluation of rows = that many component gradients (prob.grads); every weighted Gram = len(rows)/n
matrix passes (prob.matrix). No Hessian-vector product. Dense data only (weighted_gram).

Function values: as in newton_cg.py (see its docstring), the core has no counted primitive that returns the loss;
`value_residuals` below plays that role for a set of rows: one product X[idx] W^T gives the exact losses and the
residuals (the arithmetic of prob.residuals) and charges len(idx) component gradients, exactly as prob.residuals
does. It is the only place where this engine reads prob._X / prob._y.

Version 2 (same night) adds three options to version 1 (_hyb_grow.py, unchanged):
  sampler "poisson": each row of a block is kept independently with probability pi_i = min(1, c q_i),
      q_i = a_i (|x_i|^2 + mean), c set so that sum pi_i = the draws of the block, and weighted by 1/(m pi_i): the
      rows that carry most of the curvature are taken exactly (pi = 1), no row is drawn twice; still unbiased, PSD.
      ("multinomial" = version 1.)
  hema = beta in [0, 1): the Hessian used is an exponential average of the sampled Hessians of the successive
      iterations, Hbar_t = beta Hbar_{t-1} + (1 - beta) H_t (Hbar_0 = H_0), data part only (lam_j I is added after).
      beta = 0 is version 1.
  solver "cg" (forced on sparse data, where weighted_gram does not exist): no matrix is built; one Poisson sample
      of rows with q_i = kappa_i (|x_i|^2 + mean), kappa_i = 1 - |p_i|^2, expected size phi m / maxcg, and at most
      maxcg conjugate-gradient iterations on the sampled Hessian (products through prob.hess_vec_residuals on the
      sampled rows, each charged len(rows) component gradients, weighted by 1/(m pi_i) before the backprojection),
      stopped at a relative residual zeta. Per Newton iteration the second-order work is then at most phi m
      component gradients (counted as passes, not as matrix passes).

Version 3 adds the option "adapt" (default on; off = version 2): the damping of the Newton step by the MEMORY of
the past Hessians, driven by the usual trust-region ratio. A background average Hmem_t = (Hmem_{t-1} + H_t)/2 of
the sampled Hessians is kept (data part). The matrix used at iteration t is
    Hused = beta_k Hmem_{t-1} + (1 - beta_k) H_t,   beta_k = 1 - 2^-k,  k in {0, ..., kmax = 4}  (k = 0: H_t alone).
The unit step p = -(Hused + lam_j I)^{-1} G is tried; rho = (F(W) - F(W + p)) / (-<G, p>/2) compares the decrease
with the one the quadratic model predicts. If the Armijo test fails, k is raised by one and the direction is
solved again with the same H_t (no new matrix pass; each trial costs one evaluation of the sample, as a
backtracking trial does); when k = kmax (or there is no memory yet) the step is halved as in version 1. After an
accepted step: k decreases by one if rho > 3/4, increases by one if rho < 1/4. Reason: far from the solution the
curvature p(1-p) of the logistic loss decreases along the path, so the average of the past Hessians is larger than
the present one and shortens the step in the directions where the model is not to be trusted; in the runs of seeds
0 and 1 a fixed average (hema = 0.5) removed every backtrack on shuttle and protein but slowed the easy datasets.
(hema must be 0 when adapt is on.)

Version 4 changes the rule of version 3 that moves k (option "backoff", default on; off = version 3). Version 3
went back to k - 1 as soon as one damped step had a good ratio, was rejected again at the next iteration, and paid
one pass per rejection (seeds 0 and 1: shuttle 41 to 65, protein 26 to 46, against 23.8 and 16 to 18 with a fixed
average). Version 4 keeps the level k for `hold` iterations after a rejection before it tries k - 1 again, and
doubles `hold` at every new rejection (2, 4, 8, ..., at most 64): the number of wasted trials grows like the
logarithm of the number of iterations. An accepted unit step with rho < 1/4 raises k by one (no doubling).
A run without any rejection is exactly Newton's method with the fresh sampled Hessian (k = 0 throughout).
Diagnostic option "W0": start point (default: zero).

Version 5 (the engine of hyb_grow2) changes two things in version 4:
  (a) a base weight of the memory, cfg "hmem" = beta0 in [0, 1): the matrix used is
          Hused = beta Hmem_{t-1} + (1 - beta) H_t,   beta = 1 - (1 - beta0) 2^-k,
      so that beta0 = 0 is version 4 and k = 0 with beta0 = 1/2 is the fixed average that removed every backtrack
      on shuttle and protein (seeds 0 and 1);
  (b) the level k moves only when the sample is the whole dataset; while the sample grows, a rejected unit step
      is halved as in version 1 (the hold of version 4 slowed phishing and mushrooms during the growth: 14 to 20
      against 7.0 to 7.7 on phishing, seeds 0 and 1).

LAST holds diagnostics of the last run of the process."""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

C1, SHRINK, MAX_TRIALS = 1e-4, 0.5, 40           # the constants of newton_cg.py
LAST = {}

DEFAULT_OPTS = {
    "phi": 0.25,            # Hessian draws per iteration / rows of the stage (overridden by cfg["phi"])
    "growth": 2.0,          # ratio of successive sample sizes (overridden by cfg["growth"])
    "stages": 6,            # J: the first sample has about n / growth^J rows (cfg["m0frac"] sets J = round(log_growth(1/m0frac)))
    "m0frac": None,
    "rows_per_param": 2.0,  # m_min = rows_per_param * d * (K - 1)
    "rho": 1.0,             # lam_j = lam (n/m_j)^rho
    "blind": True,
    "uniform_share": 0.5,   # share of the Hessian draws split equally between the blocks
    "calib": False,         # rescale each sampled block so that its diagonal is the exact one (free backprojection);
                            # off: it was worse on 5 of 6 datasets on seed 0 (note of the lineage, Section 2)
    "sampler": "poisson",   # "poisson" (capped inclusion probabilities) or "multinomial" (version 1)
    "hema": 0.0,            # exponential average of the sampled Hessians (0: none)
    "solver": "chol",       # "chol" or "cg" (cg is forced on sparse data)
    "maxcg": 10,            # cg: iterations per Newton step (Bollapragada et al. use 10 in newton_cg_sub.py)
    "zeta": 0.01,           # cg: relative residual (the value of newton_cg_sub.py)
    "adapt": True,          # trust-region ratio drives the weight of the Hessian memory (see the docstring)
    "kmax": 4,
    "hmem": 0.0,            # base weight beta0 of the Hessian memory (tuned in hyb_grow2)
    "backoff": True,        # version 4: hold the memory level after a rejection, doubling the hold (see docstring)
    "hold0": 2,
    "W0": None,
    "max_stay": 1,          # extra iterations allowed at a stage after a backtracked step (then the sample grows)
}


def value_residuals(prob, W, idx=None):
    """(losses of the rows idx, residuals of the rows idx); idx None: all rows. Charges len(idx) component
    gradients like prob.residuals / prob.full_residuals (the missing counted primitive: see the module docstring)."""
    if idx is None:
        Xb, yb = prob._X, prob._y
    else:
        Xb, yb = prob._block(idx), prob._y[idx]
    prob.grads += Xb.shape[0]
    Z = np.asarray(Xb @ W.T)
    mx = Z.max(axis=1)
    lse = np.log(np.exp(Z - mx[:, None]).sum(axis=1)) + mx
    return lse - Z[np.arange(Z.shape[0]), yb], core.residual_rows(Z, yb)


def sizes(n, d, K, growth, stages, rows_per_param):
    m_min = min(n, int(np.ceil(rows_per_param * d * max(1, K - 1))))
    out = []
    for j in range(stages + 1):
        m = min(n, max(m_min, int(np.ceil(n / growth ** (stages - j)))))
        if not out or m > out[-1]:
            out.append(m)
    if out[-1] != n:
        out.append(n)
    return out


def capped_probs(q, s):
    """pi_i = min(1, c q_i) with sum pi_i = s (all the positive rows if there are at most s of them)."""
    pos = q > 0.0
    npos = int(pos.sum())
    if s >= npos:
        return pos.astype(float)
    order = np.sort(q[pos])[::-1]
    cs = np.concatenate(([0.0], np.cumsum(order)))
    total = cs[-1]
    kmax = int(min(np.floor(s), npos - 1))
    ks = np.arange(kmax + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = (s - ks) / np.maximum(total - cs[ks], 1e-300)
    good = np.flatnonzero(c * order[ks] <= 1.0)
    ck = c[good[0]] if len(good) else c[-1]
    return np.minimum(1.0, ck * q)


def sampled_hessian(prob, P, S, nu, phi, uniform_share, rng, stat, calib=False, sampler="poisson"):
    """Estimate of (1/m) sum_{i in S} (diag(p_i) - p_i p_i^T) (x) x_i x_i^T, shape (K d, K d), row-major layout of
    a K x d matrix. P: probabilities of the rows of S (m x K); S: sorted row numbers or None (all rows); nu: the
    sampling scores |x_i|^2 + mean of the rows of S (m,). Charges through prob.weighted_gram."""
    K, d = prob.K, prob.d
    m = P.shape[0]
    pairs = [(k, l) for k in range(K) for l in range(k + 1, K)]
    A = [P[:, k] * P[:, l] for (k, l) in pairs]
    mass = np.array([float(a @ nu) for a in A])
    tot = mass.sum()
    budget = phi * m
    H = np.zeros((K, d, K, d))
    D = None
    if calib and budget * (uniform_share / len(pairs) + (1.0 - uniform_share) * mass.max() / max(tot, 1e-300)) < m:
        # exact diagonals of all the blocks: (1/m) sum_i a_i x_i^2, one squared backprojection (no charge)
        Ap = np.stack(A, axis=1)
        D = (prob.full_backproject(Ap, squared=True) if S is None else prob.backproject(Ap, S, squared=True)) / m
    for ip, ((k, l), a, M) in enumerate(zip(pairs, A, mass)):
        if M <= 0.0:
            continue
        s = int(np.ceil(budget * (uniform_share / len(pairs) + (1.0 - uniform_share) * M / tot)))
        if s >= m:
            B = prob.weighted_gram(S, a / m)
            stat["exact_blocks"] += 1
            stat["rows"] += m
        else:
            q = a * nu
            if sampler == "poisson":
                pi = capped_probs(q, s)
                loc = np.flatnonzero(rng.random(m) < pi)
                w = a[loc] / (m * pi[loc])
            else:
                q /= M
                counts = rng.multinomial(s, q)
                loc = np.flatnonzero(counts)
                w = counts[loc] * (M / (s * m)) / nu[loc]
            rows = loc if S is None else S[loc]
            B = prob.weighted_gram(rows, w)
            stat["rows"] += len(loc)
            if D is not None:
                dh = np.diag(B).copy()
                ok = dh > 0.0
                sc = np.zeros(d)
                sc[ok] = np.sqrt(D[ip][ok] / dh[ok])
                B = sc[:, None] * B * sc[None, :]
                miss = np.flatnonzero(~ok)
                B[miss, miss] = D[ip][miss]
        H[k, :, l, :] -= B
        H[l, :, k, :] -= B
        H[k, :, k, :] += B
        H[l, :, l, :] += B
    return H.reshape(K * d, K * d)


def solve(H, G, lam, copy=True):
    """-(H + lam I)^{-1} G by Cholesky; copy=False factorizes in place (H is a temporary of the caller)."""
    if copy:
        H = H.copy()
    H[np.diag_indices_from(H)] += lam
    try:
        c = sla.cho_factor(H, lower=True, overwrite_a=True, check_finite=True)
        return -sla.cho_solve(c, G.ravel(), check_finite=False).reshape(G.shape)
    except (np.linalg.LinAlgError, ValueError):
        return None


def cg_direction(prob, W, G, P, S, Rs, nu, m, lam_j, phi, maxcg, zeta, rng, stat, rec):
    """Inexact Newton direction by conjugate gradients on a row-sampled Hessian (see the module docstring).
    Returns None when the budget does not allow one product."""
    kappa = 1.0 - (P * P).sum(axis=1)
    q = np.maximum(kappa, 0.0) * nu
    s = max(1.0, phi * m / maxcg)
    pi = capped_probs(q, s)
    loc = np.flatnonzero(rng.random(m) < pi)
    if len(loc) == 0:
        return -G / max(lam_j, 1e-300)
    rows = loc if S is None else S[loc]
    wrow = (1.0 / (m * pi[loc]))[:, None]
    Rrow = Rs[loc]
    stat["rows"] += len(loc)

    def hv(V):
        return prob.backproject(wrow * prob.hess_vec_residuals(W, V, rows, R=Rrow), rows) + lam_j * V

    p = np.zeros_like(W)
    r = -G
    qd = r.copy()
    rr = float(np.vdot(r, r))
    tol = zeta * np.sqrt(rr)
    for it in range(int(maxcg)):
        if np.sqrt(rr) <= tol:
            break
        if not rec.room(len(rows)):
            return None if it == 0 else p
        Hq = hv(qd)
        curv = float(np.vdot(qd, Hq))
        if curv <= 0.0:
            if it == 0:
                p = -G
            break
        a = rr / curv
        p = p + a * qd
        r = r - a * Hq
        rr_new = float(np.vdot(r, r))
        qd = r + (rr_new / rr) * qd
        rr = rr_new
        stat["cg"] = stat.get("cg", 0) + 1
    return p


def run_grow(prob, cfg, seed, rec, opts=None, trace=None):
    o = dict(DEFAULT_OPTS)
    if opts:
        o.update(opts)
    for key, val in cfg.items():                      # tuned hyperparameters, and "_x" ablation overrides
        o[key[1:] if key.startswith("_") else key] = val
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    phi, growth = float(o["phi"]), max(1.05, float(o["growth"]))
    if o.get("m0frac") is not None:                   # tuned form of the number of stages: first sample ~ m0frac n
        o["stages"] = max(0, int(round(-np.log(min(1.0, float(o["m0frac"]))) / np.log(growth))))
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    perm = rng.permutation(n)
    nu_all = prob.feature_stats()[0]
    ms = sizes(n, d, K, growth, int(o["stages"]), float(o["rows_per_param"]))
    use_cg = prob.sparse or o["solver"] == "cg"
    hema = float(o["hema"])
    Hbar = None
    adapt = bool(o["adapt"]) and not use_cg
    kmax = int(o["kmax"])
    Hmem, klev = None, 0
    backoff = bool(o["backoff"])
    beta0 = min(0.99, max(0.0, float(o["hmem"])))
    hold, hold_len = 0, int(o["hold0"])
    rec.note_memory(n * K + n + 6 * K * d if use_cg else n * K + n + 3 * (K * d) ** 2 + 5 * K * d)
    stat = {"rows": 0, "exact_blocks": 0, "iters": 0, "backtracks": 0, "sizes": ms}
    LAST.clear()
    LAST.update(stat=stat)

    W = np.zeros((K, d)) if o.get("W0") is None else np.array(o["W0"], dtype=float).reshape(K, d).copy()
    j = 0
    m = ms[0]
    S = None if m == n else np.sort(perm[:m])
    loss = np.zeros(n)
    R = np.zeros((n, K))

    def put(idx, lo, Rr):
        if idx is None:
            loss[:] = lo
            R[:] = Rr
        else:
            loss[idx] = lo
            R[idx] = Rr

    def back(Rr, idx):
        return prob.full_backproject(Rr) if idx is None else prob.backproject(Rr, idx)

    lo, Rr = value_residuals(prob, W, S)
    put(S, lo, Rr)
    GB = back(Rr, S)                                   # sum over the sample of the per-row gradients
    Lsum = float(lo.sum())
    prev_unit = False
    stay = 0
    while not rec.stop:
        lam_j = lam * (n / m) ** float(o["rho"])
        F = Lsum / m + 0.5 * lam_j * float(np.vdot(W, W))
        G = GB / m + lam_j * W
        Rs = R if S is None else R[S]
        P = prob.probabilities(Rs, S)
        nu = nu_all if S is None else nu_all[S]
        nu = nu + nu.mean()
        Hfresh = None
        if use_cg:
            p = cg_direction(prob, W, G, P, S, Rs, nu, m, lam_j, phi, int(o["maxcg"]), float(o["zeta"]), rng,
                             stat, rec)
        else:
            Hfresh = sampled_hessian(prob, P, S, nu, phi, float(o["uniform_share"]), rng, stat, bool(o["calib"]),
                                     o["sampler"])
            H = Hfresh
            mixed = False
            if adapt:
                beta = 1.0 - (1.0 - beta0) * 2.0 ** (-klev)
                if Hmem is not None and beta > 0.0:
                    H = beta * Hmem
                    H += (1.0 - beta) * Hfresh
                    mixed = True
            elif hema > 0.0:
                Hbar = H if Hbar is None else hema * Hbar + (1.0 - hema) * H
                H = Hbar
            p = solve(H, G, lam_j, copy=not mixed)
            del H
        if p is None:
            break
        slope = float(np.vdot(G, p))
        if not slope < 0.0:
            break
        blind = bool(o["blind"]) and prev_unit
        alpha, accepted, trials = 1.0, False, 0
        moved = False
        rho_tr = 1.0
        rejected = False
        for _ in range(MAX_TRIALS):
            if not rec.room(m):
                LAST.update(stat=stat)
                return W
            Wt = W + alpha * p
            if blind:
                rec.after_update(Wt)
                moved = True
                if rec.stop:
                    return Wt
            lt, Rt = value_residuals(prob, Wt, S)
            GBt = back(Rt, S)                          # same rows: the cached block of the evaluation
            trials += 1
            Ft = float(lt.sum()) / m + 0.5 * lam_j * float(np.vdot(Wt, Wt))
            if Ft <= F + C1 * alpha * slope:
                accepted = True
                if alpha == 1.0:
                    rho_tr = (F - Ft) / (-0.5 * slope)
                else:
                    rho_tr = 0.0
                break
            if adapt and Hmem is not None and klev < kmax and alpha == 1.0 and S is None:
                klev += 1                              # more memory, new direction, unit step again
                rejected = True
                beta = 1.0 - (1.0 - beta0) * 2.0 ** (-klev)
                H2 = beta * Hmem
                H2 += (1.0 - beta) * Hfresh
                p2 = solve(H2, G, lam_j, copy=False)
                del H2
                if p2 is not None and float(np.vdot(G, p2)) < 0.0:
                    p = p2
                    slope = float(np.vdot(G, p))
                    stat["memory_retries"] = stat.get("memory_retries", 0) + 1
                    continue
            alpha *= SHRINK
        if adapt and Hfresh is not None:
            if accepted and S is not None:
                pass                                   # growing sample: the level does not move
            elif accepted and backoff:
                if rejected or trials > 1:
                    hold = hold_len
                    hold_len = min(64, 2 * hold_len)
                elif rho_tr < 0.25:
                    klev = min(kmax, klev + 1)
                    hold = max(hold, int(o["hold0"]))
                elif klev > 0:
                    if hold > 0:
                        hold -= 1
                    else:
                        klev -= 1
            elif accepted:
                if rho_tr > 0.75:
                    klev = max(0, klev - 1)
                elif rho_tr < 0.25:
                    klev = min(kmax, klev + 1)
            if Hmem is None:
                Hmem = Hfresh
            else:
                Hmem += Hfresh
                Hmem *= 0.5
        stat["iters"] += 1
        stat["backtracks"] += trials - 1
        if not accepted:                               # no decrease representable in floating point: stop
            if moved:
                rec.after_update(W)
            break
        W, GB, Lsum = Wt, GBt, float(lt.sum())
        put(S, lt, Rt)
        if not blind:
            rec.after_update(W)
        prev_unit = trials == 1
        if trace is not None:
            trace.append({"m": m, "lam_j": lam_j, "alpha": alpha, "trials": trials, "passes": prob.grads / n,
                          "k": klev, "rho": rho_tr,
                          "matrix": prob.matrix, "decrement2": -slope})
        if j + 1 < len(ms) and trials > 1 and stay < int(o["max_stay"]):
            stay += 1
        elif j + 1 < len(ms) and not rec.stop:
            stay = 0
            m_next = ms[j + 1]
            if not rec.room(m_next - m):
                break
            new = np.sort(perm[m:m_next])
            ln, Rn = value_residuals(prob, W, new)
            put(new, ln, Rn)
            GB = GB + prob.backproject(Rn, new)
            Lsum += float(ln.sum())
            j, m = j + 1, m_next
            S = None if m == n else np.sort(perm[:m])
    return W
