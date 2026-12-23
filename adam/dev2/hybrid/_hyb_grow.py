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


def sampled_hessian(prob, P, S, nu, phi, uniform_share, rng, stat, calib=False):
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


def solve(H, G, lam):
    H = H.copy()
    H[np.diag_indices_from(H)] += lam
    try:
        c = sla.cho_factor(H, lower=True, overwrite_a=True, check_finite=True)
        return -sla.cho_solve(c, G.ravel(), check_finite=False).reshape(G.shape)
    except (np.linalg.LinAlgError, ValueError):
        return None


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
    rec.note_memory(n * K + n + (K * d) ** 2 + 5 * K * d)
    stat = {"rows": 0, "exact_blocks": 0, "iters": 0, "backtracks": 0, "sizes": ms}
    LAST.clear()
    LAST.update(stat=stat)

    W = np.zeros((K, d))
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
        H = sampled_hessian(prob, P, S, nu, phi, float(o["uniform_share"]), rng, stat, bool(o["calib"]))
        p = solve(H, G, lam_j)
        if p is None:
            break
        slope = float(np.vdot(G, p))
        if not slope < 0.0:
            break
        blind = bool(o["blind"]) and prev_unit
        alpha, accepted, trials = 1.0, False, 0
        moved = False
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
                break
            alpha *= SHRINK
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
