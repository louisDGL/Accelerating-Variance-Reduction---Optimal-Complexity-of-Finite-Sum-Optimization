"""T4 of the Adam study (hypothesis H7, note paper/adam/notes/t4_finite_sums.tex).

(A) Per-sample condition numbers of SAGA in a FIXED metric P at the optimum of the six instances of
    paper/paper_saga_to_muon.tex (Section 2.3; constructors muon/experiments/common.py, muon/lab/problems.py; optimum
    muon/lab/optimum.py). For a metric P (a positive definite operator on K x d matrices, M = P^-1):
      R_P^2  = max_i sup_z lambda_max(M^1/2 [loss Hessian of sample i at z] M^1/2) + lam lambda_max(M)   (certified,
               the convention of the paper: loss part + regularizer part). For the metrics used here A_i M A_i^T is
               diagonal, diag(q_i1..q_iK) with q_ik = sum_j M_(kj,kj) x_ij^2 (entrywise metrics) or x_i^T C x_i (right
               metrics), and the supremum is exact: max_k q_ik (least squares) and (q_i(1) + q_i(2)) / 4, the two
               largest q_ik (softmax; Popoviciu's inequality, note t4 Lemma 3).
      R_P^2 local = the same with the loss Hessians AT the optimum (max_i lambda_max(D_i^1/2 S_i D_i^1/2)).
      mu_P global: least squares, lambda_min(M^1/2 H M^1/2); softmax, lam / lambda_max(B^T P B) on the gauge subspace
               S = {1^T W = 0} (B = Q kron I_d), where the steps are projected (Theorem nfl: the infimum is attained in
               the limit W = t W_1, t -> infinity).
      mu_P local: smallest generalized eigenvalue of (B^T H_* B, B^T P B) (softmax, on S), = global (least squares).
      Also, for entrywise metrics on softmax, the local mu over the whole space (steps NOT projected on S).
    Metrics: identity; feature covariance of the paper, M = I_K kron (max(c Sigma_hat + lam I, f h_1))^-1;
    entrywise diagonal P = base, floored (max(base, f max base)) or damped (base + delta max base), for
      fisher^(1/2), fisher^1 : base = V^(1/2), V, with V = (R_*.R_*)^T (X.X) / n the raw second moment of the stored
                               per-sample loss gradients r_i x_i^T at the optimum (empirical Fisher diagonal);
      hessian^(1/2), hessian^1: base = h^(1/2), h, with h the diagonal of the Hessian of F at the optimum.
    The best floor / damping is chosen separately for the global and for the local ratio (as the paper does).
(B) (l1, l_inf) constants of sign steps fed by a table (note t4, Propositions 4-5): L_i^inf = c_inf1 ||x_i||_1^2 with
    c_inf1 = sup_z ||hess l(z)||_{inf->1} (K for least squares, 1 for softmax), mu_inf (global and at the optimum) and
    the certified passes per factor e of the closed form of Proposition 5 (cyclic order, batch one), against the
    spectral ones of Proposition schedule (b).
(C) Numerical checks of lemmas of the note: (C1) the Adam direction inequality a m/sqrt(v) >= |a| - c Delta (Lemma 6);
    (C2) the (l1, l_inf) staleness bound (Lemma 4) and its tightness for least squares; (C3) the softmax supremum
    (Lemma 3); (C4) the scale covariance of table-fed Adam with eps = 0 on least squares (Proposition 8).

(R) Checks of the contradiction phase (editor, 2026-12-22; function check_review): cooldowns at two horizons, n = 160,
    and a step sweep of SAGA with and without the table metric.

Usage (from the repository root): OPENBLAS_NUM_THREADS=1 python3 adam/checks/t4_metric_constants.py
Output: adam/results/t4_metric_constants.json and tables on stdout.
With --review only check_review runs (about 2 min on one core) and its key is added to the existing JSON.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(ROOT, "muon", "experiments"), os.path.join(ROOT, "muon"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C                      # noqa: E402  (muon/experiments/common.py)
from lab import maps, problems, optimum  # noqa: E402

OUT = os.path.join(ROOT, "adam", "results", "t4_metric_constants.json")

# the six instances of the paper (muon/experiments/exp_M1_headtohead.py, INSTANCES), copied to avoid its imports
INSTANCES = {
    "soft-mem": C.spec("softmax", 1000, 50, 10, 1e3, 1.0),
    "ls-mem": C.spec("ls", 1000, 50, 10, 1e3, 1.0),
    "soft-cond": C.spec("softmax", 200, 40, 8, 1e4, 2.0),
    "ls-cond": C.spec("ls", 200, 40, 8, 1e4, 2.0),
    "ls-orth": C.spec("ls", 500, 20, 20, 1e5, 2.0, noise=0.1, planted="orthogonal"),
    "soft-sq": C.spec("softmax", 500, 20, 20, 1e4, 2.0),
    # axis-aligned twins (rotate=False: the feature covariance is diagonal), NOT instances of the paper: they show
    # where a diagonal metric can help (the paper's instances have Haar-rotated features)
    "soft-mem-axis": C.spec("softmax", 1000, 50, 10, 1e3, 1.0, rotate=False),
    "soft-cond-axis": C.spec("softmax", 200, 40, 8, 1e4, 2.0, rotate=False),
    "ls-cond-axis": C.spec("ls", 200, 40, 8, 1e4, 2.0, rotate=False),
}
FLOORS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)        # the floors of the paper (exp_M7_checks.py)
DAMPS = (0.0, 0.001, 0.01, 0.1, 1.0, 10.0)                       # additive damping, relative to the largest entry


# ----------------------------------------------------------------------------------------------
# (A) metric constants
# ----------------------------------------------------------------------------------------------
def softmax_rows(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


class Instance:
    def __init__(self, prob):
        self.prob = p = prob
        self.K, self.d, self.n, self.lam = p.K, p.d, p.n, p.lam
        self.soft = p.loss == "softmax"
        self.X = p.X
        self.X2 = p.X ** 2
        self.H = p.hessian(p.W_star)                                     # (K d) x (K d), row-major vec
        Zs = p.X @ p.W_star.T
        self.Pstar = softmax_rows(Zs) if self.soft else None
        self.Rstar = p.R_star                                            # n x K loss residuals at W_*
        if self.soft:
            Q = maps.gauge_basis(p)
            self.B = np.kron(Q, np.eye(self.d))                          # basis of S = {1^T W = 0}
            self.HS = self.B.T @ self.H @ self.B
        else:
            self.B = None

    # --- per-sample q_ik = (A_i M A_i^T)_kk for an entrywise inverse metric Ment (K x d) or a right one C (d x d)
    def q_entry(self, Ment):
        return self.X2 @ Ment.T                                          # n x K

    def q_right(self, Cm):
        q = np.einsum("id,de,ie->i", self.X, Cm, self.X)
        return np.repeat(q[:, None], self.K, axis=1)

    def r2_loss_cert(self, q):
        if self.soft:
            qs = np.sort(q, axis=1)
            return float(((qs[:, -1] + qs[:, -2]) / 4.0).max())
        return float(q.max())

    def r2_loss_local(self, q):
        if not self.soft:
            return float(q.max())
        best = 0.0
        P = self.Pstar
        for i in range(self.n):
            s = np.sqrt(q[i])
            S = np.diag(P[i]) - np.outer(P[i], P[i])
            best = max(best, float(np.linalg.eigvalsh(s[:, None] * S * s[None, :])[-1]))
        return best

    def constants(self, kind, arr):
        """kind 'entry': arr = P as a K x d array (entrywise metric); kind 'right': arr = C (d x d), M = I kron C."""
        lam = self.lam
        if kind == "entry":
            Ment = 1.0 / arr
            q = self.q_entry(Ment)
            mvec = Ment.ravel()
            lmaxM, pvec = float(mvec.max()), 1.0 / mvec
            Tdiag = np.sqrt(mvec)
            THT = Tdiag[:, None] * self.H * Tdiag[None, :]
        else:
            Cm = arr
            q = self.q_right(Cm)
            w, U = np.linalg.eigh(Cm)
            lmaxM = float(w.max())
            Ch = (U * np.sqrt(w)) @ U.T
            T = np.kron(np.eye(self.K), Ch)
            THT = T @ self.H @ T
        R2 = self.r2_loss_cert(q) + lam * lmaxM
        R2loc = self.r2_loss_local(q) + lam * lmaxM
        out = {"R2P": R2, "R2P_local": R2loc}
        if not self.soft:
            mu = float(np.linalg.eigvalsh(THT)[0])
            out.update(mu_glob=mu, mu_loc=mu)
        else:
            if kind == "entry":
                BPB = self.B.T @ (pvec[:, None] * self.B)
            else:
                Pm = np.kron(np.eye(self.K), np.linalg.inv(Cm))
                BPB = self.B.T @ Pm @ self.B
            BPB = 0.5 * (BPB + BPB.T)
            mu_glob = lam / float(np.linalg.eigvalsh(BPB)[-1])
            mu_loc = float(sla.eigh(self.HS, BPB, eigvals_only=True)[0])
            out.update(mu_glob=mu_glob, mu_loc=mu_loc)
            if kind == "entry":
                out["mu_loc_fullspace"] = float(np.linalg.eigvalsh(THT)[0])
        out["kappa_glob"] = out["R2P"] / out["mu_glob"]
        out["kappa_loc"] = out["R2P"] / out["mu_loc"]
        out["kappa_loc_local_R2"] = out["R2P_local"] / out["mu_loc"]
        if "mu_loc_fullspace" in out:
            out["kappa_loc_fullspace"] = out["R2P"] / out["mu_loc_fullspace"]
        return out


def bases(inst):
    p = inst.prob
    V = (inst.Rstar ** 2).T @ inst.X2 / inst.n                           # K x d empirical Fisher diagonal at W_*
    if inst.soft:
        S = inst.Pstar * (1.0 - inst.Pstar)                              # n x K, diag of the softmax Hessians
        h = S.T @ inst.X2 / inst.n + inst.lam
    else:
        h = np.repeat((np.einsum("ij,ij->j", inst.X, inst.X) / inst.n)[None, :], inst.K, axis=0) + inst.lam
    return {"fisher^1/2": np.sqrt(V), "fisher^1": V, "hessian^1/2": np.sqrt(h), "hessian^1": h}, V, h


def best_of(rows, key):
    ok = [r for r in rows if np.isfinite(r[key])]
    return min(ok, key=lambda r: r[key]) if ok else None


def metric_table(name, s):
    prob = C.problem(s)
    inst = Instance(prob)
    res = {"loss": prob.loss, "n": inst.n, "d": inst.d, "K": inst.K, "lam": inst.lam}
    ident = inst.constants("entry", np.ones((inst.K, inst.d)))
    res["identity"] = ident
    # paper's covariance metric
    hcov, Vcov = np.linalg.eigh(prob.c_loss * prob.Sigma_hat + prob.lam * np.eye(inst.d))
    rows = []
    for f in FLOORS:
        g = np.maximum(hcov, f * hcov.max())
        Cm = (Vcov / g) @ Vcov.T
        r = inst.constants("right", Cm)
        r["floor"] = f
        rows.append(r)
    res["covariance"] = {"rows": rows}
    bs, V, h = bases(inst)
    res["fisher_diag_stats"] = {"min_over_max": float(V.min() / V.max()),
                                "row_spread": float((V.mean(axis=1).max() / V.mean(axis=1).min())),
                                "col_spread": float((V.mean(axis=0).max() / V.mean(axis=0).min()))}
    res["hessian_diag_stats"] = {"min_over_max": float(h.min() / h.max())}
    # correlation between the Fisher diagonal and the Hessian diagonal minus lam (power-1 heuristic)
    hl = h - inst.lam
    res["fisher_vs_hessian"] = {"corr_log": float(np.corrcoef(np.log(V.ravel()), np.log(hl.ravel()))[0, 1]),
                                "ratio_spread": float((V / hl).max() / (V / hl).min())}
    for key, base in bs.items():
        rows = []
        for f in FLOORS:
            r = inst.constants("entry", np.maximum(base, f * base.max()))
            r.update(mode="floor", param=f)
            rows.append(r)
        for dl in DAMPS:
            r = inst.constants("entry", base + dl * base.max())
            r.update(mode="damp", param=dl)
            rows.append(r)
        res[key] = {"rows": rows}
    # summaries
    summ = {"identity": {"kappa_glob": ident["kappa_glob"], "kappa_loc": ident["kappa_loc"],
                         "kappa_loc_local_R2": ident["kappa_loc_local_R2"]}}
    for key in ["covariance"] + list(bs):
        rr = res[key]["rows"]
        bg, bl, bll = best_of(rr, "kappa_glob"), best_of(rr, "kappa_loc"), best_of(rr, "kappa_loc_local_R2")
        tag = (lambda r: f"{r.get('mode', 'floor')}={r.get('param', r.get('floor'))}")
        summ[key] = {"kappa_glob": bg["kappa_glob"], "at_glob": tag(bg), "kappa_loc": bl["kappa_loc"],
                     "at_loc": tag(bl), "kappa_loc_local_R2": bll["kappa_loc_local_R2"], "at_loc_local_R2": tag(bll)}
        if inst.soft and key != "covariance":
            bf = best_of(rr, "kappa_loc_fullspace")
            summ[key]["kappa_loc_fullspace"] = bf["kappa_loc_fullspace"]
    res["summary"] = summ
    res["sign"] = sign_constants(inst)
    return res


# ----------------------------------------------------------------------------------------------
# (B) (l1, l_inf) constants of sign steps
# ----------------------------------------------------------------------------------------------
def sign_constants(inst):
    p = inst.prob
    K, d, n, lam = inst.K, inst.d, inst.n, inst.lam
    c_inf1 = 1.0 if inst.soft else float(K)
    l1sq = np.abs(inst.X).sum(axis=1) ** 2
    l2sq = (inst.X ** 2).sum(axis=1)
    Lmax_inf, Lbar_inf = c_inf1 * float(l1sq.max()), c_inf1 * float(l1sq.mean())
    Lmax_op, Lbar_op = p.c_loss * float(l2sq.max()), p.c_loss * float(l2sq.mean())
    A = p.c_loss * p.Sigma_hat + lam * np.eye(d)
    if inst.soft:
        mu_inf_glob = lam                                   # Theorem nfl, c_N = 1 for the entrywise max norm
        mu_op_glob = lam
        L_inf = min(Lbar_inf, p.c_loss * K * d * float(np.linalg.eigvalsh(p.Sigma_hat)[-1])) + lam * K * d
    else:
        mu_inf_glob = 1.0 / float(np.diag(np.linalg.inv(A)).max())
        mu_op_glob = lam + float(np.linalg.eigvalsh(p.Sigma_hat)[0])
        # >= max_s sum_k s_k^T A s_k (s in {-1,1}^(K x d)): both d lambda_max(A) and sum_jl |A_jl| bound sigma^T A sigma
        L_inf = K * min(d * float(np.linalg.eigvalsh(A)[-1]), float(np.abs(A).sum()))
    mu_inf_loc = 1.0 / float(np.diag(np.linalg.inv(inst.H)).max())
    L_op = p.L_op

    def passes_per_e(mu, Lsm, Lmax, b=1):
        A_age = n / b
        Leff = Lsm + 10.0 * A_age * Lmax
        rho = 1.0 - mu / Leff
        return 1.0 / ((n / b) * (-math.log(rho)))
    sp = passes_per_e(mu_inf_glob, L_inf, Lmax_inf)
    pp = passes_per_e(mu_op_glob, L_op, Lmax_op)
    out = {"c_inf1": c_inf1, "Lmax_inf": Lmax_inf, "Lbar_inf": Lbar_inf, "Lmax_op": Lmax_op, "Lbar_op": Lbar_op,
           "l1_over_l2_sq_at_max": float(l1sq.max() / l2sq.max()), "mean_l1sq_over_l2sq": float((l1sq / l2sq).mean()),
           "mu_inf_glob": mu_inf_glob, "mu_inf_loc": mu_inf_loc, "mu_op_glob": mu_op_glob, "L_inf_upper": L_inf,
           "L_op": L_op, "passes_per_e_sign": sp, "passes_per_e_polar": pp, "ratio_sign_over_polar": sp / pp}
    # certified schedule of table-fed Adam (note t4, Theorem "Adam on a table"), cyclic order, batch one, theta = 1
    for b1, b2 in ((0.9, 0.9), (0.9, 0.999)):
        a = adam_certificate(mu_inf_glob, L_inf, Lmax_inf, Lbar_inf, n, b1, b2)
        out[f"adam_b1={b1},b2={b2}"] = a
    return out


def adam_weights(b1, b2, kmax):
    """Sup over t of the bias-corrected constants: B = sup_t (sum_k w_k^2 / u_k)^(1/2) and ubar_k = sup_t u_k^(t)."""
    k = np.arange(kmax + 1)
    Bsq = 0.0
    # B_t^2 = (1-b1)^2 (1-b2^(t+1)) / ((1-b2)(1-b1^(t+1))^2) * sum_{k<=t} (b1^2/b2)^k
    r = b1 * b1 / b2
    S = np.cumsum(r ** k)
    Bt2 = (1 - b1) ** 2 * (1 - b2 ** (k + 1)) / ((1 - b2) * (1 - b1 ** (k + 1)) ** 2) * S
    Bsq = float(Bt2.max())
    ubar = (1 - b2) * b2 ** k / (1 - b2 ** (k + 1))
    return math.sqrt(Bsq), ubar


def adam_certificate(mu, L_inf, Lmax, Lbar, n, b1, b2, theta=1.0):
    """Fastest rho with rho >= 1 - mu / L_eff(rho), L_eff = max(B^2 L_inf + 2 c Gamma(rho), 2 mu) (note t4)."""
    A = n                                                  # ages of a fixed cyclic order, batch one
    kmax = int(min(2e6, 60.0 / (1 - b2)))
    B, ubar = adam_weights(b1, b2, kmax)
    c = (1 + B) * max(1.0, B)
    k = np.arange(kmax + 1)
    su = np.sqrt(ubar)

    def gamma(rho):
        q = rho ** -0.5
        # sum_{j=1}^{k} q^j and sum_{j=k+1}^{k+A} q^j, in closed form (q > 1), stable for q near 1
        if q - 1 < 1e-14:
            s_var, s_tab = k.astype(float), np.full(k.shape, float(A))
        else:
            s_var = q * np.expm1(k * math.log(q)) / (q - 1)
            s_tab = q ** (k + 1) * np.expm1(A * math.log(q)) / (q - 1)
        return B * float(np.sum(su * ((theta * Lmax + Lbar) * s_tab + L_inf * s_var)))

    def leff(rho):
        return max(B * B * L_inf + 2 * c * gamma(rho), 2 * mu)
    rho = 1.0 - mu / leff(1.0)
    for _ in range(60):
        new = 1.0 - mu / leff(rho)
        if abs(new - rho) < 1e-16:
            break
        rho = max(new, b2 + 1e-12)
    ppe = 1.0 / (n * -math.log(rho))
    return {"B": B, "c": c, "Gamma_at_1": gamma(1.0), "L_eff_at_1": leff(1.0), "rho": rho, "passes_per_e": ppe,
            "floor_const_over_eta2": max(leff(1.0) / mu / 8.0, 0.5) * leff(1.0)}


# ----------------------------------------------------------------------------------------------
# (C) numerical checks of the lemmas
# ----------------------------------------------------------------------------------------------
def check_adam_direction(rng, trials=200000):
    """Lemma 6: for weights w (first moment) and u (second moment) and scalars g_k = a + delta_k,
    O = sum w g / sqrt(sum u g^2) satisfies a O >= |a| - c Delta_u, Delta_u = sqrt(sum u delta^2), with c = 2 when
    w = u (normalized) and c = (1 + B) max(1, B) in general, B^2 = sum w^2 / u; and |O| <= B."""
    out = {}
    for b1, b2 in ((0.9, 0.9), (0.99, 0.99), (0.9, 0.999), (0.0, 0.9), (0.5, 0.9)):
        T = 60
        k = np.arange(T)
        w = (1 - b1) * b1 ** k
        u = (1 - b2) * b2 ** k
        w, u = w / w.sum(), u / u.sum()                     # normalized (bias-corrected) weights
        B = math.sqrt(float((w ** 2 / u).sum()))
        c = 2.0 if b1 == b2 else (1 + B) * max(1.0, B)
        a = rng.standard_normal(trials) * np.exp(rng.uniform(-3, 3, trials))
        scale = np.exp(rng.uniform(-4, 4, trials))[:, None]
        delta = rng.standard_normal((trials, T)) * scale
        mode = rng.integers(0, 3, trials)                   # also adversarial-looking: constant and sign-flipping
        delta[mode == 1] = (rng.standard_normal((trials, 1)) * scale)[mode == 1]
        delta[mode == 2] = (-a[:, None] * (1 + rng.uniform(0, 2, (trials, 1))) * (k % 2 == 0))[mode == 2]
        g = a[:, None] + delta
        O = (g * w).sum(1) / np.sqrt((g * g * u).sum(1))
        Du = np.sqrt((delta ** 2 * u).sum(1))
        slack = a * O - (np.abs(a) - c * Du)
        Binf = math.sqrt((1 - b1) ** 2 / ((1 - b2) * (1 - b1 * b1 / b2)))   # untruncated, unnormalized weights
        out[f"b1={b1},b2={b2}"] = {"B_truncated_T60": B, "c": c, "B_infinite_horizon": Binf,
                                   "min_slack_over_scale": float((slack / (np.abs(a) + Du)).min()),
                                   "max_absO_over_B": float(np.abs(O).max() / B)}
    return out


def check_staleness(rng):
    """Lemma 4 on two small instances: ||omega - grad F||_1 <= (theta Lmax + Lbar) max_i ||W - phi_i||_inf with
    L_i = c_inf1 ||x_i||_1^2; ratio of the two sides (random states, random batches), and the tight case for LS."""
    out = {}
    for loss in ("softmax", "ls"):
        mk = problems.make_softmax if loss == "softmax" else problems.make_matrix_ls
        prob = mk(n=30, d=6, K=4, kappa=50.0, alpha=1.0, seed=3)
        c1 = 1.0 if loss == "softmax" else float(prob.K)
        L = c1 * np.abs(prob.X).sum(1) ** 2
        worst = 0.0
        for _ in range(3000):
            W = rng.standard_normal((prob.K, prob.d)) * rng.uniform(0.1, 5)
            Phi = W[None] + rng.standard_normal((prob.n, prob.K, prob.d)) * rng.uniform(0.01, 3) \
                * (rng.random(prob.n) < 0.7)[:, None, None]
            Z = np.stack([prob.grad_i(Phi[i], i) - prob.lam * Phi[i] for i in range(prob.n)])   # loss parts
            zbar = Z.mean(0)
            b = int(rng.integers(1, 5))
            Bt = rng.choice(prob.n, b, replace=False)
            theta = float(rng.uniform(0, 1))
            gW = np.stack([prob.grad_i(W, j) - prob.lam * W for j in Bt])
            omega = zbar + prob.lam * W + theta / b * (gW - Z[Bt]).sum(0)
            err = np.abs(omega - prob.grad(W)).sum()
            stale = np.abs(Phi - W[None]).max()
            bound = (theta * L.max() + L.mean()) * stale
            worst = max(worst, err / bound)
        out[loss] = {"max_ratio_lhs_over_rhs": worst}
    # tight case for least squares, one sample: Delta_kj = sign(x_j)
    x = rng.standard_normal(7)
    K = 5
    Dl = np.repeat(np.sign(x)[None, :], K, axis=0)
    c = np.outer(Dl @ x, x)
    out["ls_tight_case_ratio"] = float(np.abs(c).sum() / (K * np.abs(x).sum() ** 2 * np.abs(Dl).max()))
    return out


def check_softmax_sup(rng, trials=20000):
    """Lemma 3: sup_p lambda_max(D^1/2 (diag p - p p^T) D^1/2) = (q_(1) + q_(2)) / 4, and the inf->1 norm sup = 1."""
    worst, best_attain, worst_inf1 = 0.0, 0.0, 0.0
    for _ in range(trials):
        K = int(rng.integers(2, 7))
        q = np.exp(rng.uniform(-3, 3, K))
        p = rng.dirichlet(np.ones(K) * rng.uniform(0.05, 2))
        S = np.diag(p) - np.outer(p, p)
        val = np.linalg.eigvalsh(np.sqrt(q)[:, None] * S * np.sqrt(q)[None, :])[-1]
        qs = np.sort(q)
        bound = (qs[-1] + qs[-2]) / 4
        worst = max(worst, val / bound)
        k, l = np.argsort(q)[-2:]
        p2 = np.zeros(K)
        p2[[k, l]] = 0.5
        S2 = np.diag(p2) - np.outer(p2, p2)
        best_attain = max(best_attain, np.linalg.eigvalsh(np.sqrt(q)[:, None] * S2 * np.sqrt(q)[None, :])[-1] / bound)
        if K <= 6:
            sgn = np.array(np.meshgrid(*[[-1.0, 1.0]] * K)).reshape(K, -1)
            worst_inf1 = max(worst_inf1, float(np.einsum("ks,kl,ls->s", sgn, S, sgn).max()))
    return {"max_value_over_formula": float(worst), "two_point_attains": float(best_attain),
            "max_inf_to_1_norm": worst_inf1}


def adam_table_run(prob, W0, eta_sched, idx, b1, b2, eps, scale=1.0):
    """Table-fed Adam on least squares in the state u = (E, table errors, m, sqrt v), started from a scaled state."""
    n, K, d = prob.n, prob.K, prob.d
    Ws = prob.W_star
    E = scale * (W0 - Ws)
    Rerr = scale * ((W0 - Ws) @ prob.X.T).T              # n x K stored residual errors (table at W0)
    m = np.zeros((K, d))
    v = np.zeros((K, d))
    for t, i in enumerate(idx):
        eta = scale * eta_sched[t]
        zbar_err = Rerr.T @ prob.X / n                     # (1/n) sum_i e_i x_i^T
        ri = E @ prob.X[i]
        omega = zbar_err + prob.lam * E + np.outer(ri - Rerr[i], prob.X[i])
        m = b1 * m + (1 - b1) * omega
        v = b2 * v + (1 - b2) * omega ** 2
        sv = np.sqrt(v)
        step = np.where(sv > 0, m / np.where(sv > 0, sv + eps, 1.0), 0.0)
        Rerr[i] = ri                                       # refresh at W_t (before the step)
        E = E - eta * step
    return E, Rerr, m, np.sqrt(v)


def check_scale_covariance(rng):
    prob = problems.make_matrix_ls(n=40, d=6, K=3, kappa=100.0, alpha=1.0, seed=5)
    optimum.solve_optimum(prob)
    W0 = rng.standard_normal((prob.K, prob.d))
    T = 200
    idx = rng.integers(0, prob.n, T)
    eta = 0.05 * 0.99 ** np.arange(T)
    out = {}
    for eps in (0.0, 1e-8):
        for nsteps in (1, 30, 200):
            a = adam_table_run(prob, W0, eta, idx[:nsteps], 0.9, 0.99, eps, 1.0)
            s = 1e-3
            bb = adam_table_run(prob, W0, eta, idx[:nsteps], 0.9, 0.99, eps, s)
            rel = max(float(np.linalg.norm(bb[0] / s - a[0]) / np.linalg.norm(a[0])),
                      float(np.linalg.norm(bb[1] / s - a[1]) / np.linalg.norm(a[1])))
            out[f"eps={eps:g},steps={nsteps}"] = rel
    return out


def adam_table_fast(prob, W0, eta_fn, T, b1, b2, eps, rng, bias_corr=True, record=(), exact_mean=True):
    """Table-fed Adam (SAGA estimator in m and v, batch one, independent uniform indices) on least squares, in the
    error coordinates; returns ||W_t - W_*||_F^2 at the steps in `record` and at the end.
    exact_mean=True recomputes the mean table error at every step. With the incremental update (exact_mean=False) the
    mean carries rounding errors of the order of the unit roundoff times its initial size, which do not scale down:
    they put a floor at ||W - W_*||^2 ~ 1e-32 (start at distance 0.1) that breaks the scale invariance and made fast
    geometric cooldowns look unstable in the first runs of this script (note t4, Section 8)."""
    n, K, d = prob.n, prob.K, prob.d
    X = prob.X
    E = W0 - prob.W_star
    Rerr = (E @ X.T).T.copy()                              # n x K residual errors of the table (table at W0)
    ebar = Rerr.T @ X / n                                  # mean table error (K x d)
    m = np.zeros((K, d))
    v = np.zeros((K, d))
    rec = {}
    idx = rng.integers(0, n, T)
    for t in range(T):
        i = idx[t]
        xi = X[i]
        ri = E @ xi
        if exact_mean:
            ebar = Rerr.T @ X / n
        omega = ebar + prob.lam * E + np.outer(ri - Rerr[i], xi)
        m = b1 * m + (1 - b1) * omega
        v = b2 * v + (1 - b2) * omega * omega
        if bias_corr:
            mh, vh = m / (1 - b1 ** (t + 1)), v / (1 - b2 ** (t + 1))
        else:
            mh, vh = m, v
        sv = np.sqrt(vh)
        den = sv + eps
        step = np.divide(mh, den, out=np.zeros_like(mh), where=den > 0)
        if not exact_mean:
            ebar += np.outer(ri - Rerr[i], xi) / n
        Rerr[i] = ri
        E = E - eta_fn(t) * step
        if t in record:
            rec[t] = float((E * E).sum())
    rec[T] = float((E * E).sum())
    return rec


def check_floor_and_schedule(rng):
    """(C5) floors at a constant learning rate (eps = 0: D/eta^2 should not depend on eta) and the departure for eps > 0;
    (C6) geometric schedules lr_t = lr0 q^(t/n): ||W_t - W_*||^2 / lr_t^2 bounded or not."""
    prob = problems.make_matrix_ls(n=40, d=6, K=3, kappa=100.0, alpha=1.0, seed=5)
    optimum.solve_optimum(prob)
    W0 = prob.W_star + rng.standard_normal((prob.K, prob.d))
    out = {"problem": "matrix_ls n=40 d=6 K=3 kappa=100 alpha=1 seed=5, W0 = W_* + N(0,1)"}
    T = 60000
    late = tuple(range(T // 2, T, 500))
    for b1, b2 in ((0.9, 0.9), (0.9, 0.99), (0.0, 0.0)):
        for eta in (1e-2, 1e-3):
            for eps in (0.0,):
                r = adam_table_fast(prob, W0, lambda t: eta, T, b1, b2, eps, np.random.default_rng(1), record=late)
                vals = np.array([r[t] for t in late]) / eta ** 2
                out[f"const b1={b1},b2={b2},eta={eta:g},eps={eps:g}"] = {
                    "mean_D_over_eta2_late": float(vals.mean()), "median": float(np.median(vals)),
                    "q10": float(np.quantile(vals, 0.1)), "q90": float(np.quantile(vals, 0.9))}
    for eps in (1e-8, 1e-4, 1e-2):
        eta = 1e-3
        r = adam_table_fast(prob, W0, lambda t: eta, T, 0.9, 0.99, eps, np.random.default_rng(1), record=late)
        vals = np.array([r[t] for t in late])
        out[f"const b1=0.9,b2=0.99,eta=0.001,eps={eps:g}"] = {"median_D_late": float(np.median(vals)),
                                                            "D_end": r[T], "median_D_over_eta2": float(
                                                                np.median(vals) / eta ** 2)}
    n = prob.n
    lr0 = 0.05
    # Geometric schedules lr_t = lr0 q^(t/n) (q per pass, independent uniform indices, bias corrections on, eps = 0).
    # Start "near" (W_* + lr0 N(0,1), table filled there: rescaled state of order one) isolates the stability of the
    # rescaled chain; start "far" (W_* + N(0,1)) adds the finite total path B lr0 / (1 - q^(1/n)) of the schedule
    # (note t4, Proposition "transient region"). Verdict "on schedule" if D / lr^2 at the end is below 1e3 (stable runs
    # sit at 10-100, unstable ones grow without bound).
    Tg = 150 * n
    rec_t = tuple(range(0, Tg, 10 * n))
    for b1, b2 in ((0.9, 0.99), (0.9, 0.9), (0.0, 0.0)):
        Binf = math.sqrt((1 - b1) ** 2 / ((1 - b2) * (1 - b1 * b1 / b2))) if b2 > 0 else 1.0
        for start in ("near", "far"):
            for q in (0.95, 0.9, 0.85, 0.8, 0.7, 0.6):
                runs = []
                for seed in ((11, 12, 13) if start == "near" else (11,)):
                    g = np.random.default_rng(seed)
                    Wst = prob.W_star + (lr0 if start == "near" else 1.0) * g.standard_normal((prob.K, prob.d))
                    r = adam_table_fast(prob, Wst, lambda t: lr0 * q ** (t / n), Tg, b1, b2, 0.0,
                                        np.random.default_rng(seed + 100), record=rec_t)
                    lr_end = lr0 * q ** (Tg / n)
                    ratios = [r[t] / (lr0 * q ** (t / n)) ** 2 for t in rec_t]
                    runs.append({"seed": seed, "D_end": r[Tg], "D_over_lr2_end": r[Tg] / lr_end ** 2,
                                 "D_over_lr2_max_after_pass_10": float(max(ratios[1:])),
                                 "maxabs_E0": float(np.abs(Wst - prob.W_star).max())})
                out[f"geom {start} b1={b1},b2={b2},q={q:g}/pass"] = {
                    "passes": Tg / n, "B_inf": Binf, "total_max_path_B_lr0_over_1_minus_r": Binf * lr0 / (1 - q ** (1.0 / n)),
                    "on_schedule": [bool(x["D_over_lr2_end"] < 1e3) for x in runs], "runs": runs}
    return out


def raw_metric_saga(prob, mode, power, delta, passes, rng, mult=1.0):
    """(C8) SAGA (batch one, independent uniform indices) on least squares with an entrywise metric P (step
    W <- W - gamma omega / P, gamma = mult / (4 R_P^2), R_P^2 = max_ik q_ik + lam max(1/P), q_ik = sum_j x_ij^2 / P_kj:
    for mult = 1 the step of Proposition 5.9 in the metric, note t4 Proposition 'raw metric' (c)). mode: 'identity';
    'frozen' (P from the raw second moments of the table at W0); 'refresh' (P recomputed from the table, and gamma with
    it, once per pass); 'oracle' (P from the residuals at W_*). P = (V + delta max V)^power, V = (R.R)^T (X.X) / n.
    Start W0 = 0, table filled there. Returns the relative squared distance every 10 passes. mult > 1 (step sweep of
    the contradiction phase, check_review) multiplies the certified step."""
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    X, X2, Ws = prob.X, prob.X ** 2, prob.W_star
    Y = prob.Y                                       # n x K targets (least squares: residual z - y_i)
    W = np.zeros((K, d))
    R = W @ X.T - Y.T                                # K x n residuals of the table
    R = R.T.copy()                                   # n x K
    def metric(Rres):
        if mode == "identity":
            return np.ones((K, d))
        V = (Rres ** 2).T @ X2 / n
        return (V + delta * V.max()) ** power
    def gamma_of(P):
        q = X2 @ (1.0 / P).T
        return mult / (4.0 * (q.max() + lam * (1.0 / P).max()))
    P = metric(prob.R_star if mode == "oracle" else R)
    gam = gamma_of(P)
    D0 = float(((W - Ws) ** 2).sum())
    out = [1.0]
    for p_ in range(passes):
        gbar = R.T @ X / n
        if mode == "refresh" and p_ > 0:
            P = metric(R)
            gam = gamma_of(P)
        for i in rng.integers(0, n, n):
            xi = X[i]
            ri = W @ xi - Y[i]
            omega = gbar + lam * W + np.outer(ri - R[i], xi)
            gbar += np.outer(ri - R[i], xi) / n
            R[i] = ri
            W = W - gam * omega / P
        if (p_ + 1) % 10 == 0:
            out.append(float(((W - Ws) ** 2).sum()) / D0)
    return out


def check_raw_metric_saga():
    out = {}
    for name in ("ls-cond-axis", "ls-cond"):
        prob = C.problem(INSTANCES[name])
        for mode, power in (("identity", 1.0), ("frozen", 0.5), ("frozen", 1.0), ("refresh", 1.0), ("oracle", 1.0)):
            for delta in ((0.0,) if mode == "identity" else (1e-3, 1e-2, 1e-1)):
                key = f"{name} {mode} p={power:g} delta={delta:g}"
                out[key] = raw_metric_saga(prob, mode, power, delta, 100, np.random.default_rng(5))
    return out



def check_cooldown_scan():
    """(C7) Critical cooldown per pass, finer grid, two sizes n = 40 and n = 160 (same d, K, kappa, seed): near start
    W_* + lr0 N(0,1), lr_t = lr0 q^(t/n), 150 passes, independent uniform indices, eps = 0, bias corrections on.
    Verdict 'on schedule' if ||W_T - W_*||^2 / lr_T^2 < 1e3 at the end."""
    out = {}
    lr0 = 0.05
    for n in (40, 160):
        prob = problems.make_matrix_ls(n=n, d=6, K=3, kappa=100.0, alpha=1.0, seed=5)
        optimum.solve_optimum(prob)
        Tg = 150 * n
        for b1, b2 in ((0.9, 0.99), (0.9, 0.9), (0.0, 0.0)):
            for q in (0.58, 0.62, 0.66, 0.70, 0.74, 0.78, 0.82):
                ratios, dend = [], []
                for seed in (21, 22, 23):
                    g = np.random.default_rng(seed)
                    Wst = prob.W_star + lr0 * g.standard_normal((prob.K, prob.d))
                    r = adam_table_fast(prob, Wst, lambda t: lr0 * q ** (t / n), Tg, b1, b2, 0.0,
                                        np.random.default_rng(seed + 100))
                    ratios.append(r[Tg] / (lr0 * q ** (Tg / n)) ** 2)
                    dend.append(r[Tg])
                out[f"n={n} b1={b1},b2={b2},q={q:g}"] = {"D_over_lr2_end": ratios, "D_end": dend,
                                                        "on_schedule": [bool(x < 1e3) for x in ratios]}
    # the arithmetic artifact, for the record: incremental mean, q = 0.7, (0.9, 0.9), n = 40
    prob = problems.make_matrix_ls(n=40, d=6, K=3, kappa=100.0, alpha=1.0, seed=5)
    optimum.solve_optimum(prob)
    for exact in (False, True):
        g = np.random.default_rng(21)
        Wst = prob.W_star + lr0 * g.standard_normal((prob.K, prob.d))
        rec_t = tuple(range(0, 150 * 40, 25 * 40))
        r = adam_table_fast(prob, Wst, lambda t: lr0 * 0.7 ** (t / 40), 150 * 40, 0.9, 0.9, 0.0,
                            np.random.default_rng(121), record=rec_t, exact_mean=exact)
        out[f"rounding floor demo n=40 b1=0.9,b2=0.9,q=0.7 exact_mean={exact}"] = {
            "D_every_25_passes": [r[t] for t in rec_t if t in r] + [r[150 * 40]]}
    return out


def check_review():
    """(R) Checks added by the editor of the contradiction phase (2026-12-22), same code as above.
    R1: (0.9, 0.999), n = 40, cooldowns q per pass around the memory-of-v threshold 0.999^20 = 0.980: is the slower
        cooldown more accurate at a fixed budget? D = ||W - W_*||^2 at 150 and 400 passes, seeds 21-23.
    R2: (0.9, 0.99), n = 40, q = 0.80, 0.81, 0.82 (threshold 0.818): verdicts at 150 and at 400 passes.
    R3: n = 160, q = 0.45, 0.50, 0.55, the three pairs (threshold 0.99^80 = 0.448 for (0.9, 0.99)), 150 passes.
    R4: step sweep (multiples 1, 2, 4, 8, 16 of the certified step 1/(4 R_P^2)) of plain SAGA and of SAGA in the
        table metric on ls-cond (axis) and ls-cond, seeds 5, 6, 7, relative squared distance at 80 and 100 passes."""
    out = {}
    lr0 = 0.05

    def cool(prob, n, b1, b2, q, seeds, passes):
        res = []
        for seed in seeds:
            g = np.random.default_rng(seed)
            Wst = prob.W_star + lr0 * g.standard_normal((prob.K, prob.d))
            T150 = 150 * n
            r = adam_table_fast(prob, Wst, lambda t: lr0 * q ** (t / n), passes * n, b1, b2, 0.0,
                                np.random.default_rng(seed + 100), record=(T150 - 1,))
            row = {"D_150": r.get(T150 - 1, r[passes * n]) if passes > 150 else r[passes * n]}
            row["ratio_150"] = row["D_150"] / (lr0 * q ** 150) ** 2
            if passes > 150:
                row["D_end"] = r[passes * n]
                row["ratio_end"] = row["D_end"] / (lr0 * q ** passes) ** 2
            res.append(row)
        return res

    prob40 = problems.make_matrix_ls(n=40, d=6, K=3, kappa=100.0, alpha=1.0, seed=5)
    optimum.solve_optimum(prob40)
    for q in (0.90, 0.95, 0.97, 0.98, 0.99):
        out[f"R1 n=40 b1=0.9,b2=0.999,q={q:g},passes=400"] = cool(prob40, 40, 0.9, 0.999, q, (21, 22, 23), 400)
    for q in (0.80, 0.81, 0.82):
        out[f"R2 n=40 b1=0.9,b2=0.99,q={q:g},passes=400"] = cool(prob40, 40, 0.9, 0.99, q, (21, 22, 23), 400)
    prob160 = problems.make_matrix_ls(n=160, d=6, K=3, kappa=100.0, alpha=1.0, seed=5)
    optimum.solve_optimum(prob160)
    for b1, b2 in ((0.9, 0.99), (0.9, 0.9), (0.0, 0.0)):
        for q in (0.45, 0.50, 0.55):
            out[f"R3 n=160 b1={b1},b2={b2},q={q:g},passes=150"] = cool(prob160, 160, b1, b2, q, (21, 22, 23), 150)
    for name in ("ls-cond-axis", "ls-cond"):
        prob = C.problem(INSTANCES[name])
        for mode, power in (("identity", 1.0), ("frozen", 0.5), ("frozen", 1.0), ("refresh", 1.0)):
            delta = 0.0 if mode == "identity" else 1e-3
            for mult in (1, 2, 4, 8, 16):
                vals = []
                for seed in (5, 6, 7):
                    with np.errstate(all="ignore"):
                        h = raw_metric_saga(prob, mode, power, delta, 100, np.random.default_rng(seed), mult=mult)
                    vals.append({"pass80": h[8], "pass100": h[10]})
                out[f"R4 {name} {mode} p={power:g} delta={delta:g} mult={mult}"] = vals
    return out


def review_main():
    """Adds the key 'review_contradiction_phase' (check_review) to the existing JSON without rerunning the rest."""
    t0 = time.perf_counter()
    with open(OUT) as fh:
        res = json.load(fh)
    res["review_contradiction_phase"] = rv = check_review()
    for k, v in rv.items():
        print(f"  {k}: " + "; ".join(", ".join(f"{a}={b:.2g}" for a, b in row.items()) for row in v), flush=True)
    res["review_seconds"] = time.perf_counter() - t0
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\nupdated {os.path.relpath(OUT, ROOT)} in {res['review_seconds']:.0f} s")


def main():
    if "--review" in sys.argv:
        review_main()
        return
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261221)
    res = {"instances": {}, "floors": list(FLOORS), "damps": list(DAMPS)}
    print("(C8) SAGA in the raw-table metric (relative squared distance every 10 passes)", flush=True)
    res["check_raw_metric_saga"] = c8 = check_raw_metric_saga()
    for k, v in c8.items():
        print(f"  {k}: " + " ".join(f"{x:.1e}" for x in v), flush=True)
    print("(C7) critical cooldown scan", flush=True)
    res["check_cooldown_scan"] = cs7 = check_cooldown_scan()
    for k, v in cs7.items():
        if "on_schedule" not in v:
            print(f"  {k}: " + ", ".join(f"{x:.2g}" for x in v["D_every_25_passes"]), flush=True)
            continue
        print(f"  {k}: on schedule {v['on_schedule']}, D/lr^2 at end " + ", ".join(f"{x:.3g}" for x in v["D_over_lr2_end"])
              + "; D at end " + ", ".join(f"{x:.2g}" for x in v["D_end"]), flush=True)
    print("(C5-C6) floors and geometric schedules of table-fed Adam on least squares", flush=True)
    res["check_floor_schedule"] = cf = check_floor_and_schedule(rng)
    for k, v in cf.items():
        print(f"  {k}: {v}", flush=True)
    print("(C) checks of the lemmas", flush=True)
    res["check_adam_direction"] = ca = check_adam_direction(rng)
    for k, v in ca.items():
        print(f"  Lemma 6 {k}: B (60 lags, normalized) = {v['B_truncated_T60']:.3f} (infinite horizon "
              f"{v['B_infinite_horizon']:.3f}), c = {v['c']:.2f}, min slack/(|a|+Delta) = "
              f"{v['min_slack_over_scale']:.3e} (>= 0 expected), max |O|/B = {v['max_absO_over_B']:.4f}", flush=True)
    res["check_staleness"] = cs = check_staleness(rng)
    print(f"  Lemma 4: max lhs/rhs softmax {cs['softmax']['max_ratio_lhs_over_rhs']:.3f}, "
          f"ls {cs['ls']['max_ratio_lhs_over_rhs']:.3f}; tight LS case ratio {cs['ls_tight_case_ratio']:.6f}", flush=True)
    res["check_softmax_sup"] = cm = check_softmax_sup(rng)
    print(f"  Lemma 3: max value/formula {cm['max_value_over_formula']:.6f} (<= 1), two-point attains "
          f"{cm['two_point_attains']:.6f}, max inf->1 norm of softmax Hessians {cm['max_inf_to_1_norm']:.6f} (<= 1)",
          flush=True)
    res["check_scale_covariance"] = cc = check_scale_covariance(rng)
    print("  Proposition 8 (scale covariance, s = 1e-3): " + ", ".join(f"{k}: {v:.2e}" for k, v in cc.items()),
          flush=True)
    for name, s in INSTANCES.items():
        r = metric_table(name, s)
        res["instances"][name] = r
        sm = r["summary"]
        print(f"\n(A) {name} ({r['loss']}, n={r['n']}, K x d = {r['K']} x {r['d']}); R_P^2/mu_P: global | local "
              f"(certified R_P^2) | local (R_P^2 at W_*)  [best floor/damping]", flush=True)
        for key, v in sm.items():
            extra = f"  fullspace-local {v['kappa_loc_fullspace']:.0f}" if "kappa_loc_fullspace" in v else ""
            print(f"  {key:12s} {v['kappa_glob']:10.0f} {v.get('at_glob', ''):12s} | {v['kappa_loc']:9.0f} "
                  f"{v.get('at_loc', ''):12s} | {v['kappa_loc_local_R2']:9.0f} {v.get('at_loc_local_R2', '')}{extra}",
                  flush=True)
        fs, fh = r["fisher_diag_stats"], r["fisher_vs_hessian"]
        print(f"  Fisher diagonal: min/max {fs['min_over_max']:.3e}, class spread {fs['row_spread']:.2f}, feature "
              f"spread {fs['col_spread']:.2f}; corr(log F, log (h - lam)) = {fh['corr_log']:.3f}", flush=True)
        sg = r["sign"]
        print(f"  (B) sign: c_inf1 = {sg['c_inf1']:g}, Lmax_inf = {sg['Lmax_inf']:.3g} (Lmax_op = {sg['Lmax_op']:.3g},"
              f" ratio {sg['Lmax_inf'] / sg['Lmax_op']:.1f}), mu_inf glob/loc = {sg['mu_inf_glob']:.3g}/"
              f"{sg['mu_inf_loc']:.3g}, mu_op glob = {sg['mu_op_glob']:.3g}; certified passes per e: sign "
              f"{sg['passes_per_e_sign']:.3g}, polar {sg['passes_per_e_polar']:.3g}, ratio "
              f"{sg['ratio_sign_over_polar']:.1f}", flush=True)
        for key in ("adam_b1=0.9,b2=0.9", "adam_b1=0.9,b2=0.999"):
            a = sg[key]
            print(f"  (B) {key}: B = {a['B']:.3f}, c = {a['c']:.2f}, L_eff(1)/mu_inf = {a['L_eff_at_1'] / sg['mu_inf_glob']:.3g}, "
                  f"certified passes per e {a['passes_per_e']:.3g} (polar {sg['passes_per_e_polar']:.3g}); "
                  f"floor bound D <= {a['floor_const_over_eta2']:.3g} eta^2", flush=True)
    res["seconds"] = time.perf_counter() - t0
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\nwrote {os.path.relpath(OUT, ROOT)} in {res['seconds']:.0f} s")


if __name__ == "__main__":
    main()
