"""Second implementation of NIM (auditor audit_integ), reduced coordinates (gauge basis, D = (K-1) d), written from Algorithm 1 (p. 4), (6), (7) and
Sections 4.1 to 4.3 of Rodomanov and Kropotov (ICML 2016), with the freedoms the paper leaves:
  b      batch size (the paper: "bigger mini-batches usually increase the number of iterations needed", p. 7); default prob.b
  alpha  step length of Algorithm 1 (constant)      alpha0, p0: alpha_k = alpha0 during the first p0 passes, then alpha (alpha_k in (0,1], p. 2)
  init   "empty": third strategy of Section 4.1;  "sgd": second strategy (the n - 1 first points come from SGD, H, u, g built on the way), step
         gam 4 / mean |x|^2 (constant), then NIM
  ramp   alpha_k = min(alpha, alpha0 + (alpha - alpha0) passes / p0)
Charges: one residual per row, one Gram item per row and pair of classes, as bp_nim."""
import os
import sys

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

KD_MAX = 4096                       # refusal rule of _bp_nim.py: sparse data or K d above this

def run(prob, o, seed, rec):
    if prob.sparse or prob.K * prob.d > KD_MAX:
        rec.note_memory(0)
        return np.zeros((prob.K, prob.d))
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam; b = int(o.get("b", prob.b)); K1 = K - 1; D = K1 * d
    al, a0, p0 = float(o.get("alpha", 1.0)), o.get("alpha0"), float(o.get("p0", 0)); sgd = o.get("init") == "sgd"
    Q = core.gauge_basis(K); ia, ic = np.triu_indices(K, 1); L = len(ia); E = np.zeros((L, K)); E[range(L), ia] = 1; E[range(L), ic] = -1; EQ = E @ Q
    perm = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]).permutation(n)
    gam = float(o.get("gam", 1.0)) * 4.0 / float(prob.feature_stats()[0].mean()) if sgd else 0.0
    H, h = np.zeros((D, D)), np.zeros((K1, d)); U, S = np.zeros((n, L)), np.zeros((n, K)); w = np.zeros((K1, d)); npass = 0
    rec.note_memory(n * L + n * K + 2 * D * D + 2 * D)
    while not rec.stop:
        for s in range(0, n, b):
            idx = perm[s:s + b]
            if rec.stop or not rec.room(len(idx)): return Q @ w
            r = prob.residuals(Q @ w, idx); P = prob.probabilities(r, idx); z = np.log(np.maximum(P, 1e-300))
            u = P[:, ia] * P[:, ic]; q = ((z @ E.T) * u) @ E - r                              # H_i(v) v - grad f_i(v), row coefficients
            h += Q.T @ prob.backproject(q - S[idx], idx) / n
            for l in range(L):
                G = prob.weighted_gram(idx, (u[:, l] - U[idx, l]) / n)
                H += np.kron(np.outer(EQ[l], EQ[l]), G)
            U[idx], S[idx] = u, q
            if sgd and npass == 0:
                w = w - gam * (Q.T @ prob.backproject(r, idx) / len(idx) + lam * w)
            else:
                x = sla.cho_solve(sla.cho_factor(H + lam * np.eye(D), lower=True, check_finite=False), h.ravel(), check_finite=False).reshape(K1, d)
                pn = prob.grads / n; a = al
                if a0 is not None and pn < p0: a = min(al, a0 + (al - a0) * pn / p0) if o.get("ramp") else a0
                w = a * x + (1 - a) * w
            rec.after_update(Q @ w)
        npass += 1
    return Q @ w
