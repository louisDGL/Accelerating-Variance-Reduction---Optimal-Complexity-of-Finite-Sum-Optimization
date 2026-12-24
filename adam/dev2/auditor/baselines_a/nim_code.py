"""NIM as its authors' public code runs it (arodomanov/nim_icml16_code, optim.cc, functions NIM, nim_update_model and cg; main.cc for the
defaults), for the check of the published baselines. Differs from _bp_nim.py in ONE thing, the inner solver: conjugate gradients on the model, started at the
previous model minimizer, at least one iteration, stopped when the sup norm of the residual is at most tol, with
    tol = 1 during the first pass ("don't care too much about accuracy during first pass"),
    tol = min(1, sqrt(s)) s afterwards, s = sup norm of g + lam x at the current point (criterion (9) of the paper with gamma = 1/2, x in place of the mean of the v_i).
Everything else is Algorithm 1: empty start, cyclic order, unit step, x_0 = 0. The code's batch is 100 (run_experiments.py), its default 1.
Softmax form: the Hessian is held as one d x d matrix per pair of classes, G_ab = (1/n) sum p_a p_b x x'; (H W)_a = sum_b G_ab (W_a - W_b).
Charges: as _bp_nim.py (one component gradient per row, one Gram item per row and pair of classes; products with matrices in memory are free).
cfg: b (batch), alpha (step), first ("one": tol 1 in pass 1, as the code; "rule": the rule of (9) from the start), tolf (factor on the tolerance after pass 1)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402,F401

SPEC = {"name": "nim_code", "hypers": {}, "fixed": {}, "default": lambda prob: {}, "needs_dense": True, "role": "published",
        "source": "Rodomanov, Kropotov, ICML 2016, and the authors' public code"}
LAST = {}


def run(prob, cfg, seed, rec):
    n, K, d, lam = prob.n, prob.K, prob.d, prob.lam
    b = int(cfg.get("b", prob.b)); al = float(cfg.get("alpha", 1.0)); first = cfg.get("first", "one"); tolf = float(cfg.get("tolf", 1.0))
    ia, ib = np.triu_indices(K, 1); L = len(ia)
    perm = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1]).permutation(n)      # the permutation of _bp_nim.py
    G = np.zeros((L, d, d)); g, u = np.zeros((K, d)), np.zeros((K, d))
    U, Rt, S = np.zeros((n, L)), np.zeros((n, K)), np.zeros((n, K))
    w, wb = np.zeros((K, d)), np.zeros((K, d)); its = cnt = 0
    rec.note_memory(n * (L + 2 * K) + L * d * d + 4 * K * d)

    def mv(V):
        O = lam * V
        for l in range(L):
            t = G[l] @ (V[ia[l]] - V[ib[l]])
            O[ia[l]] += t; O[ib[l]] -= t
        return O

    npass = 0
    while not rec.stop:
        for s in range(0, n, b):
            idx = np.sort(perm[s:s + b])
            if rec.stop or not rec.room(len(idx)):
                return w
            r = prob.residuals(w, idx); P = prob.probabilities(r, idx)
            z = np.log(np.maximum(P, 1e-300)); pz = P * z
            q = pz - P * pz.sum(axis=1, keepdims=True)                      # row coefficients of H_i(v) v
            un = P[:, ia] * P[:, ib]
            D = np.concatenate([r - Rt[idx], q - S[idx]], axis=1)
            B = prob.backproject(D, idx) / n
            g += B[:K]; u += B[K:]
            for l in range(L):
                G[l] += prob.weighted_gram(idx, (un[:, l] - U[idx, l]) / n)
            U[idx], Rt[idx], S[idx] = un, r, q
            sg = float(np.abs(g + lam * w).max())
            tol = 1.0 if (npass == 0 and first == "one") else tolf * min(1.0, sg ** 0.5) * sg
            x = wb.copy(); res = mv(x) - (u - g); dr = -res; r2 = float(np.vdot(res, res)); it = 0
            while it == 0 or (it < K * d and float(np.abs(res).max()) > tol):
                ad = mv(dr); c = float(np.vdot(dr, ad))
                if not c > 0.0:
                    break
                a = r2 / c
                x = x + a * dr; res = res + a * ad
                r3 = float(np.vdot(res, res)); dr = -res + (r3 / r2) * dr; r2 = r3; it += 1
                if r2 == 0.0:
                    break
            wb = x; its += it; cnt += 1
            w = w + al * (wb - w)
            rec.after_update(w)
        npass += 1
        LAST["cg"] = its / max(cnt, 1)
    return w
