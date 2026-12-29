"""newtonk_e: RampNewton (Q0-Q9 of grit_rules.md) for K classes: one quadratic model per row in its K scores, curvature diag(p) - pp' (rank K - 1), one linear system per block
on the K x d weights, no step size. The leverage of a row becomes a K x K matrix (the scores' covariance under the inverse of the matrix), computed exactly from the last factor."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

KNOBS = {"C": 10.0,          # Q5 (e): a row enters the matrix with probability min(1, C tr(H Sigma)); C grows by `grow` per pass
         "grow": 4.0,
         "blocks": 5,         # blocks per later pass (Q4)
         "tol": 0.3,          # accuracy of the row equation, in scores (Q5 c)
         "cap": 0.9,          # largest eigenvalue of Sigma^1/2 H0 Sigma^1/2 taken out (Q5 b)
         "keep": 0.1,         # relative change of a row's matrix that is not made (Q5 e)
         "refactor": 0.5,     # change of the matrix, trace norm in the metric of the factor, after which it is factored again (Q6)
         "out": 1,            # 1: take out the row's model curvature H0 (as the rules); 0: take out what the row puts in the matrix
         "chord": 2.0,        # move of a row's point beyond which the curvature is raised to the chord's (0: never)
         "test": 1}           # Q7: return the point only when it beats 0 on the rows of the block


TRACE = []      # (reads in passes, model of the multiplications so far): read by the driver, never by the run


def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def curv(p):
    return p[:, :, None] * np.eye(p.shape[1])[None] - p[:, :, None] * p[:, None, :]


def lse(Z):
    t = Z.max(axis=1)
    return np.log(np.exp(Z - t[:, None]).sum(axis=1)) + t


def run(prob, knobs, seed, rec):
    o, n, d, K, lam = knobs, prob.n, prob.d, prob.K, prob.lam
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    order, u = rng.permutation(n), rng.random(n)
    y = np.asarray(prob.labels())
    D = K * d
    W, G, S = np.zeros((K, d)), np.zeros((K, d)), np.zeros((D, D))
    c, p0, z0 = np.zeros((n, K)), np.zeros((n, K)), np.zeros((n, K))       # the row's model: slope c + H(p0) a
    om, pm, cs = np.zeros(n), np.zeros((n, K)), np.zeros((n, K))         # what is in the sums: slope cs + om H(pm) a
    lev = np.zeros((n, K, K))                                              # leverage matrices of the second pass
    seen = np.zeros(n, bool)
    Hm, Mm = np.zeros((n, K, K)), np.zeros((n, K, K))                      # the row's model curvature, and its block in the matrix
    rec.note_memory(n * (4 * K + 3 * K * K + 1) + 3 * D * D)             # per row: c, p0, z0, cs (K each), om, its model and matrix blocks and leverage (K x K); S, factor, inverse
    I_K = np.eye(K)
    del TRACE[:]
    cost = {"m": 0.0}
    Dr = d * (K - 1)
    state = {"mu": 0.0, "fac": None, "Pinv": None, "e": 0.0, "HD": 0.0, "HE": 0.0, "nfac": 0}

    def factor(mu):
        A = S + mu * np.eye(D)
        state["fac"] = cho_factor(A)
        state["Pinv"] = cho_solve(state["fac"], np.eye(D))
        state["nfac"] += 1
        cost["m"] += Dr ** 3 / 6 + 2 * Dr ** 2                             # factor of the reduced system, and its two solves

    def visit(idx, T, C, first_block):
        Xl = prob.rows(idx)                                                # one read per row: pays for the scores below
        A = np.asarray(Xl @ W.T)                                           # the one product with the weights, seen by the meter
        X = Xl.toarray() if hasattr(Xl, "toarray") else np.asarray(Xl)
        prob.charge(0)                                                     # X is used out of sight only for data-only arithmetic: x x' (Q8: not a read), R'X, leverages
        yb = y[idx]
        b = len(idx)
        cost["m"] += b * (2 + 8) * K * d                                   # scores, R'X, leverage from 8 random vectors
        # leverage matrices Sigma_i = (I x x_i)' (S + mu I)^-1 (I x x_i)
        if first_block:
            Sig = (X * X).sum(1)[:, None, None] / state["mu_new"] * I_K[None]
        elif T >= 3:
            Sig = lev[idx]
        else:
            P4 = state["Pinv"].reshape(K, d, K, d)
            Sig = np.einsum("ia,kalb,ib->ikl", X, P4, X, optimize=True)
            if T == 2:
                lev[idx] = Sig
        ev, U = np.linalg.eigh(Sig)
        ev = np.clip(ev, 0, None)
        R = U * np.sqrt(ev)[:, None, :]                                    # Sigma^1/2 = R U'
        Sh = R @ np.transpose(U, (0, 2, 1))
        old = seen[idx]
        H0 = Hm[idx]
        M0 = Mm[idx]
        r = (c[idx] + np.einsum("ikl,il->ik", H0, A)) * old[:, None]
        Tm = Sh @ (H0 if o["out"] else M0) @ Sh
        te, tU = np.linalg.eigh(Tm)
        te = np.minimum(te, o["cap"])
        inv = (tU / (1 - te)[:, None, :]) @ np.transpose(tU, (0, 2, 1))
        V = Sh @ inv @ Sh                                                  # cavity covariance of the scores
        E = np.zeros((b, K))
        E[np.arange(b), yb] = 1
        # new point z: z = A + V (r - g(z)), g = softmax - e_y
        z = A.copy()
        act = np.ones(b, bool)
        for it in range(60):
            if not act.any():
                break
            zi = z[act]
            pz = softmax(zi)
            F = A[act] + np.einsum("ikl,il->ik", V[act], r[act] - (pz - E[act])) - zi
            J = I_K[None] + V[act] @ curv(pz)
            dz = np.linalg.solve(J, F[:, :, None])[:, :, 0]
            big = np.abs(dz).max(1)
            dz *= np.minimum(1, 4 / np.maximum(big, 1e-300))[:, None]
            small = big <= o["tol"]
            if it == 0:
                dz[small] = 0                                              # the first step is small: z = A
            z[act] = zi + dz
            a_idx = np.flatnonzero(act)
            act[a_idx[small]] = False
        p = softmax(z)
        H = curv(p)
        if o["chord"] > 0:
            mv = np.abs(z0[idx] - z).max(1)
            ch = old & (mv > o["chord"])
            if ch.any():
                # raise the curvature so that the model has the right value at z0 too (along z0 - z)
                dzv = z0[idx][ch] - z[ch]
                fz0 = lse(z0[idx][ch]) - z0[idx][ch][np.arange(ch.sum()), yb[ch]]
                f1 = lse(z[ch]) - z[ch][np.arange(ch.sum()), yb[ch]]
                g1 = (p[ch] - E[ch])
                gap2 = 2 * np.maximum(fz0 - f1 - (g1 * dzv).sum(1) - 1e-6 * (np.abs(z0[idx][ch]).sum(1) + np.abs(z[ch]).sum(1)), 0)
                cur = (dzv * np.einsum("ikl,il->ik", H[ch], dzv)).sum(1)
                uv = dzv - dzv.mean(1, keepdims=True)                      # off the direction 1, where the loss is flat
                nu = (uv * uv).sum(1)
                al = np.maximum(gap2 - cur, 0) / np.maximum(nu * nu, 1e-300)
                H[ch] += al[:, None, None] * uv[:, :, None] * uv[:, None, :]   # rank one along the move: bounded by the largest curvature
        g = p - E
        cn = g - np.einsum("ikl,il->ik", H, z)
        r1 = cn + np.einsum("ikl,il->ik", H, A)
        ellv = np.einsum("ikl,ilk->i", H, Sig)                             # tr(H Sigma): the row's leverage
        top = np.maximum(1, 1 / np.maximum(C * ellv, 1e-300))
        omn = np.where(u[idx] < C * ellv, top, 0.0)
        was = (om[idx] > 0) & (np.trace(M0, axis1=1, axis2=2) > 1e-12)
        omn = np.where(was, np.minimum(om[idx], top), omn)
        Mn = omn[:, None, None] * H
        dM = Mn - M0
        same = np.sqrt((dM ** 2).sum((1, 2))) <= o["keep"] * np.maximum(np.sqrt((Mn ** 2).sum((1, 2))), np.sqrt((M0 ** 2).sum((1, 2))))
        same &= old
        dM[same] = 0
        Mfin = np.where(same[:, None, None], M0, Mn)
        G[:] += (r1 - cs[idx] - np.einsum("ikl,il->ik", M0, A)).T @ X
        ch = ~same & (np.abs(dM).sum((1, 2)) > 0)
        cost["m"] += ch.sum() * (K - 1) ** 2 * d * d / 2                   # rank K-1 update of the matrix, symmetric
        if ch.any():
            S[:] += np.einsum("ikl,ia,ib->kalb", dM[ch], X[ch], X[ch], optimize=True).reshape(D, D)
            if T >= 2:
                state["e"] += np.abs(np.linalg.eigvalsh(Sh[ch] @ dM[ch] @ Sh[ch])).sum()
        # store
        newp = idx[~same]
        om[newp] = omn[~same]
        Mm[newp] = Mn[~same]
        Hm[idx] = H
        cs[idx] = r1 - np.einsum("ikl,il->ik", Mfin, A)
        c[idx], p0[idx], z0[idx] = cn, p, z
        seen[idx] = True
        # Q7 test values (scores before the visit)
        tv = np.log(K) - (lse(A) - A[np.arange(b), yb])
        return tv.sum(), (tv ** 2).sum()

    def give(passed):
        TRACE.append((rec.passes(), cost["m"]))
        return rec(W.copy() if passed or not o["test"] else np.zeros((K, d)))

    # first pass
    m, C, firstb = 0, o["C"], True
    while m < n:
        bsz = max(64, d * (K - 1), min(m // 4, n // 10))
        bsz = int(8 * np.ceil(bsz / 8))
        if m + bsz + bsz // 4 >= n:
            bsz = n - m
        idx = order[m:m + bsz]
        mu_new = (m + bsz) * lam
        state["mu_new"] = mu_new
        Dv, Ev = visit(idx, 1, C, firstb)
        G[:] += (mu_new - state["mu"]) * W
        state["mu"] = mu_new
        factor(mu_new)
        W[:] -= cho_solve(state["fac"], G.reshape(-1)).reshape(K, d)
        G[:] = 0
        if firstb:
            passed = False
        else:
            state["HD"] = 0.75 * state["HD"] + Dv
            state["HE"] = 0.75 ** 2 * state["HE"] + Ev
            passed = state["HD"] > 3 * np.sqrt(state["HE"])
        firstb = False
        m += bsz
        if give(passed):
            return
    mu = n * lam
    T = 1
    nb = int(o["blocks"])
    size = 8 * int(np.ceil(np.ceil(n / 8) / nb))
    while True:
        T += 1
        C *= o["grow"]
        for j in range(nb):
            idx = order[j * size:(j + 1) * size]
            if len(idx) == 0:
                continue
            Dv, Ev = visit(idx, T, C, False)
            if state["e"] > o["refactor"]:
                factor(mu)
                state["e"] = 0.0
            dW = cho_solve(state["fac"], G.reshape(-1))
            cost["m"] += 3 * Dr ** 2                                       # two triangular solves and (S + mu I) dW
            W[:] -= dW.reshape(K, d)
            G[:] -= ((S @ dW) + mu * dW).reshape(K, d)
            rec.log(factorizations=state["nfac"])
            if give(Dv >= -3 * np.sqrt(Ev)):
                return
