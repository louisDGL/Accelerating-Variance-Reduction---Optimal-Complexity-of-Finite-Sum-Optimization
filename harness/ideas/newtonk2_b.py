"""newtonk2_b: newtonk2_a with the fixes of the divergence on by default (ls = 1: the row equation solved by Newton with backtracking on a convex function; scap = 1: Sigma itself shrunk where h0 Sigma > cap, as Q5 (b) for K = 2; keepm = 1: a row's matrix kept only if the change is also small in the metric of its leverage). newtonk2_a: newtonk_d with diagnostics (DIAG) and the knob scap. newtonk_d: RampNewton (Q0-Q9 of grit_rules.md) for K classes: one quadratic model per row in its K scores, curvature diag(p) - pp' (rank K - 1), one linear system per block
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
         "test": 1,           # Q7: return the point only when it beats 0 on the rows of the block
         "scap": 1,           # 1: shrink Sigma itself where h0 Sigma > cap, as Q5 (b) does for K = 2 (s <- min(s, 0.9/h0)); 0: as newtonk_d
         "ls": 1,             # 1: the row equation solved as the minimum of a convex function, Newton with backtracking (no step cap); 0: as newtonk_d (steps capped at 4, 60 of them)
         "keepm": 1}          # 1: a row's matrix is kept only if, besides, the change is small in the metric of the leverage: max |eig(Sigma^1/2 dM Sigma^1/2)| <= keep


DIAG = []       # per block: diagnostics, read by the driver only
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
    hf, mf = np.ones(n), np.ones(n)                                        # chord factors of the model's curvature and of the matrix's
    rec.note_memory(n * (6 * K + K * K) + 3 * D * D)                     # per row: c, p0, z0, pm, cs (K each), om, and its K x K leverage; S, factor, inverse
    I_K = np.eye(K)
    del TRACE[:]
    del DIAG[:]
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
        H0 = (hf[idx] * old)[:, None, None] * curv(p0[idx])
        M0 = (om[idx] * mf[idx])[:, None, None] * curv(pm[idx])
        r = (c[idx] + np.einsum("ikl,il->ik", H0, A)) * old[:, None]
        Tm = Sh @ (H0 if o["out"] else M0) @ Sh
        te, tU = np.linalg.eigh(Tm)
        temax = float(te.max()) if b else 0.0
        nover = int((te > o["cap"]).sum())
        if o["scap"]:
            gte = np.where(te <= o["cap"], 1 / (1 - np.minimum(te, o["cap"])), o["cap"] / (np.maximum(te, 1e-300) * (1 - o["cap"])))
        else:
            gte = 1 / (1 - np.minimum(te, o["cap"]))
        inv = (tU * gte[:, None, :]) @ np.transpose(tU, (0, 2, 1))
        V = Sh @ inv @ Sh                                                  # cavity covariance of the scores
        E = np.zeros((b, K))
        E[np.arange(b), yb] = 1
        # new point z: z = A + V (r - g(z)), g = softmax - e_y
        z = A.copy()
        act = np.ones(b, bool)
        if o["ls"]:
            vq, Q = np.linalg.eigh(V)
            vinv = np.where(vq > 1e-12 * np.maximum(vq.max(1, keepdims=True), 1e-300), 1 / np.maximum(vq, 1e-300), 0.0)
            Vp = (Q * vinv[:, None, :]) @ np.transpose(Q, (0, 2, 1))
            c0 = A + np.einsum("ikl,il->ik", V, r)                         # phi(z) = 1/2 (z - c0)' V^+ (z - c0) + lse(z) - z_y
            ar = np.arange(b)

            def phi(zz, rows):
                u = zz - c0[rows]
                return 0.5 * np.einsum("ik,ikl,il->i", u, Vp[rows], u) + lse(zz) - zz[np.arange(len(rows)), yb[rows]]
            for it in range(60):
                if not act.any():
                    break
                rows = np.flatnonzero(act)
                zi = z[rows]
                pz = softmax(zi)
                F = c0[rows] - np.einsum("ikl,il->ik", V[rows], pz - E[rows]) - zi
                J = I_K[None] + V[rows] @ curv(pz)
                dz = np.linalg.solve(J, F[:, :, None])[:, :, 0]
                big = np.abs(dz).max(1)
                small = big <= o["tol"]
                if it == 0:
                    dz[small] = 0
                gphi = np.einsum("ikl,il->ik", Vp[rows], zi - c0[rows]) + pz - E[rows]
                slope = (gphi * dz).sum(1)
                q0 = phi(zi, rows)
                t = np.ones(len(rows))
                for _ in range(40):
                    bad = phi(zi + t[:, None] * dz, rows) > q0 + 1e-4 * t * slope + 1e-12 * np.abs(q0)
                    if not bad.any():
                        break
                    t[bad] *= 0.5
                z[rows] = zi + t[:, None] * dz
                act[rows[small]] = False
        for it in range(0 if o["ls"] else 60):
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
        nconv = int(act.sum())
        dzmax = float(np.abs(z - A).max()) if b else 0.0
        p = softmax(z)
        H = curv(p)
        fac = np.ones(b)
        if o["chord"] > 0:
            mv = np.abs(z0[idx] - z).max(1)
            ch = old & (mv > o["chord"])
            if ch.any():
                # raise the curvature so that the model has the right value at z0 too (along z0 - z)
                dzv = z0[idx][ch] - z[ch]
                fz0 = lse(z0[idx][ch]) - z0[idx][ch][np.arange(ch.sum()), yb[ch]]
                f1 = lse(z[ch]) - z[ch][np.arange(ch.sum()), yb[ch]]
                g1 = (p[ch] - E[ch])
                need = 2 * (fz0 - f1 - (g1 * dzv).sum(1)) / np.maximum((dzv * np.einsum("ikl,il->ik", H[ch], dzv)).sum(1), 1e-300)
                fac[ch] = np.clip(need, 1, 1e6)
                H[ch] *= fac[ch][:, None, None]
        g = p - E
        cn = g - np.einsum("ikl,il->ik", H, z)
        r1 = cn + np.einsum("ikl,il->ik", H, A)
        ellv = np.einsum("ikl,ilk->i", H, Sig)                             # tr(H Sigma): the row's leverage
        top = np.maximum(1, 1 / np.maximum(C * ellv, 1e-300))
        omn = np.where(u[idx] < C * ellv, top, 0.0)
        was = (om[idx] > 0) & (np.trace(curv(pm[idx]), axis1=1, axis2=2) > 1e-12)
        omn = np.where(was, np.minimum(om[idx], top), omn)
        Mn = omn[:, None, None] * H
        dM = Mn - M0
        same = np.sqrt((dM ** 2).sum((1, 2))) <= o["keep"] * np.maximum(np.sqrt((Mn ** 2).sum((1, 2))), np.sqrt((M0 ** 2).sum((1, 2))))
        same &= old
        if o["keepm"] and same.any():
            sm = np.flatnonzero(same)
            lam_ = np.abs(np.linalg.eigvalsh(Sh[sm] @ dM[sm] @ Sh[sm])).max(1)
            same[sm[lam_ > o["keep"]]] = False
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
        pm[newp] = p[~same]
        mf[newp] = fac[~same]
        hf[idx] = fac
        cs[idx] = r1 - np.einsum("ikl,il->ik", Mfin, A)
        c[idx], p0[idx], z0[idx] = cn, p, z
        seen[idx] = True
        DIAG.append(dict(T=T, temax=temax, nover=nover, nconv=nconv, dzmax=dzmax, facmax=float(fac.max()) if b else 1.0, nfac=int((fac > 1).sum()),
                         ommax=float(om[idx].max()) if b else 0.0, Amax=float(np.abs(A).max()) if b else 0.0))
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
        dW1 = cho_solve(state["fac"], G.reshape(-1))
        W[:] -= dW1.reshape(K, d)
        G[:] = 0
        DIAG[-1].update(dW=float(np.abs(dW1).max()), W=float(np.abs(W).max()), passes=rec.passes(), mu=mu_new, b=bsz)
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
            DIAG[-1].update(dW=float(np.abs(dW).max()), W=float(np.abs(W).max()), passes=rec.passes())
            G[:] -= ((S @ dW) + mu * dW).reshape(K, d)
            rec.log(factorizations=state["nfac"])
            if give(Dv >= -3 * np.sqrt(Ev)):
                return
