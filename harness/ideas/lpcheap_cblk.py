"""lpcheap_cblk: Laplace propagation (Smola, Vishwanathan, Eskin 2003) with a class-diagonal curvature in each row's model, solved on the plane sum_a w_a = 0.

The model of a row has the curvature gamma * diag(p (1 - p)) over the K classes instead of C = diag(p) - p p'; any positive semi-definite curvature leaves
LP's fixed point unchanged (each model is tangent to its row's loss where it was last visited). Restricted to the plane of weights whose classes sum to zero
(where the optimum lies and where softmax is not blind), this curvature is Pi diag(c) Pi, invariant to a shift of the scores, and gamma = 2 majorizes C
(C is diagonally dominant) and gives exactly LP with two classes. The sum of the models is K blocks M_a = n lam I + sum_i c_ia x_i x_i' under the
constraint; LP's visit needs the constrained inverse, Sigma = blockdiag(P_a) - Pbar S^-1 Pbar', S = sum_a P_a, P_a = M_a^-1. We keep P_a and S^-1 by
rank-one (rank-K) updates: about 5 K d^2 multiplications a visit, against K (K-1)^2 d^2 for exact LP. S^-1 is formed again at the start of each pass.
Counting: one read per visit (prob.rows pays the score); the products with the blocks are arithmetic, as in the study's count for LP (gritl.c)."""
import numpy as np

KNOBS = {"gamma": 2.0, "newton": 40}


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x, float)


def _soft(u):
    e = np.exp(u - u.max())
    return e / e.sum()


def _solve(zm, G, y, iters):
    """r = softmax(zm - G r) - e_y: Newton with halved steps on r'G r / 2 + loss(zm - G r) (as gritl.c); G is K x K, positive semi-definite, G 1 = 0."""
    K = len(zm)
    r = np.full(K, 1.0 / K)
    r[y] -= 1.0
    st = np.zeros(K)
    was, f = np.inf, 1.0

    def value(rr):
        u = zm - G @ rr
        m = u.max()
        return m + np.log(np.exp(u - m).sum()) - u[y] + 0.5 * rr @ (G @ rr), u
    u = zm - G @ r
    for _ in range(iters):
        rr = r + f * st
        v, uu = value(rr)
        if v > was + 1e-12 * (1 + abs(was)) and f > 1e-7:
            f *= 0.5
            continue
        was, f, r, u = v, 1.0, rr, uu
        p = _soft(u)
        b = p - r
        b[y] -= 1.0
        if b @ b < 1e-28:
            break
        C = np.diag(p) - np.outer(p, p)
        st = np.linalg.solve(C @ G + np.eye(K), b)
    return u


def run(prob, knobs, seed, rec):
    n, d, K, lam = prob.n, prob.d, prob.K, prob.lam
    gam, iters = float(knobs["gamma"]), int(knobs["newton"])
    y_all = np.asarray(prob.labels(), int)
    order = np.random.default_rng(seed).permutation(n)
    W = prob.start(seed)                                    # (K, d), its classes sum to zero at all times
    ZO, GO, CO = np.zeros((n, K)), np.zeros((n, K)), np.zeros((n, K))
    seen = np.zeros(n, bool)
    P = np.repeat((np.eye(d) / (n * lam))[None], K, axis=0)
    rec.note_memory((K + 1) * d * d + 3 * n * K)
    eK = np.eye(K)
    while True:
        Si = np.linalg.inv(P.sum(0))                        # S^-1, formed again at each pass
        Si = 0.5 * (Si + Si.T)
        for i in order:
            x = _dense(prob.rows([i]))[0]                  # one read: pays the score below
            y = y_all[i]
            z = W @ x
            V = P @ x                                      # (K, d)
            s = V @ x
            Y = Si @ V.T                                   # (d, K)
            Z = V @ Y                                      # (K, K)
            co = CO[i]
            den = 1.0 - co * s
            E = co / den
            IEZ = np.linalg.inv(eK + E[:, None] * Z)       # (I + E Z)^-1
            Gm = np.diag(s / den) - (Z @ IEZ) / np.outer(den, den)
            Gm = 0.5 * (Gm + Gm.T)
            gm = GO[i] + co * (z - ZO[i])
            zm = z + Gm @ gm
            u = _solve(zm, Gm, y, iters)
            p = _soft(u)
            r = p - eK[y]
            rho = gm - r
            # W <- W + Sigma^- B rho, Sigma^- B rho = [vm_a rho_a - Pm_a m]_a, m = (S^-)^-1 Vm' rho, Vm = V / den
            Vm = V / den[:, None]
            m = Y @ (IEZ @ (rho / den))                    # (S^-)^-1 V' diag(1/den) rho = Y (I + E Z)^-1 diag(1/den) rho
            Pm = P @ m + (E * (V @ m))[:, None] * V        # P_a^- m
            W += Vm * rho[:, None] - Pm
            cn = gam * p * (1.0 - p)
            alpha = E - cn / (den * den * (1.0 + cn * s / den))
            P += alpha[:, None, None] * (V[:, :, None] * V[:, None, :])
            A = np.linalg.inv(eK + alpha[:, None] * Z)      # S_new = S + V' diag(alpha) V: S_new^-1 = S^-1 - Y (I + diag(alpha) Z)^-1 diag(alpha) Y'
            Si -= Y @ (A @ (alpha[:, None] * Y.T))
            CO[i], ZO[i], GO[i], seen[i] = cn, u, r, True
            if rec(W):
                return
