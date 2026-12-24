"""Point 2: the estimator, the table, V and the step, recomputed naively (loops over rows, no function of the engine) at every update."""
from common import *
np.seterr(all="ignore")


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / max(np.linalg.norm(np.asarray(b)), 1e-300))


def soft(z):
    e = np.exp(z - z.max()); return e / e.sum()


def naive_dense(X, y, R, l, U, lam, W, new, extra, u, theta):
    """The formula of the docstring. C_i built from the weights U as sum over pairs of U (e_a-e_c)(e_a-e_c)^T."""
    n, d = X.shape; K = W.shape[0]; pairs = [(a, c) for a in range(K) for c in range(a + 1, K)]
    G = np.zeros((K, d)); HW = np.zeros((K, d)); h = np.zeros((K, d))
    def C(i):
        M = np.zeros((K, K))
        for j, (a, c) in enumerate(pairs):
            e = np.zeros(K); e[a], e[c] = 1, -1
            M += U[i, j] * np.outer(e, e)
        return M
    for i in range(n):
        Ci = C(i); x = X[i]
        G += np.outer(R[i], x) / n; HW += np.outer(Ci @ (W @ x), x) / n; h += np.outer(Ci @ l[i], x) / n
    def corr(i):
        p = soft(W @ X[i]); r = p.copy(); r[y[i]] -= 1
        return np.outer(r - R[i] - theta * (C(i) @ (np.log(p) - l[i])), X[i])
    g = G + lam * W + theta * (HW - h)
    if len(new):
        g = g + (u / n) * sum(corr(i) for i in new) / len(new)
    for i in extra:
        g = g + corr(i) / n
    return g, G, HW, h


def table_errors(T, X, K):
    n, d = X.shape; pairs = [(a, c) for a in range(K) for c in range(a + 1, K)]
    G = T.R.T @ X / n; Hf = np.zeros((K * d, K * d)); h = np.zeros((K, d))
    for i in range(n):
        Ci = np.zeros((K, K))
        for j, (a, c) in enumerate(pairs):
            Ci[a, a] += T.U[i, j]; Ci[c, c] += T.U[i, j]; Ci[a, c] -= T.U[i, j]; Ci[c, a] -= T.U[i, j]
        Hf += np.kron(Ci, np.outer(X[i], X[i])) / n; h += np.outer(Ci @ T.l[i], X[i]) / n
    QQ = np.kron(T.Q, np.eye(d))
    P = np.exp(T.l) * T.seen[:, None]
    k = np.where(T.seen, 1 - (np.exp(T.l) ** 2).sum(1), 1 - 1 / K)
    return {"G": rel(T.G, G), "H": rel(QQ @ T.H @ QQ.T, Hf), "h": rel(T.h, h), "psum": rel(T.psum, P.sum(0)),
            "weight_sum": abs(T.weight_sum / ((X ** 2).sum(1) * 0.5 * k / (K - 1)).sum() - 1),
            "U vs p_a p_c (max abs)": float(np.abs(T.U - np.exp(T.l)[:, T.a] * np.exp(T.l)[:, T.c])[T.seen].max()), "U min": float(T.U.min())}


import _ct_adam10 as v4
def wide(n, d, K, b, passes, kind, seed=0, lam=None):
    """WideTable: g with the own-row step solved row by row; the table; the step against the exact solution of V x + lam x = m."""
    prob = synth(n, d, K, seed, kind, b=b, lam=lam); X, y = prob._X, prob._y; K = prob.K
    f = v4.WideTable(prob, 3, type("R", (), {"note_memory": lambda s, x: None})()); T = f.T; pairs = list(zip(T.a, T.c))
    W = np.zeros((K, d)); m = np.zeros_like(W); V = None; worst = {}; box = {}; orig = f.rows; visited = set(); t = 0; cgr = []; diff = []
    def rows():
        if f.pos >= n: visited.clear()
        box["r"] = orig(); return box["r"]
    f.rows = rows
    def up(k, v): worst[k] = max(worst.get(k, 0.0), float(v))
    def C(u):
        M = np.zeros((K, K))
        for j, (a, c) in enumerate(pairs):
            e = np.zeros(K); e[a], e[c] = 1, -1; M += u[j] * np.outer(e, e)
        return M
    while prob.grads < passes * n:
        R, l, U, eta, pbar, first = T.R.copy(), T.l.copy(), T.U.copy(), f.eta, f.pbar, f.first; pos0 = f.pos
        g = f.gradient(W); new, extra = box["r"]; t += 1
        u = n - len(visited | set(map(int, extra))); visited |= set(map(int, extra)) | set(map(int, new)); th = f.theta
        gn = R.T @ X / n + prob.lam * W
        for i in range(n):
            if U[i].any(): gn = gn + th * np.outer(C(U[i]) @ (W @ X[i] - l[i]), X[i]) / n
        for i, w in [(i, u / n / len(new)) for i in new] + [(i, 1 / n) for i in extra]:
            p = soft(W @ X[i]); lp = np.log(p); Y = np.eye(K)[y[i]]
            if pbar > 0:
                rho = eta * pbar * w * (X[i] @ X[i]); q0 = p - Y - R[i] - th * (C(U[i]) @ (lp - l[i]))
                up_ = np.maximum(np.array([p[a] * p[c] for a, c in pairs]) - th * U[i], 0); z = lp - rho * np.linalg.solve(np.eye(K) + rho * C(up_), q0); p = soft(z); lp = np.log(p)
            up("stored l", np.abs(T.l[i] - lp).max()); up("stored R", np.abs(T.R[i] - (p - Y)).max())
            gn = gn + w * np.outer(p - Y - R[i] - th * (C(U[i]) @ (lp - l[i])), X[i])
        up("g abs", np.abs(g - gn).max())
        m = f.beta1 * m + (1 - f.beta1) * g; mh = m / (1 - f.beta1 ** t); V = f.second_moment(V, g); s = f.step(mh, V)
        if not first:
            Vf = sum(np.kron(np.outer(T.E[j], T.E[j]), V[j].astype(float)) for j in range(len(pairs))) + prob.lam * np.eye(K * d); ex = np.linalg.solve(Vf, (mh - mh.mean(0)).ravel()).reshape(K, d)
            cgr.append(rel(f.x, ex))
        W = W - s
    G = T.R.T @ X / n; h = sum(np.outer(C(T.U[i]) @ T.l[i], X[i]) for i in range(n)) / n; Hl = np.array([(X * T.U[:, [j]]).T @ X / n for j in range(len(pairs))])
    print(f"WIDE n={n} d={d} K={K} b={b} {kind}: {t} updates, {prob.grads / n:.1f} passes, matrix {prob.matrix:.2f}; largest absolute differences {({k: '%.1e' % v for k, v in worst.items()})}; at the end G {rel(T.G, G):.1e} h {rel(T.h, h):.1e} H {rel(T.H, Hl):.1e}; "
          f"x after 3 CG steps against the exact solution: median {np.median(cgr):.1e} worst {max(cgr):.1e}; |grad F| {np.linalg.norm(prob.value_and_grad(W)[1]):.1e}", flush=True)


if __name__ == "__main__":
    wide(300, 12, 2, 32, 12, "gauss"); wide(300, 10, 3, 32, 12, "heavy", 1); wide(400, 8, 5, 32, 10, "heavy", 2)
