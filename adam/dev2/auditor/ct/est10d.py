"""Point 2: the estimator, the table, V and the step, recomputed naively (loops over rows, no function of the engine) at every update."""
from common import *
import _ct_adam10 as eng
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


def dense(n, d, K, b, passes, kind, seed=0, given=None, lam=None):
    prob = synth(n, d, K, seed, kind, b=b, lam=lam); X, y = prob._X, prob._y
    f = eng.DenseTable(prob, 3, type("R", (), {"note_memory": lambda s, x: None})(), given)
    W = np.zeros((prob.K, d)); K = prob.K; m = np.zeros_like(W); V = None; seen_pass = set(); worst = {}
    kind_of = {"new": 0, "extra": 0, "extra_unvisited": 0, "extra_never": 0}
    orig = f.rows; box = {}
    def rows():
        if f.pos >= n: seen_pass.clear()
        while True:
            r = orig(); break
        box["r"] = r; return r
    f.rows = rows
    Vn = None; t = 0; short = 0; sizes = []
    def up(k, v): worst[k] = max(worst.get(k, 0.0), v)
    while prob.grads < passes * n:
        R, l, U = f.T.R.copy(), f.T.l.copy(), f.T.U.copy(); never = ~f.T.seen.copy()
        pos0 = f.pos
        g = f.gradient(W); new, extra = box["r"]; t += 1
        if f.pos < pos0 or (pos0 >= n): seen_pass.clear()
        ex = set(map(int, extra)); assert not (ex & set(map(int, new))); assert not (seen_pass & set(map(int, new)))
        kind_of["new"] += len(new); kind_of["extra"] += len(extra)
        kind_of["extra_unvisited"] += len(ex - seen_pass); kind_of["extra_never"] += int(never[extra].sum()) if len(extra) else 0
        u = n - len(seen_pass | ex); seen_pass |= ex | set(map(int, new)); sizes.append(len(new) + len(extra))
        assert f.left == n - len(seen_pass), (f.left, n - len(seen_pass))
        gn, G, HW, h = naive_dense(X, y, R, l, U, prob.lam, W, new, extra, u, f.theta)
        up("g", rel(g, gn)); up("g abs", float(np.abs(g - gn).max()))
        # the momentum, V and the step
        m = f.beta1 * m + (1 - f.beta1) * g; mh = m / (1 - f.beta1 ** t)
        first = f.first; Vold = None if V is None else V.copy(); nr = f.next_refresh
        V = f.second_moment(V, g); s = f.step(mh, V); ref = f.next_refresh != nr
        if not first:
            if ref: up("V recurrence after the first pass", rel(V, 0.5 * Vold + 0.5 * f.T.H))
            M = V + prob.lam * np.eye(f.D) if Vn is None or ref else Vn
            Vn = M
            full = f.lr * (f.T.Q @ np.linalg.solve(M, (f.T.Q.T @ mh).ravel()).reshape(K - 1, d))
            c = float((s * full).sum() / (full * full).sum()); up("step direction", rel(s, c * full))
            if c < 1 - 1e-9: short += 1
            up("step longer than eta", c - 1)
        W = W - s
    e = table_errors(f.T, X, prob.K)
    print(f"DENSE n={n} d={d} K={prob.K} b={b} {kind}: {t} updates, {prob.grads / n:.2f} passes, rows per update {min(sizes)}..{max(sizes)}; rows {kind_of}; n_long {f.n_long}; shortened after pass 1: {short}")
    print("   largest relative difference over the run:", {k: f"{v:.1e}" for k, v in worst.items()})
    print("   table at the end against its own rows:", {k: f"{v:.1e}" for k, v in e.items()}, "| |grad F| at the end", f"{np.linalg.norm(prob.value_and_grad(W)[1]):.1e}", flush=True)


def diagonal(n, d, K, b, passes, sparse, seed=0):
    prob = synth(n, d, K, seed, "heavy", b=b, sparse=sparse); y = prob._y; K = prob.K
    X = prob._X.toarray() if sparse else prob._X
    f = eng.DiagonalTable(prob, 3, type("R", (), {"note_memory": lambda s, x: None})())
    lr0 = f.lr; W = np.zeros((K, d)); m = np.zeros_like(W); V = np.zeros_like(W); t = 0; worst = {}; orig = f.rows; box = {}
    def up(k, v): worst[k] = max(worst.get(k, 0.0), v)
    f.rows = lambda: box.setdefault("r", None) or box.__setitem__("r", orig()) or box["r"]
    negative = outside = tot = 0; rounds = []; visited = 0; size_round = n
    while prob.grads < passes * n:
        box.clear(); R0, G0, pbar = f.R.copy(), f.G.copy(), f.pbar; pos0, L0 = f.pos, len(f.order)
        g = f.gradient(W); t += 1; idx, weight = box["r"]
        if pos0 >= L0: rounds.append(len(f.order)); visited = 0
        L = len(f.order); u = L - visited; visited += len(idx)
        gn = R0.T @ X / n + prob.lam * W; q = np.zeros((len(idx), K))
        for j, i in enumerate(idx):
            p = soft(W @ X[i]); r = p.copy(); r[y[i]] -= 1
            rho = lr0 * (u / n / len(idx)) * pbar * float(X[i] @ X[i])
            q[j] = R0[i] + np.linalg.solve(np.eye(K) + rho * (np.diag(p) - np.outer(p, p)), r - R0[i])
            gn = gn + (u / n) / len(idx) * np.outer(q[j] - R0[i], X[i])
        up("g", rel(g, gn)); up("q", rel(f.R[idx], q))
        P = f.R[idx].copy(); P[np.arange(len(idx)), y[idx]] += 1; outside += int(((P < -1e-12) | (P > 1 + 1e-12)).any(1).sum()); tot += len(idx)
        m = f.beta1 * m + (1 - f.beta1) * g; V = f.second_moment(V, g); s = f.step(m / (1 - f.beta1 ** t), V); W = W - s
    P = f.R.copy(); P[np.arange(n), y] += 1; S = (P * (1 - P)).T @ (X * X) / n
    print(f"DIAGONAL n={n} d={d} K={K} b={b} sparse={sparse}: {t} updates, {prob.grads / n:.2f} passes; rows per round / n after the first: {[round(r / n, 2) for r in rounds]}")
    print("   largest relative difference:", {k: f"{v:.1e}" for k, v in worst.items()}, "| at the end: G", f"{rel(f.G, f.R.T @ X / n):.1e}", "S", f"{rel(f.S, S):.1e}", "tr", f"{abs(f.tr / S.sum() - 1):.1e}",
          f"| stored values outside the simplex: {outside} of {tot} | |grad F| {np.linalg.norm(prob.value_and_grad(W)[1]):.1e}", flush=True)


if __name__ == "__main__":
    dense(300, 4, 2, 32, 20, "gauss")
    dense(300, 4, 3, 32, 20, "gauss", 1)
    dense(400, 3, 5, 32, 20, "heavy", 2)
    dense(260, 6, 2, 16, 20, "binary", 3)
    dense(300, 3, 3, 32, 8, "heavy", 4, {"pay": 0.0})
    diagonal(300, 8, 2, 32, 20, False)
    diagonal(300, 12, 4, 32, 20, True, 1)
