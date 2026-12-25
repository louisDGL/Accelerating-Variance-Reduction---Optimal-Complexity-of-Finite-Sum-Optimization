"""Two identities used in paper/adam/notes/v3_prior_art_final.md, checked on a random softmax problem (K = 3, d = 4, n = 60, batches of 5).

Table of the engine: J_i + U_i[l_i(W)] predicts the residual of row i; every curvature is paid at once, no first moment.
(A) after the first pass, weight 1/n per row and step 1: the update is the minimizer of the mean of the second-order models of all rows (NIM with batches);
(B) first pass, rows not read represented by the rows read (means divided by N, not by n) and step 1: the update is the minimizer of the mean of the models of the rows read
    (first cycle of the incremental Newton method, Eq. (2.6) of Gurbuzbalaban, Ozdaglar, Parrilo, plus the ridge);
(B') the same as (B) with means divided by n: this is the first pass of NIM started empty; it equals (B) with the ridge multiplied by n/N;
(C) the tracked prediction G - eta (H + lam) N + innovations is the prediction computed from the table."""
import numpy as np

rng = np.random.default_rng(0)
n, K, d, b, LAM = 60, 3, 4, 5, 0.05
X, y = rng.normal(size=(n, d)), rng.integers(0, K, n)
a, c = np.triu_indices(K, 1)
E = np.zeros((len(a), K)); E[np.arange(len(a)), a], E[np.arange(len(a)), c] = 1, -1
prob = lambda W, i: (lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum())(W @ X[i])
hess = lambda p, i: np.kron(np.diag(p) - np.outer(p, p), np.outer(X[i], X[i]))


def run(first_only, ridge_times=lambda N: 1.0):
    W, J, U = np.zeros((K, d)), np.zeros((n, K)), np.zeros((n, len(a)))
    at, seen, G = {}, np.zeros(n, bool), None
    worst, path = {"model": 0.0, "tracked": 0.0}, []
    for t in range(n // b if first_only else 3 * n // b):
        idx = np.arange(t * b, (t + 1) * b) % n
        for i in idx:                                               # the row is visited: residual, then its curvature (complete payment)
            p = prob(W, i); l = np.log(p)
            e = p - np.eye(K)[y[i]] - J[i] - ((l @ E.T) * U[i]) @ E  # innovation
            J[i] += e
            new = p[a] * p[c]
            J[i] -= ((l @ E.T) * (new - U[i])) @ E                  # the prediction at the visit does not change
            U[i], at[i], seen[i] = new, W.copy(), True
            if G is not None:
                G = G + np.outer(e, X[i]) / n
        N = seen.sum() if first_only else n                          # (B): divided by the rows seen
        lam = LAM * ridge_times(N)
        logits = X @ W.T
        g = (J + ((logits @ E.T) * U) @ E).T @ X / N + lam * W
        H = sum(np.kron(np.einsum("q,qa,qc->ac", U[i], E, E), np.outer(X[i], X[i])) for i in range(n)) / N
        full = seen.all() and not first_only
        # (C) between two payments only: here the payment is at once, so the change of H acts on old entries only through the visited rows, where it is compensated
        if full and G is not None:
            worst["tracked"] = max(worst["tracked"], np.abs(G - g).max())
        step = np.linalg.solve(H + lam * np.eye(K * d), g.ravel()).reshape(K, d)
        # minimizer of the mean of the second-order models of the rows seen, each expanded at its last visit
        A, r = lam * np.eye(K * d), np.zeros(K * d)
        for i in np.flatnonzero(seen):
            p = prob(at[i], i); h = hess(p, i)
            A += h / N; r += (h @ at[i].ravel() - np.outer(p - np.eye(K)[y[i]], X[i]).ravel()) / N
        best = np.linalg.solve(A, r).reshape(K, d)
        if first_only or full:
            worst["model"] = max(worst["model"], np.abs(W - step - best).max())
        W = W - step
        path.append(W)
        G = g - (H + lam * np.eye(K * d)).dot(step.ravel()).reshape(K, d) if full else None
    return worst, path


def nim_first_pass():
    """Algorithm 1 of Rodomanov and Kropotov from H = u = g = 0, unit step, batches: x = (H + lam)^-1 (u - g), all means divided by n."""
    W, A, r, path = np.zeros((K, d)), np.zeros((K * d, K * d)), np.zeros(K * d), []
    for t in range(n // b):
        for i in range(t * b, (t + 1) * b):
            p = prob(W, i); h = hess(p, i)
            A += h / n; r += (h @ W.ravel() - np.outer(p - np.eye(K)[y[i]], X[i]).ravel()) / n
        W = np.linalg.solve(A + LAM * np.eye(K * d), r).reshape(K, d)
        path.append(W)
    return path


print("(A) and (C), later passes:", run(False)[0])
print("(B), first pass          :", run(True)[0])
nim, grown = nim_first_pass(), run(True, lambda N: n / N)[1]
print("(B'), largest difference :", max(np.abs(u - v).max() for u, v in zip(nim, grown)))
