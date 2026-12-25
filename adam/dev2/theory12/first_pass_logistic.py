"""Note T10, part (c), with the true loss: first pass of a table method on logistic regression (two classes), start W = 0.

Data: n rows, d Gaussian features, labels drawn from a logistic model of norm rho, ridge 1/n. The table keeps for each row read its logit, its
residual and a curvature weight (exact, or kept with probability p and divided by p); it predicts residual + weight x (change of the logit).
  (i)  rows not read = the new batch (weight u/(n b)), step min(1, c/(t + 2 d/b));
  (ii) rows not read = all the rows read (table scaled by n/N), constant step eta.
Both: metric = kept curvature brought to n rows, averaged with a prior worth d rows, ridge at least 30/N; a step changes the logits by at most 1
(root mean square).  `again`: at each update the b/4 rows read whose logits have moved most (times the root of their curvature) are read again; their move is known
here for free. `by largest error`: the rows chosen are those with the largest error of the table, which favours the rows whose weight was kept.
Columns: relative gap (F - F*)/(F(0) - F*) by fraction s of the rows read; `bound` = (T/2)(1/N - 1/n) relative, T = tr((H+lam)^-1 G) at the minimizer;
`minimizer` = the minimizer of the first N rows, computed by Newton's method.
Usage: python3 first_pass_logistic.py [rho]        (default 2; under two minutes on one core)
"""
import sys
import numpy as np


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def objective(X, y, w, lam):
    z = X @ w
    return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * w @ w)


def newton(X, y, lam, w=None):
    n, d = X.shape
    w = np.zeros(d) if w is None else w.copy()
    for _ in range(60):
        p = sigmoid(X @ w)
        g = X.T @ (p - y) / n + lam * w
        H = (X * (p * (1 - p))[:, None]).T @ X / n + lam * np.eye(d)
        step = np.linalg.solve(H, g)
        dec = g @ step
        if dec < 1e-26:
            break
        t, F = 1.0, objective(X, y, w, lam)
        while objective(X, y, w - t * step, lam) > F - 0.25 * t * dec and t > 1e-10:
            t *= 0.5
        w = w - t * step
    return w


def first_pass(X, y, lam, b, mode, rng, c=10.0, eta=1.0, p=1.0, full_first=0, again=False, cap=1.0, biased=False):
    n, d = X.shape
    T = n // b
    w = np.zeros(d)
    z_tab, r_tab, U, c_tab = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    J, H = np.zeros(d), np.zeros((d, d))
    seen, reads, out = 0, 0, []
    for t in range(T):
        new = np.arange(t * b, (t + 1) * b)
        old = np.zeros(0, dtype=np.int64)
        if again and seen:
            moved = np.abs(X[:seen] @ w - z_tab[:seen]) * np.sqrt(c_tab[:seen])       # does not look at the kept weight (see `biased`)
            if biased:
                moved = np.abs(X[:seen] @ w - z_tab[:seen]) * np.abs(U[:seen] - c_tab[:seen])   # the rows with the largest error of the table
            old = np.argsort(-moved)[:b // 4]
        idx = np.concatenate([new, old])
        Xb = X[idx]
        z = Xb @ w
        pr = sigmoid(z)
        r = pr - y[idx]
        e = r - r_tab[idx] - U[idx] * (z - z_tab[idx])                           # what the table did not predict (new rows: all of r)
        u = n - seen
        A, Bc = Xb[:b].T @ e[:b], Xb[b:].T @ e[b:]
        G = J + H @ w
        if mode == "i":
            g = G + (u / (n * b)) * A + Bc / n + lam * w
        else:
            g = (n / (seen + b)) * (G + (A + Bc) / n) + lam * w
        # the table: the rows read now are exact at w; their curvature weight is kept, or thinned
        keep = np.ones(len(idx)) if seen + b <= full_first else (rng.random(len(idx)) < p) / p
        Unew = pr * (1 - pr) * keep
        J += Xb.T @ (e - (Unew - U[idx]) * z) / n                                # so that J + H w is the kept prediction at w
        H += (Xb * (Unew - U[idx])[:, None]).T @ Xb / n
        r_tab[idx], z_tab[idx], U[idx], c_tab[idx] = r, z, Unew, pr * (1 - pr)
        seen += b
        reads += len(idx)
        wgt = d / (d + seen)
        M = (n / seen) * H
        M = (1 - wgt) * M + wgt * np.trace(M) / d * np.eye(d) + max(lam, 30.0 / seen) * np.eye(d)
        step = np.linalg.solve(M, g)
        e_t = min(1.0, c / (t + 1 + 2.0 * d / b)) if mode == "i" else eta
        length = e_t * np.sqrt(step @ step)                                      # root mean square change of the logits (features of variance 1)
        if length > cap:
            e_t *= cap / length
        w = w - e_t * step
        out.append((reads / n, w.copy()))
    return out


def main(rho):
    n, d, b, reps = 20000, 20, 128, 10
    lam = 1.0 / n
    fr = (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
    cases = [("(i) c=10, exact curvature", dict(mode="i", c=10.0)),
             ("(i) c=10, p=1/4", dict(mode="i", c=10.0, p=0.25)),
             ("(i) c=2, exact curvature", dict(mode="i", c=2.0)),
             ("(i) c=2, p=1/4", dict(mode="i", c=2.0, p=0.25)),
             ("(ii) eta=1, exact curvature", dict(mode="ii", eta=1.0)),
             ("(ii) eta=0.5, exact curvature", dict(mode="ii", eta=0.5)),
             ("(ii) eta=1, p=1/4", dict(mode="ii", eta=1.0, p=0.25)),
             ("(ii) eta=1, p=1/4, first 10 d rows paid", dict(mode="ii", eta=1.0, p=0.25, full_first=10 * d)),
             ("(ii) eta=1, exact curvature, again", dict(mode="ii", eta=1.0, again=True)),
             ("(ii) eta=1, p=1/4, again", dict(mode="ii", eta=1.0, p=0.25, again=True)),
             ("(ii) eta=1, p=1/4, 10 d paid, again", dict(mode="ii", eta=1.0, p=0.25, full_first=10 * d, again=True)),
             ("(ii) eta=1, p=1/4, again by largest error", dict(mode="ii", eta=1.0, p=0.25, again=True, biased=True)),
             ("(i) c=10, p=1/4, again", dict(mode="i", c=10.0, p=0.25, again=True)),
             ("(i) c=2, p=1/4, again", dict(mode="i", c=2.0, p=0.25, again=True))]
    acc = {name: np.zeros(len(fr)) for name, _ in cases}
    rd = {name: np.zeros(len(fr)) for name, _ in cases}
    bound, mini, Ts = np.zeros(len(fr)), np.zeros(len(fr)), []
    for rep in range(reps):
        rng = np.random.default_rng(500 + rep)
        X = rng.standard_normal((n, d))
        w0 = rng.standard_normal(d)
        w0 *= rho / np.linalg.norm(w0)
        y = (rng.random(n) < sigmoid(X @ w0)).astype(float)
        ws = newton(X, y, lam)
        Fs, F0 = objective(X, y, ws, lam), np.log(2.0)
        ps = sigmoid(X @ ws)
        Hs = (X * (ps * (1 - ps))[:, None]).T @ X / n + lam * np.eye(d)
        Gs = (X * ((ps - y) ** 2)[:, None]).T @ X / n
        Tc = float(np.trace(np.linalg.solve(Hs, Gs)))
        Ts.append(Tc)
        for k, f in enumerate(fr):
            N = int(round(f * n))
            bound[k] += 0.5 * Tc * (1.0 / N - 1.0 / n) / (F0 - Fs) / reps
            mini[k] += (objective(X, y, newton(X[:N], y[:N], lam), lam) - Fs) / (F0 - Fs) / reps
        for name, kw in cases:
            path = first_pass(X, y, lam, b, rng=np.random.default_rng(900 + rep), **kw)
            T = len(path)
            for k, f in enumerate(fr):
                j = min(T - 1, max(0, int(round(f * T)) - 1))
                acc[name][k] += (objective(X, y, path[j][1], lam) - Fs) / (F0 - Fs) / reps
                rd[name][k] += path[j][0] / reps
    print("Logistic regression, n = %d, d = %d, b = %d, norm of the model %g, ridge 1/n, start W = 0, mean over %d data sets." % (n, d, b, rho, reps))
    print("T = %.1f (d = %d); F(0) - F* = %.3f on the last data set. Relative gap by fraction of NEW rows read:" % (np.mean(Ts), d, F0 - Fs))
    print("%-42s" % "s" + "".join("%10.3f" % f for f in fr))
    print("%-42s" % "bound (T/2)(1/N - 1/n)" + "".join("%10.2e" % v for v in bound))
    print("%-42s" % "minimizer of the rows read" + "".join("%10.2e" % v for v in mini))
    for name, _ in cases:
        print("%-42s" % name + "".join("%10.2e" % v for v in acc[name]))
    print("rows read in all, as a fraction of n, at the end of the pass (rows read again included):")
    for name, _ in cases:
        if "again" in name:
            print("   %-40s %.3f" % (name, rd[name][-1]))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
