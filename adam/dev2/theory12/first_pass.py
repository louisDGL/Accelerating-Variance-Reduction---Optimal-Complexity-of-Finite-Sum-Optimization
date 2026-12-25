"""Note T10, part (c): the first pass. Two ways of representing the rows not read yet, and the bound for any method.

Model: n rows, D unknowns, least squares rows  f_i(w) = (a_i^T w - y_i)^2 / 2,  y_i = a_i^T w0 + noise of variance 1,
a_i Gaussian of covariance I (homogeneous rows).  F = mean of the f_i, minimizer w*.  Gap = F(w) - F(w*).
Unit of the gap in every table: D / (2 n), the gap of ... one row in n (so the bound reads 1/s - 1, s = N/n).

  (i)  rows not read are represented by the new batch, weight u/(n b); step c/t in the metric of the curvature;
  (ii) rows not read are represented by all the rows read so far (the table scaled by n/N); constant step eta.

Parts:  linear   exact second moments of the two recursions when the curvature of every block is the mean one
                 (additive noise only), against the closed form  c^2/((2c-1)s) - c + c^2 s/(2c+1)  and the bound 1/s - 1
        bayes    the identity  Var(w* | rows read) = (1/n)(H_S^-1 - H^-1)  by simulation
        rows     Monte Carlo with real rows: curvature noise, start far away, curvature kept by thinning at rate p
        remedies the same with the metric exact, the first rows paid in full, or a window of recent rows
Usage:  python3 first_pass.py linear | bayes | rows | remedies      (each under two minutes on one core)
"""
import sys
import numpy as np


def closed_form(c, s):
    return c * c / ((2 * c - 1) * s) - c + c * c * s / (2 * c + 1)


def linear(n, b, rule, theta=0.0, c=10.0, t0=0.0, eta=1.0):
    """Exact gap, in units of D/(2n), after each update, when every block has the mean curvature.
    x_(t+1) = (1 - eta_t) x_t + eta_t target_t, the target being a linear function of the block sums beta_j (variance b).
    theta = 0: representation (i); theta = 1: representation (ii)."""
    T = n // b
    a = np.zeros(T)                                  # coefficients of x on the beta_j
    out = np.zeros(T)
    for t in range(T):
        seen = (t + 1) * b
        tau = np.zeros(T)
        tau[:t + 1] = 1.0 / n + (n - seen) / n * theta / seen
        tau[t] += (n - seen) / n * (1.0 - theta) / b
        e = min(1.0, c / (t + 1 + t0)) if rule == "c/t" else eta
        if t == 0:
            e = 1.0                                   # the first step is a full one: the start is forgotten
        a = (1.0 - e) * a + e * tau
        out[t] = n * b * ((a - 1.0 / n) ** 2).sum()
    return out


def part_linear():
    n, b = 40000, 100
    T = n // b
    s = (np.arange(T) + 1) / T
    pick = [int(round(f * T)) - 1 for f in (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)]
    print("PART linear: n = %d, b = %d (%d updates). Gap in units of D/(2n), no curvature noise, first step full." % (n, b, T))
    print("%-34s" % "fraction of the rows read s" + "".join("%9.3f" % s[k] for k in pick))
    print("%-34s" % "bound for any method, 1/s - 1" + "".join("%9.3f" % (1 / s[k] - 1) for k in pick))
    rows = [("(ii) eta = 1", linear(n, b, "const", theta=1.0, eta=1.0)),
            ("(ii) eta = 0.5", linear(n, b, "const", theta=1.0, eta=0.5)),
            ("(ii) eta = 0.25", linear(n, b, "const", theta=1.0, eta=0.25)),
            ("(ii) eta = 0.1", linear(n, b, "const", theta=1.0, eta=0.1))]
    for c in (1.0, 2.0, 3.0, 5.0, 10.0):
        rows.append(("(i) step c/t, c = %g" % c, linear(n, b, "c/t", theta=0.0, c=c)))
        rows.append(("    closed form", closed_form(c, s)))
    rows.append(("(i) step min(1, 10/(t + 2D/b)), D=20", linear(n, b, "c/t", theta=0.0, c=10.0, t0=2 * 20 / b)))
    rows.append(("(i) eta = 1 (no averaging)", linear(n, b, "const", theta=0.0, eta=1.0)))
    for th in (0.5, 0.9):
        rows.append(("mix theta = %g, step 10/t" % th, linear(n, b, "c/t", theta=th, c=10.0)))
        rows.append(("mix theta = %g, eta = 1" % th, linear(n, b, "const", theta=th, eta=1.0)))
    for name, g in rows:
        print("%-34s" % name + "".join("%9.3f" % g[k] for k in pick))
    print()
    print("Rows needed for a gap G (units of D/(2n)): fraction s, bound 1/(1+G), (ii) the same, (i) c = 10 from the closed form")
    for G in (0.3, 1.0, 2.3, 7.4, 30.0, 100.0):
        c = 10.0
        A, B, C = c * c / (2 * c + 1), -(c + G), c * c / (2 * c - 1)
        si = (-B - np.sqrt(B * B - 4 * A * C)) / (2 * A)
        print("   G = %6.1f   bound and (ii): %.3f    (i), c = 10: %.3f    ratio %.2f" % (G, 1 / (1 + G), si, si * (1 + G)))


def part_bayes():
    rng = np.random.default_rng(1)
    n, D, N, draws = 400, 6, 60, 40000
    A = rng.standard_normal((n, D)) * np.linspace(0.5, 2.0, D)
    S, U = A[:N], A[N:]
    HS, H = S.T @ S / n, A.T @ A / n
    w0 = rng.standard_normal(D)
    yS = S @ w0 + rng.standard_normal(N)
    wS = np.linalg.solve(S.T @ S, S.T @ yS)                     # the minimizer over the rows read
    # posterior of w0 given the rows read (flat prior): N(wS, (S^T S)^-1); then the labels of the other rows
    L = np.linalg.cholesky(np.linalg.inv(S.T @ S))
    W0 = wS + rng.standard_normal((draws, D)) @ L.T
    YU = W0 @ U.T + rng.standard_normal((draws, n - N))
    Wstar = np.linalg.solve(A.T @ A, (S.T @ yS)[:, None] + U.T @ YU.T).T
    emp = np.cov(Wstar.T)
    th = (np.linalg.inv(HS) - np.linalg.inv(H)) / n
    print("PART bayes: n = %d, D = %d, N = %d rows read, unequal columns, %d draws of what was not read" % (n, D, N, draws))
    print("   mean of w* given the rows read, minus their minimizer (largest entry): %.2e (statistical error about %.1e)" %
          (np.abs(Wstar.mean(0) - wS).max(), np.sqrt(np.diag(th).max() / draws)))
    print("   covariance of w* given the rows read against (1/n)(H_S^-1 - H^-1): largest relative difference of an eigenvalue of the ratio: %.3f" %
          np.abs(np.linalg.eigvals(np.linalg.solve(th, emp)) - 1).max())
    print("   expected gap of the minimizer of the rows read: simulated %.5f, formula (tr(H H_S^-1) - D)/(2n) = %.5f, homogeneous value (D/2)(1/N - 1/n) = %.5f" %
          (0.5 * np.einsum("ki,ij,kj->k", Wstar - wS, H, Wstar - wS).mean(), (np.trace(H @ np.linalg.inv(HS)) - D) / (2 * n), 0.5 * D * (1 / N - 1 / n)))
    # any other function of the rows read does worse: here two shrunk versions and a shifted one
    for name, w in (("0.9 x minimizer", 0.9 * wS), ("minimizer + 0.05", wS + 0.05), ("ridge 5/N", np.linalg.solve(S.T @ S + 5 * np.eye(D), S.T @ yS))):
        print("   another estimate (%s): %.5f" % (name, 0.5 * np.einsum("ki,ij,kj->k", Wstar - w, H, Wstar - w).mean()))
    # Gaussian rows: the mean over the rows of (tr(H H_S^-1) - D)/(2n) is (D/2) (n - N) / (n (N - D - 1))
    vals = []
    for r in range(400):
        A = rng.standard_normal((n, D))
        vals.append((np.trace((A.T @ A) @ np.linalg.inv(A[:N].T @ A[:N])) - D) / (2 * n))
    print("   Gaussian rows, mean over 400 data sets of the bound: %.5f +- %.5f; (D/2)(n-N)/(n(N-D-1)) = %.5f; Jensen's value (D/2)(1/N-1/n) = %.5f" %
          (np.mean(vals), np.std(vals) / 20, 0.5 * D * (n - N) / (n * (N - D - 1)), 0.5 * D * (1 / N - 1 / n)))


def run_rows(n, D, b, mode, rng, c=10.0, eta=1.0, p=1.0, far=0.0, prior=True, metric="table", window=1.0, full_first=0):
    """One first pass on least squares rows. mode "i" or "ii". p: probability that the curvature of a row is kept (then divided by p);
    the rows read while at most `full_first` rows have been read are kept with probability 1. far: |w0|, the distance from the start W = 0
    to the truth. metric: "table" (the kept curvature, as in the engine) or "exact" (the true curvature of the rows read).
    window: in mode "ii" the rows not read are represented by the most recent share `window` of the rows read.
    Returns the gap after each update, in units of D/(2n)."""
    A = rng.standard_normal((n, D))
    w0 = rng.standard_normal(D)
    w0 *= far / np.linalg.norm(w0)
    y = A @ w0 + rng.standard_normal(n)
    Hfull = A.T @ A / n
    ws = np.linalg.solve(A.T @ A, A.T @ y)
    T = n // b
    W = np.zeros(D)
    # table, by block and summed: (1/n) sum a_i (r_i - U_i z_i) and (1/n) sum U_i a_i a_i^T; cH: the same with U_i = 1
    cJ, cH, cE = np.zeros((T + 1, D)), np.zeros((T + 1, D, D)), np.zeros((T + 1, D, D))
    gaps = np.zeros(T)
    for t in range(T):
        B = slice(t * b, (t + 1) * b)
        Ab = A[B]
        z = Ab @ W
        r = z - y[B]
        u = n - t * b
        seen = (t + 1) * b
        keep = np.ones(b) if seen <= full_first else (rng.random(b) < p) / p      # thinned curvature of the new rows
        if mode == "i":
            g = cJ[t] + cH[t] @ W + (u / (n * b)) * (Ab.T @ r)
        cJ[t + 1] = cJ[t] + Ab.T @ (r - keep * z) / n
        cH[t + 1] = cH[t] + (Ab * keep[:, None]).T @ Ab / n
        cE[t + 1] = cE[t] + Ab.T @ Ab / n
        j0 = min(t, int(np.floor((t + 1) * (1.0 - window))))                      # first block of the window
        m = (t + 1 - j0) * b
        if mode == "ii":
            g = cJ[t + 1] + cH[t + 1] @ W + ((n - seen) / m) * (cJ[t + 1] - cJ[j0] + (cH[t + 1] - cH[j0]) @ W)
        K = cH if metric == "table" else cE
        M = K[t + 1] + ((n - seen) / m) * (K[t + 1] - K[j0]) if mode == "ii" else K[t + 1] * (n / seen)
        if prior:                                                                 # a prior worth D rows (shape: identity)
            w = D / (D + seen)
            M = (1 - w) * M + w * np.trace(M) / D * np.eye(D)
        e = min(1.0, c / (t + 1 + 2.0 * D / b)) if mode == "i" else eta
        W = W - e * np.linalg.solve(M + 1e-12 * np.eye(D), g)
        gaps[t] = 0.5 * (W - ws) @ Hfull @ (W - ws) / (D / (2.0 * n))
    return gaps


def part_rows(which):
    n, D, b, reps = 20000, 20, 100, 60
    T = n // b
    s = (np.arange(T) + 1) / T
    pick = [int(round(f * T)) - 1 for f in (0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)]
    print("PART %s: least squares rows, n = %d, D = %d, b = %d, mean over %d data sets. Gap in units of D/(2n)." % (which, n, D, b, reps))
    print("p: share of the curvature kept (thinning). far: distance of the start to the truth (noise of a row: 1).")
    print("%-52s" % "fraction of the rows read s" + "".join("%9.3f" % s[k] for k in pick))
    print("%-52s" % "bound, Gaussian rows (n-N)/(N-D-1)" + "".join("%9.3f" % ((n - (k + 1) * b) / ((k + 1) * b - D - 1.0)) for k in pick))
    print("%-52s" % "bound, 1/s - 1" + "".join("%9.3f" % (1 / s[k] - 1) for k in pick))
    if which == "rows":
        cases = [("(ii) eta=1, curvature exact, no prior", dict(mode="ii", eta=1.0, prior=False)),
                 ("(ii) eta=1, curvature exact, prior", dict(mode="ii", eta=1.0)),
                 ("(ii) eta=1, far=10", dict(mode="ii", eta=1.0, far=10.0)),
                 ("(ii) eta=0.5, far=10", dict(mode="ii", eta=0.5, far=10.0)),
                 ("(ii) eta=1, p=1/2", dict(mode="ii", eta=1.0, p=0.5)),
                 ("(ii) eta=1, p=1/4", dict(mode="ii", eta=1.0, p=0.25)),
                 ("(ii) eta=1, p=1/4, far=10", dict(mode="ii", eta=1.0, p=0.25, far=10.0)),
                 ("(ii) eta=0.5, p=1/4, far=10", dict(mode="ii", eta=0.5, p=0.25, far=10.0)),
                 ("(i) c=10, curvature exact", dict(mode="i", c=10.0)),
                 ("    closed form, c=10", 10.0),
                 ("(i) c=10, far=10", dict(mode="i", c=10.0, far=10.0)),
                 ("(i) c=10, p=1/4", dict(mode="i", c=10.0, p=0.25)),
                 ("(i) c=10, p=1/4, far=10", dict(mode="i", c=10.0, p=0.25, far=10.0)),
                 ("(i) c=2, curvature exact", dict(mode="i", c=2.0)),
                 ("    closed form, c=2", 2.0),
                 ("(i) c=2, far=10", dict(mode="i", c=2.0, far=10.0)),
                 ("(i) c=1, far=10", dict(mode="i", c=1.0, far=10.0))]
    else:                                                                         # which error of the thinned table matters, and the remedies
        cases = [("(ii) eta=1, p=1/4, far=10, exact metric", dict(mode="ii", eta=1.0, p=0.25, far=10.0, metric="exact")),
                 ("(ii) eta=1, p=1/4, far=0, exact metric", dict(mode="ii", eta=1.0, p=0.25, metric="exact")),
                 ("(i) c=10, p=1/4, far=10, exact metric", dict(mode="i", c=10.0, p=0.25, far=10.0, metric="exact")),
                 ("(i) c=2, p=1/4, far=10, exact metric", dict(mode="i", c=2.0, p=0.25, far=10.0, metric="exact")),
                 ("(ii) eta=1, p=1/4, far=10, first 10 D rows paid", dict(mode="ii", eta=1.0, p=0.25, far=10.0, full_first=200)),
                 ("(ii) eta=1, p=1/4, far=10, first 50 D rows paid", dict(mode="ii", eta=1.0, p=0.25, far=10.0, full_first=1000)),
                 ("(i) c=10, p=1/4, far=10, first 10 D rows paid", dict(mode="i", c=10.0, p=0.25, far=10.0, full_first=200)),
                 ("(i) c=2, p=1/4, far=10, first 10 D rows paid", dict(mode="i", c=2.0, p=0.25, far=10.0, full_first=200)),
                 ("(ii) window 1/2, eta=1, curvature exact", dict(mode="ii", eta=1.0, window=0.5)),
                 ("    formula (1/s - 1)(2 - s)", "win"),
                 ("(ii) window 1/2, eta=1, p=1/4, far=10", dict(mode="ii", eta=1.0, window=0.5, p=0.25, far=10.0)),
                 ("(ii) window 1/2, eta=1, p=1/4, far=10, 10 D paid", dict(mode="ii", eta=1.0, window=0.5, p=0.25, far=10.0, full_first=200)),
                 ("(ii) window 1/4, eta=1, p=1/4, far=10, 10 D paid", dict(mode="ii", eta=1.0, window=0.25, p=0.25, far=10.0, full_first=200)),
                 ("(ii) window 1/2, eta=1, p=1, far=10", dict(mode="ii", eta=1.0, window=0.5, far=10.0))]
    for name, kw in cases:
        if not isinstance(kw, dict):
            vals = [(1 / s[k] - 1) * (2 - s[k]) if kw == "win" else closed_form(kw, s[k]) for k in pick]
            print("%-52s" % name + "".join("%9.3f" % v for v in vals))
            continue
        acc = np.zeros(T)
        for rep in range(reps):
            acc += run_rows(n, D, b, rng=np.random.default_rng(1000 + rep), **kw)
        print("%-52s" % name + "".join("%9.3f" % (acc[k] / reps) for k in pick), flush=True)


if __name__ == "__main__":
    {"linear": part_linear, "bayes": part_bayes, "rows": lambda: part_rows("rows"), "remedies": lambda: part_rows("remedies")}[sys.argv[1]]()
