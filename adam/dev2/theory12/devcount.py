"""Sampling count of the development sets (opened data only), for note T10, part (c).

For each (dataset, ridge):
  T    = tr((H + lam)^-1 G), H the curvature of the data term and G the covariance of the row gradients at the
         reference minimizer; Deff = tr((H + lam)^-1 H); D = (K - 1) d.
  The minimizer of a uniform random subsample of N rows (same ridge) should have the gap (T/2)(1/N - 1/n): measured
  for a few fractions N/n by a damped Newton method on the subsample (a few seeds).
Output: one JSON line per (dataset, ridge) in out/devcount.jsonl, next to this file.  Usage: python3 devcount.py [--workers 8]
"""
import argparse, json, os, sys, time
import numpy as np
import scipy.linalg

HERE = os.path.dirname(os.path.abspath(__file__))
# the benchmark code: adam/bench when this file is in adam/dev2/theory12 of the repository, ../adam/bench when it is in the work folder of a copy
BENCH = next(p for p in (os.path.join(os.path.dirname(os.path.dirname(HERE)), "bench"), os.path.join(os.path.dirname(HERE), "adam", "bench")) if os.path.isdir(p))
sys.path.insert(0, BENCH)
import core  # noqa: E402

DENSE_A = ["mushrooms", "phishing", "codrna", "ijcnn1", "shuttle", "seismic", "sensorless", "connect4", "w8a", "protein"]
FRACTIONS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.7)


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def blocks(X, A):
    """sum_i A_i (x) x_i x_i^T for symmetric K x K matrices A_i given as an array (n, K, K): a (K d, K d) matrix."""
    n, K = A.shape[0], A.shape[1]
    d = X.shape[1]
    M = np.zeros((K, d, K, d))
    for a in range(K):
        for c in range(a, K):
            G = (X * A[:, a, c][:, None]).T @ X
            M[a, :, c, :] = G
            if c != a:
                M[c, :, a, :] = G
    return M.reshape(K * d, K * d)


def curvature(X, P):
    A = -P[:, :, None] * P[:, None, :]
    i = np.arange(P.shape[1])
    A[:, i, i] += P
    return blocks(X, A) / len(X)


def objective(X, y, W, lam):
    Z = X @ W.T
    m = Z.max(1)
    lse = m + np.log(np.exp(Z - m[:, None]).sum(1))
    return float((lse - Z[np.arange(len(y)), y]).mean() + 0.5 * lam * (W * W).sum())


def newton(X, y, K, lam, tol=1e-13, most=60):
    """Minimizer of the mean loss of the rows (X, y) plus the ridge, by Newton's method with backtracking."""
    n, d = X.shape
    W = np.zeros((K, d))
    F = objective(X, y, W, lam)
    for it in range(most):
        P = softmax(X @ W.T)
        R = P.copy()
        R[np.arange(n), y] -= 1.0
        g = (R.T @ X) / n + lam * W
        H = curvature(X, P)
        H[np.diag_indices(K * d)] += lam
        try:
            step = scipy.linalg.cho_solve(scipy.linalg.cho_factor(H, lower=True), g.ravel()).reshape(K, d)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g.ravel(), rcond=None)[0].reshape(K, d)
        dec = float((g * step).sum())
        if dec <= tol:
            break
        t = 1.0
        while t > 1e-8:
            Fn = objective(X, y, W - t * step, lam)
            if Fn <= F - 0.25 * t * dec:
                break
            t *= 0.5
        W, F = W - t * step, Fn
    return W, it


def one(task):
    dataset, lam_name = task
    t0 = time.time()
    prob = core.load_problem(dataset, lam=lam_name)
    X, y, n, d, K, lam = prob._X, prob._y, prob.n, prob.d, prob.K, prob.lam
    with np.load(str(core.ref_path(dataset, lam_name, "scaled")).replace(".json", ".npz")) as z:
        Ws = z["W"]
    P = softmax(X @ Ws.T)
    R = P.copy()
    R[np.arange(n), y] -= 1.0
    H = curvature(X, P)
    gbar = (R.T @ X) / n
    G = blocks(X, R[:, :, None] * R[:, None, :]) / n - np.outer(gbar.ravel(), gbar.ravel())
    Hl = H.copy()
    Hl[np.diag_indices(K * d)] += lam
    c = scipy.linalg.cho_factor(Hl, lower=True)
    T = float(np.trace(scipy.linalg.cho_solve(c, G)))
    Deff = float(np.trace(scipy.linalg.cho_solve(c, H)))
    scale = prob.f0 - prob.fref
    out = {"dataset": dataset, "lam": lam_name, "n": n, "d": d, "K": K, "D": (K - 1) * d, "T": T, "Deff": Deff, "scale": scale,
           "fref": prob.fref, "grad_at_ref": float(np.abs(gbar + lam * Ws).max()), "sub": []}
    rng = np.random.default_rng(12345)
    cost = n * d * d * K * (K + 1) / 2.0                                # one curvature of all the rows
    seeds = 8 if cost < 3e9 else (4 if cost < 1.2e10 else 2)
    for f in FRACTIONS:
        N = int(round(f * n))
        if N < 2 * K:
            continue
        gaps, its = [], []
        for s in range(seeds):
            idx = np.sort(rng.choice(n, N, replace=False))
            W, it = newton(np.ascontiguousarray(X[idx]), y[idx], K, lam)
            gaps.append((prob.objective(W) - prob.fref) / scale)
            its.append(it)
        out["sub"].append({"f": f, "N": N, "gaps": gaps, "newton_iterations": its, "formula": 0.5 * T * (1.0 / N - 1.0 / n) / scale})
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    tasks = [(ds, lam) for ds in DENSE_A for lam in ("main", "ill")] + [("digits", "main")]
    if a.only:
        tasks = [t for t in tasks if t[0] in a.only.split(",")]
    workers = a.workers or len(os.sched_getaffinity(0))
    import multiprocessing as mp
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    dst = os.path.join(HERE, "out", "devcount.jsonl" if not a.only else "devcount_" + a.only.replace(",", "-") + ".jsonl")
    with mp.Pool(workers) as pool, open(dst, "w") as fh:
        for r in pool.imap_unordered(one, tasks):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r["dataset"], r["lam"], "n", r["n"], "D", r["D"], "T %.2f Deff %.2f" % (r["T"], r["Deff"]), "%.0f s" % r["seconds"], flush=True)
            for s in r["sub"]:
                print("   f %.2f  gap measured %s  formula %.3e" % (s["f"], " ".join("%.3e" % g for g in s["gaps"]), s["formula"]), flush=True)
