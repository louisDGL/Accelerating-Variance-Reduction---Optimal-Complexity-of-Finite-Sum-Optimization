#!/usr/bin/env python3
"""proto_free (Adam study, designer 'free'; note paper/adam/notes/design_free.md).

Design kept: CS-SAGA and CS-SAGA-Muon ("IS-cov-SAGA" and "IS-SAGA-Muon" below): a SAGA table whose entries are sampled
with probability q_i = (1 - alpha) a_i / sum(a) + alpha / n, a_i = (feature-norm factor) x (1 - ||p_i||^2), where p_i is
the softmax output stored in the table (its trace curvature), the law recomputed 20 times per pass, the estimator
weighted by 1/(n q_i) of the law actually sampled (unbiased); stepped in the covariance metric (CS-SAGA, constant step)
or by the paper's polar step on a geometric cooldown (CS-SAGA-Muon). Baselines: SAGA, the SAGA-Muon recipe,
covariance-metric SAGA, SAGA on standardized features, covariance-whitened Adam(0.9, 0.99) (the best table method of N3),
IS-SAGA (curvature sampling, Euclidean step). Failed design kept for the record ("XSAG", `screen`): a SAG table whose
stale entries are extrapolated in logit space with the table-averaged softmax curvature,
est(W) = mean_g + Sbar (W A - mean_z) + lam W, A = X^T X / n, mean_z = (1/n) sum_i z_i x_i^T of the stored logits.

Problem: ridge softmax regression F(W) = (1/n) sum_i CE(W x_i, y_i) + (lam/2)||W||_F^2, W in R^{K x d}, W_0 = 0. Methods
equivariant under W -> W V run in the eigenbasis of A (X~ = X V), where the covariance metric is a column scaling;
standardized features and whitened Adam run in pixel coordinates. Batches, counting of passes (the full gradient that
fills the table is the first pass), targets and the MNIST reference follow adam/experiments/n3_mnist.py (functions
copied, nothing imported). Instances soft-cond / soft-axis: generator of muon/lab/problems.make_softmax (copied).
covtype: LIBSVM covtype.binary, downloaded once and parsed into an npz (arrays X, y) outside the repository, path in the
environment variable PROTO_FREE_COVTYPE; a fixed subsample of 50,000 rows.

Reproduction (repository root; MNIST and digits / soft-* through python3 adam/tools/cluster.py submit -c 16 -t 30):
  python3 adam/experiments/proto_free.py bench --problem mnist --methods IS-cov-SAGA,cov-SAGA,SAGA-Muon,SAGA --part A.json
  python3 adam/experiments/proto_free.py bench --problem mnist --methods cov-Adam,std-SAGA,IS-SAGA --part B.json
  python3 adam/experiments/proto_free.py bench --problem mnist --methods IS-SAGA-Muon,IS-cov-SAGA --alpha-sens --part D.json
  python3 adam/experiments/proto_free.py screen --problem mnist --part S.json          # exploratory screen (XSAG etc.)
  python3 adam/experiments/proto_free.py bench --problem P --methods SAGA,SAGA-Muon,cov-SAGA,std-SAGA,cov-Adam,\
          IS-cov-SAGA,IS-SAGA,IS-SAGA-Muon --alpha-sens --part P.json                  # P = soft-cond, soft-axis, digits
  python3 adam/experiments/proto_free.py bench --problem covtype --methods SAGA,SAGA-Muon,cov-SAGA,std-SAGA,cov-Adam,\
          IS-cov-SAGA,IS-SAGA-Muon --alpha-sens --workers 2 --part C.json            # local (data outside the repo)
  python3 adam/experiments/proto_free.py stats --problem P --part T_P.json             # curvature spread
  python3 adam/experiments/proto_free.py merge A.json B.json D.json S.json T_mnist.json soft*.json digits.json ...
  python3 adam/experiments/proto_free.py timing --problem mnist --part TIME.json        # needs the merged file
  python3 adam/experiments/proto_free.py merge TIME.json; python3 adam/experiments/proto_free.py report
  python3 adam/experiments/proto_free.py quick --problem mnist --method IS-SAGA-Muon --lr 0.2 --q 0.65 --passes 20
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MNIST = ROOT / "_scratch" / "neurips_review" / "repro" / "data" / "mnist.npz"
OUT = ROOT / "adam" / "results" / "proto_free.json"
FREF_MNIST = 0.26721768066989693          # N3's L-BFGS-B reference (paper: 0.2672176806699085, difference -1.2e-14)
P = {}                                    # the problem, shared with forked workers


# ------------------------------------------------------------------ problems
def softmax_rows(Z):
    E = Z - Z.max(axis=1, keepdims=True)
    np.exp(E, out=E)
    E /= E.sum(axis=1, keepdims=True)
    return E


def make_features(n, d, alpha, rng, rotate):
    """Copy of muon/lab/problems.make_features (spectrum 'power', R = 1)."""
    ev = np.arange(1, d + 1, dtype=np.float64) ** (-float(alpha))
    G = rng.standard_normal((n, d))
    X = G * np.sqrt(ev)[None, :]
    if rotate:
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        X = X @ Q.T
    X *= 1.0 / np.sqrt(np.einsum("ij,ij->i", X, X).max())
    return X


def make_softmax(n, d, K, kappa, alpha, seed, rotate, snr=2.0):
    """Copy of muon/lab/problems.make_softmax (same draws, same lam convention)."""
    rng = np.random.default_rng(seed)
    X = make_features(n, d, alpha, rng, rotate)
    W0 = rng.standard_normal((K, d))
    W0 *= snr / (X @ W0.T).std()
    Pr = softmax_rows(X @ W0.T)
    u = rng.random(n)
    y = np.minimum((np.cumsum(Pr, axis=1) < u[:, None]).sum(axis=1), K - 1)
    lam = 0.5 * float(np.einsum("ij,ij->i", X, X).max()) / (kappa - 1.0)
    return X, y, lam


def value_grad(W, X, y, lam):
    Z = X @ W.T
    off = Z.max(axis=1)
    E = np.exp(Z - off[:, None])
    s = E.sum(axis=1)
    rows = np.arange(len(y))
    loss = (np.log(s) + off - Z[rows, y]).mean() + 0.5 * lam * np.vdot(W, W)
    E /= s[:, None]
    E[rows, y] -= 1.0
    return float(loss), (E.T @ X) / len(y) + lam * W


def solve_ref(X, y, K, lam):
    """Minimizer by damped Newton with the exact Hessian (vectorized; small K d only), gauge-centred; W*, F*, ||grad||."""
    n, d = X.shape
    W = np.zeros((K, d))
    v, g = value_grad(W, X, y, lam)
    for _ in range(200):
        Pr = softmax_rows(X @ W.T)
        H = np.zeros((K, d, K, d))
        for k in range(K):
            for l in range(K):
                s_kl = (Pr[:, k] * ((k == l) - Pr[:, l])) / n
                H[k, :, l, :] = (X * s_kl[:, None]).T @ X
        H = H.reshape(K * d, K * d) + lam * np.eye(K * d)
        step = np.linalg.solve(H, g.ravel()).reshape(K, d)
        t = 1.0
        while True:                                          # backtracking on F
            v2, g2 = value_grad(W - t * step, X, y, lam)
            if v2 <= v - 0.25 * t * np.vdot(g, step) or t < 1e-10:
                break
            t *= 0.5
        W, v, g = W - t * step, v2, g2
        if np.linalg.norm(g) < 1e-13:
            break
    W -= W.mean(axis=0, keepdims=True)
    v, g = value_grad(W, X, y, lam)
    return W, v, float(np.linalg.norm(g))


def setup(name):
    t0 = time.perf_counter()
    if name == "mnist":
        with np.load(MNIST) as dd:
            y = dd["y_train"].astype(np.int64)
            X = dd["x_train"].reshape(len(y), -1).astype(np.float64) / 255.0
        K, lam, b, metric = 10, 1e-4, 128, "gap"
        Wstar, fref, gnorm = None, FREF_MNIST, None
    elif name == "digits":
        from sklearn.datasets import load_digits
        dg = load_digits()
        X, y = dg.data.astype(np.float64) / 16.0, dg.target.astype(np.int64)
        K, lam, b, metric = 10, 1e-4, 16, "gap"
        Wstar, fref, gnorm = None, None, None
    elif name == "covtype":
        # LIBSVM covtype.binary (unnormalized features), downloaded from the LIBSVM site and parsed into an npz with
        # arrays X (581012 x 54) and y (labels 1, 2) outside the repository; path in PROTO_FREE_COVTYPE. A fixed random
        # subsample of 50,000 rows (seed 0) keeps the runs short; features are not rescaled.
        src = os.environ.get("PROTO_FREE_COVTYPE", "/tmp/adam-study/design-free/covtype.npz")
        with np.load(src) as dd:
            Xa, ya = dd["X"], dd["y"]
        sel = np.sort(np.random.default_rng(0).choice(len(ya), 50000, replace=False))
        X, y = Xa[sel].astype(np.float64), (ya[sel] > 1.5).astype(np.int64)
        K, lam, b, metric = 2, 1e-4, 128, "gap"
        Wstar, fref, gnorm = None, None, None
    elif name in ("soft-cond", "soft-axis"):
        X, y, lam = make_softmax(200, 40, 8, 1e4, 2.0, 0, rotate=(name == "soft-cond"))
        K, b, metric = 8, 16, "dist"
        Wstar, fref, gnorm = None, None, None
    else:
        raise ValueError(name)
    n, d = X.shape
    P.update(name=name, X=X, y=y, K=K, lam=lam, b=b, n=n, d=d, metric=metric)
    P["Y"] = np.eye(K)[y]
    A = X.T @ X / n
    h, V = np.linalg.eigh(A)
    h = np.maximum(h, 0.0)
    P["h"], P["V"], P["Adiag"] = h, V, np.diag(A).copy()
    P["Xt"] = X @ V
    C = np.eye(K) - np.full((K, K), 1.0 / K)
    P["Q"] = np.linalg.qr(C[:, :K - 1])[0]
    P["setup_seconds_metric"] = time.perf_counter() - t0
    if fref is None:
        Wstar, fref, gnorm = solve_ref(X, y, K, lam)
    P["fref"], P["Wstar"], P["ref_gradnorm"] = fref, Wstar, gnorm
    if Wstar is not None:
        P["Wstar_t"] = Wstar @ V
        P["Wstar_sq"] = float(np.vdot(Wstar, Wstar))


# ------------------------------------------------------------------ methods
# basis 'eig': X~ = X V (equivariant methods and the XSAG family); 'pix': pixel coordinates.
METHODS = {
    "SAGA": dict(kind="saga", basis="eig", second=None, c0=1.0),
    "SAGA-Muon": dict(kind="polar", basis="eig", second=("q", (0.65, 0.75)), c0=0.2),
    "cov-SAGA": dict(kind="cov", basis="eig", second=("delta", (0.4, 1.6)), c0=8.0),
    "std-SAGA": dict(kind="std", basis="pix", second=("delta", (1e-3, 1e-2)), c0=0.25),
    "cov-Adam": dict(kind="cadam", basis="pix", second=("q", (0.65, 0.75)), c0=0.016, delta=1.6),
    "XSAG": dict(kind="xsag", basis="eig", second=("delta", (0.4, 1.6)), c0=8.0),
    "XSAGA": dict(kind="xsaga", basis="eig", second=("delta", (0.4, 1.6)), c0=8.0),
    "SAG-cov": dict(kind="sag", basis="eig", second=("delta", (0.4, 1.6)), c0=8.0),
    "XSAG-euc": dict(kind="xsag_euc", basis="eig", second=None, c0=1.0),
    "IS-cov-SAGA": dict(kind="iscov", basis="eig", second=("delta", (0.4, 1.6)), c0=8.0, alpha=0.5),
    "IS-SAGA": dict(kind="issaga", basis="eig", second=None, c0=1.0, alpha=0.5),
    "IS-SAGA-Muon": dict(kind="ispolar", basis="eig", second=("q", (0.65, 0.75)), c0=0.2, alpha=0.5),
}
IS_KINDS = ("iscov", "issaga", "ispolar")


def polar_gauge(M):
    Q = P["Q"]
    U, s, Vt = np.linalg.svd(Q.T @ M, full_matrices=False)
    k = int(np.count_nonzero(s > 1e-15 * s[0]))
    return Q @ (U[:, :k] @ Vt[:k])


def adam_ratio(st, g, t1, b1, b2):
    m, v = st["m"], st["v"]
    m *= b1
    m += (1 - b1) * g
    v *= b2
    v += (1 - b2) * g * g
    mh, vh = m / (1 - b1 ** t1), v / (1 - b2 ** t1)
    den = np.sqrt(vh)
    r = np.zeros_like(mh)
    np.divide(mh, den, out=r, where=den > 0)
    return r


def error_of(W, basis):
    X = P["Xt"] if basis == "eig" else P["X"]
    if P["metric"] == "gap":
        return value_grad(W, X, P["y"], P["lam"])[0] - P["fref"]
    Ws = P["Wstar_t"] if basis == "eig" else P["Wstar"]
    return float(np.vdot(W - Ws, W - Ws)) / P["Wstar_sq"]


def checkpoints_upto(passes):
    c, out = 1.5, []
    while c <= passes + 1e-9:
        out.append(c)
        c += 0.5 if c < 20 else 1.0
    return out


def run(method, cfg, seed, passes, mark=None, stop_below=None):
    """One run. Returns checkpoints [passes, error], the error at `mark` passes, status, seconds per update."""
    fam = METHODS[method]
    kind, basis = fam["kind"], fam["basis"]
    X = P["Xt"] if basis == "eig" else P["X"]
    y, Y, K, lam, b, n, d = P["y"], P["Y"], P["K"], P["lam"], P["b"], P["n"], P["d"]
    h = P["h"]
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    W = np.zeros((K, d))
    Pt = np.full((n, K), 1.0 / K)
    R = Pt - Y
    mean_g = R.T @ X / n
    lr0, q = cfg["lr"], cfg.get("q", 1.0)
    delta = cfg.get("delta", fam.get("delta"))
    theta, srec = cfg.get("theta", 1.0), cfg.get("srec", 0.0)
    if kind in ("xsag", "xsaga", "xsag_euc"):
        Zt = np.zeros((n, K))
        mean_z = np.zeros((K, d))
        Sbar = np.diag(Pt.sum(0)) / n - Pt.T @ Pt / n
        Sx = Sbar.copy()                                         # curvature used to extrapolate
    if kind in ("cov", "xsag", "xsaga", "sag"):
        inv = 1.0 / (h + delta)
    if kind == "std":
        inv = 1.0 / (P["Adiag"] + delta)
    if kind in IS_KINDS:                                         # sampling by the curvature stored in the table
        alpha = cfg.get("alpha", fam.get("alpha"))
        mnorm = np.ones(d)
        if kind == "iscov":
            inv = 1.0 / (h + delta)
            mnorm = inv
        sfac = np.sqrt(np.einsum("ij,ij->i", X, X) * np.einsum("ij,ij,j->i", X, X, mnorm))
        acur = sfac * (1.0 - (Pt * Pt).sum(1))
        refresh_q = max(1, round(n / (20 * b)))
    if kind == "cadam":
        V = P["V"]
        Mh = (V * (h + delta) ** -0.5) @ V.T
        st = {"m": np.zeros((K, d)), "v": np.zeros((K, d))}
    e0 = error_of(W, basis)
    pts = [[1.0, e0]]
    cps = checkpoints_upto(passes)
    ci = 0
    grads, steps, elapsed, status, at_mark = n, 0, 0.0, "complete", None
    t0 = time.perf_counter()
    while grads + b <= passes * n:
        if kind in IS_KINDS:
            if steps % refresh_q == 0:                           # sampling law recomputed 20 times per pass
                wq = (1 - alpha) * acur / acur.sum() + alpha / n
                cum = np.cumsum(wq)
            idx = np.minimum(np.searchsorted(cum, draw.random(b) * cum[-1]), n - 1)
            wimp = 1.0 / (n * wq[idx])                           # weights of the law actually sampled: unbiased
        else:
            idx = draw.choice(n, b, replace=False, shuffle=False)
        Xb = X[idx]
        Zb = Xb @ W.T
        Pb = softmax_rows(Zb)
        Rb = Pb - Y[idx]
        dR = Rb - R[idx]
        lr = lr0 * q ** (steps * b / n) if q != 1.0 else lr0
        if kind in ("xsag", "xsaga", "xsag_euc"):
            dZ = Zb - Zt[idx]
            if kind == "xsaga":                                  # unbiased: old extrapolated table + correction
                omega = mean_g + Sbar @ (W * h - mean_z) + lam * W + ((dR - dZ @ Sbar).T @ Xb) / b
            Pold = R[idx] + Y[idx]
            Sbar += (np.diag(Pb.sum(0) - Pold.sum(0)) - (Pb.T @ Pb - Pold.T @ Pold)) / n
            if srec > 0:                                         # curvature of the recent batches (EMA)
                Sx = (1 - srec) * Sx + srec * (np.diag(Pb.sum(0)) - Pb.T @ Pb) / b
            else:
                Sx = Sbar
            upd = np.vstack([dR.T, dZ.T]) @ Xb / n
            mean_g += upd[:K]
            mean_z += upd[K:]
            Zt[idx] = Zb
            R[idx] = Rb
            if kind != "xsaga":                                  # extrapolated SAG: refreshed table, full average
                omega = mean_g + theta * (Sx @ (W * h - mean_z)) + lam * W
            S = lr * omega * inv if kind != "xsag_euc" else lr * omega
        elif kind in IS_KINDS:
            omega = mean_g + lam * W + ((dR * wimp[:, None]).T @ Xb) / b
            u, first = np.unique(idx, return_index=True)
            mean_g += (dR[first].T @ Xb[first]) / n
            R[u] = Rb[first]
            acur[u] = sfac[u] * (1.0 - (Pb[first] ** 2).sum(1))
            if kind == "iscov":
                S = lr * omega * inv
            elif kind == "ispolar":
                S = lr * polar_gauge(omega)
            else:
                S = lr * omega
        elif kind == "sag":
            mean_g += (dR.T @ Xb) / n
            R[idx] = Rb
            S = lr * (mean_g + lam * W) * inv
        else:
            dg = (dR.T @ Xb)
            omega = mean_g + lam * W + dg / b
            mean_g += dg / n
            R[idx] = Rb
            if kind == "saga":
                S = lr * omega
            elif kind == "polar":
                S = lr * polar_gauge(omega)
            elif kind in ("cov", "std"):
                S = lr * omega * inv
            elif kind == "cadam":
                u = adam_ratio(st, omega @ Mh, steps + 1, 0.9, 0.99)
                u -= u.mean(axis=0, keepdims=True)
                S = lr * (u @ Mh)
            else:
                raise ValueError(kind)
        W -= S
        steps += 1
        grads += b
        if ci < len(cps) and grads >= cps[ci] * n:
            elapsed += time.perf_counter() - t0
            err = error_of(W, basis)
            pts.append([round(grads / n, 4), err])
            while ci < len(cps) and grads >= cps[ci] * n:
                ci += 1
            if mark is not None and at_mark is None and grads / n >= mark - 1e-9:
                at_mark = err
            if not np.isfinite(err) or err > 10 * e0:
                status = "diverged"
                break
            if stop_below is not None and err <= stop_below:
                status = "stopped below %g" % stop_below
                break
            t0 = time.perf_counter()
    if status == "complete":
        elapsed += time.perf_counter() - t0
        if pts[-1][0] < grads / n - 1e-9:                        # error after the last update of the run
            pts.append([round(grads / n, 4), error_of(W, basis)])
        if mark is not None and at_mark is None:
            at_mark = pts[-1][1]
    global _KEEP
    _KEEP = W
    if status == "diverged":
        at_mark = float("inf")
    return {"method": method, "cfg": cfg, "seed": seed, "points": pts, "at_mark": at_mark, "status": status,
            "steps": steps, "us_per_update": 1e6 * elapsed / max(steps, 1)}


def passes_to(points, target):
    return next((p[0] for p in points if p[1] <= target), None)


# ------------------------------------------------------------------ protocol
PROTO = {   # per problem: target, tuning passes and mark, confirmation budget, tuning/confirmation seeds, score rule
    "mnist": dict(target=1e-6, tune_passes=16, mark=16, budget=65, tune=(0, 1), confirm=(10, 11, 12, 13, 14),
                  score="gap", floor=1e-11, coarse_passes=4),
    "digits": dict(target=1e-6, tune_passes=40, mark=40, budget=150, tune=(0, 1), confirm=(10, 11, 12, 13, 14),
                   score="passes", floor=1e-12, coarse_passes=8),
    "covtype": dict(target=1e-6, tune_passes=30, mark=30, budget=100, tune=(0, 1), confirm=(10, 11, 12, 13, 14),
                    score="passes", floor=1e-12, coarse_passes=8),
    "soft-cond": dict(target=1e-6, tune_passes=100, mark=100, budget=300, tune=(0, 1, 2),
                      confirm=(10, 11, 12, 13, 14), score="passes", floor=1e-13, coarse_passes=20),
    "soft-axis": dict(target=1e-6, tune_passes=100, mark=100, budget=300, tune=(0, 1, 2),
                      confirm=(10, 11, 12, 13, 14), score="passes", floor=1e-13, coarse_passes=20),
}


def run_score(r, pr):
    """Tuning score of one run (lower is better). 'gap': error after `mark` passes, floored at the resolution of the
    reference, ties broken by the passes to the target; 'passes': passes to the target, a miss counting as
    tune_passes (1 + log10(final / target)) (N2's rule), a divergence as infinity."""
    if r["status"] == "diverged":
        return (float("inf"), float("inf"))
    p = passes_to(r["points"], pr["target"])
    if pr["score"] == "gap":
        return (max(r["at_mark"], pr["floor"]), p if p is not None else 1e9)
    if p is not None:
        return (p, 0.0)
    last = max(r["points"][-1][1], pr["target"])
    return (pr["tune_passes"] * (1 + np.log10(last / pr["target"])), 0.0)


def median_score(runs, pr):
    sc = sorted(run_score(r, pr) for r in runs)
    m = len(sc)
    if m % 2:
        return sc[m // 2]
    a, c = sc[m // 2 - 1], sc[m // 2]
    return tuple((x + z) / 2 for x, z in zip(a, c))


def _task(t):
    method, cfg, seed, passes, mark, stop = t
    return run(method, cfg, seed, passes, mark=mark, stop_below=stop)


def pool_map(tasks, workers):
    if workers <= 1:
        return [_task(t) for t in tasks]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(_task, tasks, chunksize=1)


def tune_method(method, pr, workers, log):
    """Coarse scan (7 lr of ratio 4, short, first tuning seed, per value of the second parameter), then a ratio-2 grid
    of 5 lr x the 2 values of the second parameter (10 configurations; SAGA and XSAG-euc: 10 lr), then sqrt(2)
    refinement around the best (2 configurations), with an extension by 2 lr while the best sits at an lr edge
    (at most 2 rounds). Tuning runs: tuning seeds, tune_passes passes."""
    fam = METHODS[method]
    sec = fam["second"]
    # problem scale relative to MNIST (mean ||x_i||^2 = tr A = 87.8 there): metric dampings and steps are rescaled
    trA = float(P["h"].sum())
    scale = (trA / P["d"]) / (87.8 / 784)
    fixed = {}
    if fam["kind"] in ("cov", "std", "iscov", "xsag", "xsaga", "sag") and P["name"] == "mnist":
        c0, svals = fam["c0"], sec[1]
    elif fam["kind"] in ("cov", "std", "iscov", "xsag", "xsaga", "sag"):
        # other problems: dampings 0.1 and 10 times the mean eigenvalue of A (MNIST's 1.6 is 14 times it), centre of
        # the step scan 1 (a first grid 1e-3, 1e-1 selected its upper edge on all three problems; replaced)
        c0 = 1.0
        unit = trA / P["d"] if P["name"] != "covtype" else float(np.median(P["h"]))   # covtype: median eigenvalue
        svals = tuple(float("%.4g" % (v * unit)) for v in (1e-1, 1e1))
    elif fam["kind"] == "cadam" and P["name"] != "mnist":
        c0, svals = fam["c0"], (0.85, 0.95)
        unit = trA / P["d"] if P["name"] != "covtype" else float(np.median(P["h"]))
        fixed = {"delta": float("%.4g" % unit)}
    elif fam["kind"] == "polar" and P["name"] != "mnist":      # long runs: slower cooldowns (N2: q* = 0.8-0.95)
        c0, svals = fam["c0"], (0.85, 0.95)
    elif fam["kind"] in ("saga", "issaga", "xsag_euc"):
        c0, svals = fam["c0"] * 87.8 / trA, (None,)
    else:
        c0, svals = fam["c0"], (sec[1] if sec else (None,))
    rec = {"coarse": [], "configs": [], "scale": scale}

    def mk(lr, s):
        c = {"lr": float(lr)}
        if sec:
            c[sec[0]] = s
        c.update(fixed)
        return c
    tasks = [(method, mk(c0 * 4.0 ** k, s), pr["tune"][0], pr["coarse_passes"], pr["coarse_passes"], None)
             for s in svals for k in range(-3, 4)]
    res = pool_map(tasks, workers)
    centre = {}
    for s in svals:
        rs = [r for r in res if (r["cfg"].get(sec[0]) if sec else None) == s]
        best = min(rs, key=lambda r: (float("inf") if r["status"] == "diverged" else r["at_mark"] or float("inf")))
        centre[s] = best["cfg"]["lr"]
        rec["coarse"] += [[r["cfg"], r["at_mark"]] for r in rs]
    evaluated = {}

    def evaluate(cfgs):
        new = [c for c in cfgs if json.dumps(c, sort_keys=True) not in evaluated]
        tasks = [(method, c, s, pr["tune_passes"], pr["mark"], None) for c in new for s in pr["tune"]]
        out = pool_map(tasks, workers)
        for c in new:
            runs = [r for r in out if r["cfg"] == c]
            evaluated[json.dumps(c, sort_keys=True)] = dict(cfg=c, score=median_score(runs, pr),
                                                            per_seed=[run_score(r, pr) for r in runs])
    ks = range(-5, 5) if not sec else range(-2, 3)
    evaluate([mk(centre[s] * 2.0 ** k, s) for s in svals for k in ks])
    for _ in range(2):                                           # edge extension
        best = min(evaluated.values(), key=lambda e: e["score"])["cfg"]
        s = best.get(sec[0]) if sec else None
        lrs = sorted(e["cfg"]["lr"] for e in evaluated.values() if (e["cfg"].get(sec[0]) if sec else None) == s)
        if best["lr"] == lrs[-1]:
            evaluate([mk(best["lr"] * 2.0 ** k, s) for k in (1, 2)])
        elif best["lr"] == lrs[0]:
            evaluate([mk(best["lr"] * 2.0 ** -k, s) for k in (1, 2)])
        else:
            break
    best = min(evaluated.values(), key=lambda e: e["score"])["cfg"]
    s = best.get(sec[0]) if sec else None
    evaluate([mk(best["lr"] * 2.0 ** k, s) for k in (-0.5, 0.5)])
    best = min(evaluated.values(), key=lambda e: e["score"])
    rec["configs"] = list(evaluated.values())
    rec["n_configs"] = len(evaluated)
    rec["n_coarse"] = len(rec["coarse"])
    rec["selected"] = best["cfg"]
    rec["selected_score"] = best["score"]
    log(f"  {method}: {len(evaluated)} configs (+{len(rec['coarse'])} coarse), selected {best['cfg']} "
        f"score {best['score']}")
    return rec


def compact_points(points):
    return [[p[0], float("%.4g" % p[1])] for p in points]


def bench(args):
    setup(args.problem)
    pr = PROTO[args.problem]
    methods = args.methods.split(",") if args.methods else list(METHODS)
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)
    log(f"problem {args.problem}: n={P['n']} d={P['d']} K={P['K']} lam={P['lam']:.3g} b={P['b']} "
        f"fref={P['fref']!r} setup(metric) {P['setup_seconds_metric']:.2f}s")
    out = {"problem": args.problem, "protocol": {k: (list(v) if isinstance(v, tuple) else v) for k, v in pr.items()},
           "n": P["n"], "d": P["d"], "K": P["K"], "lam": P["lam"], "b": P["b"], "fref": P["fref"],
           "ref_gradnorm": P["ref_gradnorm"], "setup_seconds_metric": P["setup_seconds_metric"],
           "eig_top": [float(x) for x in P["h"][::-1][:8]], "methods": {}}
    for m in methods:
        rec = tune_method(m, pr, args.workers, log)
        tasks = [(m, rec["selected"], s, pr["budget"], None, pr["target"] * 1e-3) for s in pr["confirm"]]
        runs = pool_map(tasks, args.workers)
        hits = [passes_to(r["points"], pr["target"]) for r in runs]
        rec["confirm"] = [dict(seed=r["seed"], status=r["status"], passes_to={str(t): passes_to(r["points"], t)
                                                                              for t in (1e-3, 1e-4, pr["target"])},
                               us_per_update=r["us_per_update"], points=compact_points(r["points"])) for r in runs]
        ok = [x for x in hits if x is not None]
        rec["median_passes_to_target"] = float(np.median(ok)) if len(ok) == len(hits) else None
        rec["hits"] = f"{len(ok)}/{len(hits)}"
        log(f"  {m}: confirm passes to {pr['target']:g}: {hits} (median {rec['median_passes_to_target']}), "
            f"us/upd {np.median([r['us_per_update'] for r in runs]):.0f}")
        if METHODS[m]["kind"] in IS_KINDS and args.alpha_sens:   # sensitivity to the mixing weight (not tuned)
            rec["alpha_sensitivity"] = {}
            for al in (0.3, 0.7, 1.0):
                cfg = dict(rec["selected"], alpha=al)
                rs = pool_map([(m, cfg, s_, pr["budget"], None, pr["target"] * 1e-3) for s_ in pr["confirm"]],
                              args.workers)
                hh = [passes_to(r["points"], pr["target"]) for r in rs]
                rec["alpha_sensitivity"][str(al)] = hh
                log(f"    alpha {al}: passes to target {hh}")
        out["methods"][m] = rec
        if args.part:
            Path(args.part).write_text(json.dumps(out))
    log("done")


def stats(args):
    """Curvature heterogeneity of the table near the minimizer (MNIST): W from cov-SAGA (lr 8, delta 1.6, 25 passes)."""
    setup(args.problem)
    X, y, K = P["Xt"], P["y"], P["K"]
    if P["Wstar"] is None:                                       # MNIST: near-optimal point from cov-SAGA
        r = run("cov-SAGA", {"lr": 8.0, "delta": 1.6}, 0, 25)
        print("cov-SAGA run for the statistics: last points", r["points"][-3:])
        W = _KEEP
    else:                                                        # small problems: the exact minimizer
        W = P["Wstar_t"]
    print(f"problem {args.problem}")
    Pr = softmax_rows(X @ W.T)
    c = 1 - (Pr * Pr).sum(1)
    sq = np.einsum("ij,ij->i", X, X)
    hm = np.einsum("ij,ij,j->i", X, X, 1 / (P["h"] + 1.6 * float(P["h"].sum()) / P["d"] / 0.112))
    fro = np.sqrt((Pr ** 2).sum(1) - 2 * (Pr ** 3).sum(1) + ((Pr ** 2).sum(1)) ** 2)
    out = {"problem": args.problem, "stats": {}}
    for nm, a in (("c", c), ("sq*c", sq * c), ("sq*fro", sq * fro), ("sqrt(sq*hm)*fro", np.sqrt(sq * hm) * fro)):
        ratio = float(np.mean(a ** 2) / np.mean(a) ** 2)
        out["stats"][nm] = ratio
        print(f"{nm:16s} E[a^2]/E[a]^2 = {ratio:.3f}  quantiles 10/50/90/99: "
              f"{np.quantile(a, [0.1, 0.5, 0.9, 0.99])}")
    fr = [float((c < t).mean()) for t in (0.01, 0.05, 0.2)]
    acc = float((Pr.argmax(1) == y).mean())
    out["stats"].update(frac_c_below_001_005_02=fr, train_accuracy=acc)
    print("fraction with c < 0.01, 0.05, 0.2:", fr)
    print("train accuracy", acc)
    if args.part:
        Path(args.part).write_text(json.dumps(out))


_KEEP = None


SCREEN = [   # exploratory screen on MNIST, seed 0, 26 passes (the runs that led to the design; reported as such)
    ("cov-SAGA", {"lr": 8.0, "delta": 1.6}), ("XSAG", {"lr": 8.0, "delta": 1.6}), ("XSAG", {"lr": 16.0, "delta": 1.6}),
    ("XSAG", {"lr": 32.0, "delta": 1.6}), ("XSAG", {"lr": 16.0, "delta": 1.6, "theta": 0.5}),
    ("XSAG", {"lr": 8.0, "delta": 1.6, "theta": 0.25}), ("XSAG", {"lr": 16.0, "delta": 1.6, "srec": 0.005}),
    ("XSAG", {"lr": 8.0, "delta": 0.4}), ("XSAGA", {"lr": 8.0, "delta": 1.6}), ("SAG-cov", {"lr": 8.0, "delta": 1.6}),
    ("SAG-cov", {"lr": 4.0, "delta": 1.6}), ("XSAG-euc", {"lr": 1.0}),
    ("IS-cov-SAGA", {"lr": 8.0, "delta": 1.6, "alpha": 0.1}), ("IS-cov-SAGA", {"lr": 8.0, "delta": 1.6, "alpha": 0.3}),
    ("IS-cov-SAGA", {"lr": 8.0, "delta": 1.6, "alpha": 0.5}), ("IS-cov-SAGA", {"lr": 8.0, "delta": 1.6, "alpha": 0.7}),
    ("IS-cov-SAGA", {"lr": 16.0, "delta": 1.6, "alpha": 0.3}), ("IS-SAGA", {"lr": 1.25, "alpha": 0.3}),
    ("SAGA", {"lr": 1.25})]


def screen(args):
    setup(args.problem)
    tasks = [(m, c, 0, 26, None, None) for m, c in SCREEN]
    res = pool_map(tasks, args.workers)
    out = {"problem": args.problem, "screen": [dict(method=r["method"], cfg=r["cfg"], status=r["status"],
                                                    us_per_update=r["us_per_update"],
                                                    points=compact_points(r["points"])) for r in res]}
    for r in res:
        print(r["method"], r["cfg"], r["status"], " ".join(f"{p[0]:.3g}:{p[1]:.1e}" for p in r["points"][1::4]))
    if args.part:
        Path(args.part).write_text(json.dumps(out))


def timing(args):
    """Loop time per update of every selected configuration, one process, one BLAS thread, seed 10, 4 passes
    (objective evaluations excluded), all methods on the same node one after the other; repeated 3 times (median)."""
    setup(args.problem)
    data = json.loads(OUT.read_text())
    D = data[args.problem]
    res = {}
    for rep in range(3):
        for m, rec in D["methods"].items():
            r = run(m, rec["selected"], 10, 4)
            res.setdefault(m, []).append(r["us_per_update"])
    out = {m: float(np.median(v)) for m, v in res.items()}
    for m, v in out.items():
        print(f"{m:16s} {v:7.0f} us/update  (runs {['%.0f' % x for x in res[m]]})")
    part = {"problem": args.problem, "timing": out, "timing_runs": res,
            "setup_seconds_metric": P["setup_seconds_metric"]}
    if args.part:
        Path(args.part).write_text(json.dumps(part))


def quick(args):
    setup(args.problem)
    cfg = {"lr": args.lr}
    if args.delta is not None:
        cfg["delta"] = args.delta
    if args.q is not None:
        cfg["q"] = args.q
    if args.theta is not None:
        cfg["theta"] = args.theta
    if args.srec is not None:
        cfg["srec"] = args.srec
    if args.alpha is not None:
        cfg["alpha"] = args.alpha
    seeds = [int(s) for s in args.seeds.split(",")]
    tasks = [(args.method, cfg, s, args.passes, None, None) for s in seeds]
    for r in pool_map(tasks, args.workers):
        tr = " ".join(f"{p[0]:.3g}:{p[1]:.1e}" for p in r["points"][1::2])
        print(f"{args.method} {cfg} seed {r['seed']} {r['status']} us/upd {r['us_per_update']:.0f}\n  {tr}", flush=True)


def merge(args):
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    for f in args.parts:
        part = json.loads(Path(f).read_text())
        prob = part["problem"]
        if "screen" in part:
            data["screen_" + prob] = part
            continue
        if "stats" in part:
            data["stats_" + prob] = part
            continue
        if "timing" in part:
            data[prob]["timing"] = part["timing"]
            data[prob]["timing_runs"] = part["timing_runs"]
            continue
        if prob in data:
            data[prob]["methods"].update(part["methods"])
        else:
            data[prob] = part
    def small(points):                                           # passes to 2 decimals, errors to 3 digits
        return [[round(p[0], 2), float("%.3g" % p[1])] for p in points]
    for prob in data.values():                                   # keep the file small: tuning traces are dropped
        for rec in prob.get("methods", {}).values():
            for c in rec["configs"]:
                c.pop("per_seed", None)
            for c in rec["confirm"]:
                c["points"] = small(c["points"])
        for r in prob.get("screen", []):
            r["points"] = small(r["points"])
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} kB)")


def report(args):
    data = json.loads(OUT.read_text())
    for prob, D in data.items():
        if prob.startswith("stats_"):
            st = D["stats"]
            print(f"\n== curvature heterogeneity ({prob[6:]}): E[a^2]/E[a]^2 for a = c, |x|^2 c, |x|^2 |S|_F, "
                  f"|x| |x|_M |S|_F: {st['c']:.2f} {st['sq*c']:.2f} {st['sq*fro']:.2f} {st['sqrt(sq*hm)*fro']:.2f}; "
                  f"fraction with c < 0.01/0.05/0.2: {[round(x, 3) for x in st['frac_c_below_001_005_02']]}; "
                  f"train accuracy {st['train_accuracy']:.4f}")
            continue
        if prob.startswith("screen_"):
            print(f"\n== exploratory screen ({prob[7:]}, seed 0, 26 passes): error at 4, 8, 12, 16, 20, 25 passes")
            for r in D["screen"]:
                pts = r["points"]
                at = [next((p[1] for p in pts if p[0] >= t - 1e-9), None) for t in (4, 8, 12, 16, 20, 25)]
                hit = next((p[0] for p in pts if p[1] <= 1e-6), None)
                print(f"  {r['method']:12s} {json.dumps(r['cfg']):46s} {r['status']:9s} "
                      + " ".join("   -   " if a is None else f"{a:.1e}" for a in at) + f"  1e-6 at {hit}")
            continue
        tgt = D["protocol"]["target"]
        print(f"\n== {prob}: n={D['n']} d={D['d']} K={D['K']} lam={D['lam']:.3g} b={D['b']} metric target {tgt:g}; "
              f"set-up of A and its eigenbasis {D['setup_seconds_metric']:.2f}s (not counted in passes)")
        print(f"{'method':22s} {'selected':42s} {'cfgs':>4s} {'1e-3':>6s} {'1e-4':>6s} {'target':>7s} {'per seed':24s}"
              f" {'us/upd':>7s}")
        for m, rec in D["methods"].items():
            c = rec["confirm"]
            med = {}
            for t in ("0.001", "0.0001", str(tgt)):
                v = [x["passes_to"].get(t) for x in c]
                med[t] = (f"{np.median(v):g}" if all(x is not None for x in v)
                          else f"-({sum(x is not None for x in v)}/{len(v)})")
            per = [x["passes_to"][str(tgt)] for x in c]
            us = D.get("timing", {}).get(m, float("nan"))
            if all(x is not None for x in per) and us == us:      # loop time to the target: (passes - 1) n/b updates
                loop = (np.median(per) - 1) * D["n"] / D["b"] * us * 1e-6
                us_txt = f"{us:7.0f}  loop to target {loop:.2f} s"
            else:
                us_txt = f"{us:7.0f}"
            print(f"{m:22s} {json.dumps(rec['selected']):42s} {rec['n_configs']:4d} {med['0.001']:>6s} "
                  f"{med['0.0001']:>6s} {med[str(tgt)]:>7s} {str([round(x, 1) if x else x for x in per]):24s} {us_txt}")
            if "alpha_sensitivity" in rec:
                print(f"{'':22s} alpha sensitivity (selected lr, delta/q; passes to target per seed): "
                      + "; ".join(f"alpha {a}: {[round(x, 1) if x else x for x in v]}"
                                  for a, v in rec["alpha_sensitivity"].items()))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("quick")
    a.add_argument("--problem", default="mnist")
    a.add_argument("--method", default="XSAG")
    a.add_argument("--lr", type=float, default=8.0)
    a.add_argument("--delta", type=float, default=None)
    a.add_argument("--q", type=float, default=None)
    a.add_argument("--theta", type=float, default=None)
    a.add_argument("--srec", type=float, default=None)
    a.add_argument("--alpha", type=float, default=None)
    a.add_argument("--passes", type=float, default=10)
    a.add_argument("--seeds", default="0")
    a.add_argument("--workers", type=int, default=1)
    a = sp.add_parser("bench")
    a.add_argument("--problem", default="mnist")
    a.add_argument("--methods", default="")
    a.add_argument("--workers", type=int, default=max(1, len(os.sched_getaffinity(0))))
    a.add_argument("--part", default="")
    a.add_argument("--alpha-sens", action="store_true")
    a = sp.add_parser("merge")
    a.add_argument("parts", nargs="+")
    a = sp.add_parser("report")
    a = sp.add_parser("timing")
    a.add_argument("--problem", default="mnist")
    a.add_argument("--part", default="")
    a = sp.add_parser("screen")
    a.add_argument("--problem", default="mnist")
    a.add_argument("--workers", type=int, default=max(1, len(os.sched_getaffinity(0))))
    a.add_argument("--part", default="")
    a = sp.add_parser("stats")
    a.add_argument("--problem", default="mnist")
    a.add_argument("--part", default="")
    args = ap.parse_args()
    {"quick": quick, "bench": bench, "merge": merge, "report": report, "stats": stats, "screen": screen,
     "timing": timing}[args.cmd](args)


if __name__ == "__main__":
    main()
