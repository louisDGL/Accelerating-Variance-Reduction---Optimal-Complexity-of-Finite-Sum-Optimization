"""Oracle diagnostics of the second round (agent diag_oracle). NOT a method of the benchmark: these functions read the
data and the reference solution directly (prob._X, the stored W_ref) and nothing they compute is charged.

Vector convention: a K x d matrix W is the vector W.ravel() (index k d + j). The gauge subspace {1^T W = 0} has the
orthonormal basis Qf = kron(Q, I_d), Q = core.gauge_basis(K). Every metric is given by its full-space inverse Minv;
the step operator used by the oracle runs is Op = Qf (Qf^T Minv Qf) Qf^T / L, L the largest eigenvalue of the
preconditioned Hessian at W_ref on the gauge subspace (so that the Newton-like scale is lr = 1 for every metric).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COPY = os.path.dirname(HERE)                          # root of the private copy (work/..)
BENCH = os.path.join(COPY, "adam", "bench")
sys.path.insert(0, BENCH)
import core  # noqa: E402

RES = os.path.join(COPY, "adam", "results", "bench")
REPO_RES = os.environ.get("ADAM_REPO_RESULTS", "")    # stored cells of the repository (for the tuned deltas)
METRIC_DIR = os.path.join(HERE, "metrics")


def ref_iterate(ds):
    f = "mnist.npz" if ds == "mnist" else f"{ds}__scaled__main.npz"
    return np.load(os.path.join(RES, "ref", f))["W"]


def load(ds):
    prob = core.load_problem(ds, "main", "scaled")
    return prob, prob._X, prob._y, ref_iterate(ds)


def probs(X, W):
    return core.softmax_rows(X @ W.T)


def hessian_full(X, P, lam):
    """Hessian of F at the point whose probabilities are P (n x K): (1/n) sum_i C_i (x) x_i x_i^T + lam I."""
    n, d = X.shape
    K = P.shape[1]
    H = np.zeros((K * d, K * d))
    for k in range(K):
        for l in range(k, K):
            c = P[:, k] * ((1.0 if k == l else 0.0) - P[:, l])
            B = (X * c[:, None]).T @ X / n
            H[k * d:(k + 1) * d, l * d:(l + 1) * d] = B
            if l != k:
                H[l * d:(l + 1) * d, k * d:(k + 1) * d] = B.T
    H[np.diag_indices_from(H)] += lam
    return H


def gauge_full(K, d):
    return np.kron(core.gauge_basis(K), np.eye(d))


def v_ref(X, y, W, lam):
    """Second moment of the per-sample gradients g_i = r_i x_i^T + lam W at W (K x d): Adam's v at W."""
    n = X.shape[0]
    P = probs(X, W)
    R = P.copy()
    R[np.arange(n), y] -= 1.0
    return ((R * R).T @ (X * X)) / n + 2 * lam * W * ((R.T @ X) / n) + lam * lam * W * W


def kron_inverse(A, S, lam):
    a, Ua = np.linalg.eigh(A)
    s, Us = np.linalg.eigh(S)
    a, s = np.maximum(a, 0.0), np.maximum(s, 0.0)
    U = np.kron(Ua, Us)
    return (U * (1.0 / (np.outer(a, s).ravel() + lam))) @ U.T


def stored_cfg(ds, method):
    for base in (REPO_RES, RES):
        f = os.path.join(base, "scaled", "main", ds, method + ".json") if base else None
        if f and os.path.exists(f):
            return json.load(open(f))["tuned"]["selected"]
    return None


def metric_inverses(X, y, W, lam, H, names=None):
    """Full-space inverses of the metrics of diagnosis (b). Returns {name: (Minv, description)}."""
    n, d = X.shape
    K = W.shape[0]
    Sig = X.T @ X / n
    out = {}
    want = (lambda k: names is None or k in names)
    if want("eye"):
        out["eye"] = (np.eye(K * d), "no metric")
    if want("adam_sqrt") or want("adam_v"):
        v = v_ref(X, y, W, lam)
        if want("adam_sqrt"):
            out["adam_sqrt"] = (np.diag(1.0 / np.sqrt(np.maximum(v, 1e-300)).ravel()),
                                "diag sqrt(v_ref), v_ref = mean of squared per-sample gradients at W_ref (Adam's v)")
        if want("adam_v"):
            out["adam_v"] = (np.diag(1.0 / np.maximum(v, 1e-300).ravel()), "diag v_ref (no square root)")
    if want("hdiag"):
        out["hdiag"] = (np.diag(1.0 / np.diag(H)), "diagonal of the Hessian at W_ref")
    h, V = np.linalg.eigh(Sig)
    h = np.maximum(h, 0.0)
    if want("cov32"):
        cfg = stored_cfg(_DS[0], "cov32_saga") or {}
        delta = float(cfg.get("delta", 10 * h.mean()))
        r = min(32, d)
        Vr, hr = V[:, -r:], h[-r:]
        Minv_feat = (Vr * (1.0 / (hr + delta) - 1.0 / delta)) @ Vr.T + np.eye(d) / delta
        out["cov32"] = (np.kron(np.eye(K), Minv_feat), f"I (x) (rank-{r} covariance + delta I), delta = {delta:.4g} "
                        "(selected by the tuning of cov32_saga), exact eigenpairs")
    if want("covfull"):
        cfg = stored_cfg(_DS[0], "cov_saga") or {}
        delta = float(cfg.get("delta", h.mean()))
        out["covfull"] = (np.kron(np.eye(K), (V * (1.0 / (h + delta))) @ V.T),
                          f"I (x) (Sigma + delta I), delta = {delta:.4g} (selected by the tuning of cov_saga)")
    if want("kron") or want("h0"):
        P = probs(X, W)
        if want("kron"):
            A = np.diag(P.mean(axis=0)) - P.T @ P / n
            out["kron"] = (kron_inverse(A, Sig, lam), "A_ref (x) Sigma + lam I, A_ref = mean of C_i at W_ref")
        if want("h0"):
            C0 = (np.eye(K) - np.full((K, K), 1.0 / K)) / K
            out["h0"] = (kron_inverse(C0, Sig, lam), "exact Hessian at W = 0 (= C_K (x) Sigma + lam I)")
    if want("href") or any(want(k) for k in ("lr32d", "lr64d", "lr32rho")):
        e, U = np.linalg.eigh(H)
        if want("href"):
            out["href"] = ((U / e) @ U.T, "exact Hessian at W_ref")
        for r, tag in ((32, "lr32d"), (64, "lr64d")):
            if want(tag):
                r2 = min(r, K * d)
                Ur, er = U[:, -r2:], e[-r2:]
                Dres = np.maximum(np.diag(H) - np.einsum("ij,j,ij->i", Ur, er, Ur), lam)
                Pm = (Ur * er) @ Ur.T + np.diag(Dres)
                out[tag] = (np.linalg.inv(Pm), f"rank-{r2} part of H_ref + diagonal of the rest (clipped at lam)")
        if want("lr32rho"):
            r2 = min(32, K * d - 1)
            Ur, er = U[:, -r2:], e[-r2:]
            rho = e[-r2 - 1]
            out["lr32rho"] = ((Ur * (1.0 / er - 1.0 / rho)) @ Ur.T + np.eye(K * d) / rho,
                              f"rank-{r2} part of H_ref + rho I, rho = next eigenvalue {rho:.3g} (Nystrom form)")
    return out


_DS = [None]


def per_sample_U(X, Op, K, d):
    n = X.shape[0]
    U = np.empty((n, K, K))
    for k in range(K):
        for l in range(k, K):
            B = Op[k * d:(k + 1) * d, l * d:(l + 1) * d]
            u = np.einsum("ij,ij->i", X @ B, X)
            U[:, k, l] = u
            U[:, l, k] = u
    return U


def per_sample_curv(P, U):
    """lambda_max(C_i U_i): the curvature bound of the data term of sample i in the metric."""
    K = P.shape[1]
    C = P[:, :, None] * (np.eye(K)[None] - P[:, None, :])
    if K == 2:
        return P[:, 0] * P[:, 1] * (U[:, 0, 0] - U[:, 0, 1] - U[:, 1, 0] + U[:, 1, 1])
    M = C @ U
    return np.linalg.eigvals(M).real.max(axis=1)


def analyse(ds, names=None, save=True, per_sample=True, log=print):
    _DS[0] = ds
    prob, X, y, W = load(ds)
    n, d = X.shape
    K, lam = prob.K, prob.lam
    P = probs(X, W)
    H = hessian_full(X, P, lam)
    Qf = gauge_full(K, d)
    Hg = Qf.T @ H @ Qf
    eg = np.linalg.eigvalsh(Hg)
    info = {"dataset": ds, "n": n, "d": d, "K": K, "lam": lam, "W_ref_fro": float(np.linalg.norm(W)),
            "gauge_residual_of_W_ref": float(np.abs(W.sum(axis=0)).max()),
            "H_ref_eig_min": float(eg[0]), "H_ref_eig_max": float(eg[-1]), "H_ref_eig_min_over_lam": float(eg[0] / lam)}
    pmax = P.max(axis=1)
    tr = (P * (1 - P)).sum(axis=1)                     # trace of C_i
    tr0 = (K - 1) / K                                  # trace of C at W = 0
    info["saturation"] = {"frac_pmax_gt_0.99": float((pmax > 0.99).mean()), "frac_pmax_gt_0.999": float((pmax > 0.999).mean()),
                          "frac_trC_below_1pct_of_W0": float((tr < 0.01 * tr0).mean()),
                          "mean_trC_over_W0": float(tr.mean() / tr0)}
    cls = np.bincount(y, minlength=K) / n
    info["class_freq_min"], info["class_freq_max"] = float(cls.min()), float(cls.max())
    nnz = (X != 0).mean(axis=0) if isinstance(X, np.ndarray) else None
    if nnz is not None:
        info["features_nonzero_frac_min"] = float(nnz.min())
        info["features_with_lt_0.1pct_nonzero"] = int((nnz < 1e-3).sum())
        info["features_with_lt_1pct_nonzero"] = int((nnz < 1e-2).sum())
    Hd0 = hessian_full(X, np.full((n, K), 1.0 / K), lam)
    e0 = np.linalg.eigvalsh(Qf.T @ Hd0 @ Qf)
    info["H0_eig_min"], info["H0_eig_max"] = float(e0[0]), float(e0[-1])
    del Hd0
    mets = metric_inverses(X, y, W, lam, H, names)
    table, ops = {}, {}
    for name, (Minv, desc) in mets.items():
        Mr = Qf.T @ Minv @ Qf
        Mr = 0.5 * (Mr + Mr.T)
        Lc = np.linalg.cholesky(Mr)
        ev = np.linalg.eigvalsh(Lc.T @ Hg @ Lc)
        Lg, mu = float(ev[-1]), float(ev[0])
        Op = (Qf @ Mr @ Qf.T) / Lg
        row = {"desc": desc, "L": 1.0, "mu": mu / Lg, "kappa": Lg / mu}
        # quadratic model at W_ref: preconditioned gradient descent at step 1/L from W = 0, iterations to the
        # relative gaps 1e-3, 1e-6, 1e-9 (an effective condition number for the target, weighted by W_ref)
        ev2, Vv = np.linalg.eigh(Lc.T @ Hg @ Lc)
        c = Vv.T @ np.linalg.solve(Lc, Qf.T @ W.ravel())
        g0 = 0.5 * np.sum(ev2 * c * c)
        a = ev2 / ev2[-1]
        for tgt in (1e-3, 1e-6, 1e-9):
            lo, hi = 0, 1
            gap = lambda t: 0.5 * np.sum(ev2 * c * c * (1 - a) ** (2 * t)) / g0
            while gap(hi) > tgt and hi < 1e12:
                hi *= 2
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if gap(mid) > tgt else (lo, mid)
            row[f"gd_iters_{tgt:.0e}"] = int(hi)
        Opr = Qf.T @ Op @ Qf
        wr = Qf.T @ W.ravel()
        row["wnorm"] = float(np.sqrt(wr @ np.linalg.solve(Opr, wr)))
        if per_sample:
            Li = per_sample_curv(P, per_sample_U(X, Op, K, d))
            med = float(np.median(Li))
            row.update({"Li_max": float(Li.max()), "Li_mean": float(Li.mean()), "Li_median": med,
                        "Li_max_over_median": float(Li.max() / med) if med > 0 else float("inf"),
                        "Li_mean_over_median": float(Li.mean() / med) if med > 0 else float("inf"),
                        "Li_p99": float(np.quantile(Li, 0.99)),
                        "kappa_max": float(Li.max() / (mu / Lg)),
                        "proxy_(b*kappa+kappa_max)/n": float((prob.b * Lg / mu + Li.max() / (mu / Lg)) / n)})
        table[name] = row
        ops[name] = Op
        ops[name + "__wnorm"] = np.array(row["wnorm"])
        if per_sample:
            ops[name + "__Li"] = Li
        log(f"{ds} {name:9s} kappa {row['kappa']:10.3g} gd_it(1e-6) {row['gd_iters_1e-06']:9d}" + (f"  Li max/med {row['Li_max_over_median']:9.3g}  mean/med "
            f"{row['Li_mean_over_median']:7.3g}  proxy {row['proxy_(b*kappa+kappa_max)/n']:9.3g}" if per_sample else ""))
    info["metrics"] = table
    if save:
        os.makedirs(METRIC_DIR, exist_ok=True)
        tmp = os.path.join(METRIC_DIR, ds + ".tmp.npz")
        np.savez(tmp, **ops)
        os.replace(tmp, os.path.join(METRIC_DIR, ds + ".npz"))
        with open(os.path.join(METRIC_DIR, ds + ".json"), "w") as f:
            json.dump(info, f, indent=1)
    return info


if __name__ == "__main__":
    ds = sys.argv[1]
    names = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "all" else None
    info = analyse(ds, names)
    print(json.dumps({k: v for k, v in info.items() if k != "metrics"}, indent=1))


def extra(ds, kinds=("hsub4", "hsub16", "hsub64", "hmid50", "hmid90", "hmid99"), seed=7, log=print):
    """Approximations of the exact Hessian at W_ref that a legal method could build (diagnosis (e)):
    hsub<m>: Hessian at W_ref on s = n/m uniformly drawn samples (+ lam I): s/n matrix passes per block;
    hmid<p>: exact Hessian at the point (p/100) W_ref of the segment from W = 0 to W_ref.
    Adds the step operators (same normalization as analyse) to work/metrics/<ds>.npz and a table to <ds>_extra.json."""
    prob, X, y, W = load(ds)
    n, d = X.shape
    K, lam = prob.K, prob.lam
    P = probs(X, W)
    H = hessian_full(X, P, lam)
    Qf = gauge_full(K, d)
    Hg = Qf.T @ H @ Qf
    f = os.path.join(METRIC_DIR, ds + ".npz")
    ops = dict(np.load(f))
    rng = np.random.default_rng(seed)
    table = {}
    for kind in kinds:
        if kind.startswith("hsub"):
            m = int(kind[4:])
            idx = rng.choice(n, max(1, n // m), replace=False)
            M = hessian_full(X[idx], P[idx], lam)
            desc = f"Hessian at W_ref on n/{m} = {len(idx)} uniform samples + lam I ({len(idx) / n:.3g} matrix passes per block)"
        elif kind.startswith("hlev"):
            m = int(kind[4:])
            s = max(1, n // m)
            wq = (P * (1 - P)).sum(axis=1) * (X * X).sum(axis=1) + 1e-12
            qq = 0.5 * wq / wq.sum() + 0.5 / n
            idx = rng.choice(n, s, replace=True, p=qq)
            Xs = X[idx] / np.sqrt(n * qq[idx])[:, None]  # (1/s) sum_k C_k x_k x_k^T / (n q_k): unbiased
            M = hessian_full(Xs, P[idx], lam)
            desc = (f"Hessian at W_ref on s = n/{m} = {s} samples drawn with prob. 1/2 uniform + 1/2 prop. to "
                    f"tr(C_i)|x_i|^2, importance-weighted ({s / n:.3g} matrix passes per block)")
        elif kind in ("ef", "efsqrt"):
            Rr = P.copy()
            Rr[np.arange(n), y] -= 1.0
            M = np.zeros((K * d, K * d))
            for k in range(K):
                for l in range(k, K):
                    c = Rr[:, k] * Rr[:, l]
                    B = (X * c[:, None]).T @ X / n
                    M[k * d:(k + 1) * d, l * d:(l + 1) * d] = B
                    M[l * d:(l + 1) * d, k * d:(k + 1) * d] = B.T
            M[np.diag_indices_from(M)] += lam
            if kind == "efsqrt":
                e, U = np.linalg.eigh(M)
                M = (U * np.sqrt(np.maximum(e, lam))) @ U.T
                desc = "(empirical Fisher at W_ref + lam I)^(1/2): full-matrix Adam's metric at the solution"
            else:
                desc = "empirical Fisher at W_ref + lam I (mean of g_i g_i^T without the lam W term)"
        elif kind.startswith("hbd"):
            p = int(kind[3:]) / 100.0
            Pp = probs(X, p * W)
            M = np.zeros((K * d, K * d))
            for k in range(K):
                c = Pp[:, k] * (1 - Pp[:, k])
                M[k * d:(k + 1) * d, k * d:(k + 1) * d] = (X * c[:, None]).T @ X / n
            M[np.diag_indices_from(M)] += lam
            fp = float(prob.objective(p * W))
            desc = (f"class-block-diagonal part of the exact Hessian at {p:.2f} W_ref (K = {K} blocks, K matrix passes; "
                    f"relative gap there {(fp - prob.fref) / (prob.f0 - prob.fref):.3g})")
        else:
            p = int(kind[4:]) / 100.0
            M = hessian_full(X, probs(X, p * W), lam)
            fp = float(prob.objective(p * W))
            desc = f"exact Hessian at {p:.2f} W_ref (relative gap there {(fp - prob.fref) / (prob.f0 - prob.fref):.3g})"
        Mr = Qf.T @ np.linalg.inv(M) @ Qf
        Mr = 0.5 * (Mr + Mr.T)
        Lc = np.linalg.cholesky(Mr)
        ev2, Vv = np.linalg.eigh(Lc.T @ Hg @ Lc)
        Lg, mu = float(ev2[-1]), float(ev2[0])
        Op = (Qf @ Mr @ Qf.T) / Lg
        c = Vv.T @ np.linalg.solve(Lc, Qf.T @ W.ravel())
        g0 = 0.5 * np.sum(ev2 * c * c)
        a = ev2 / ev2[-1]
        gap = lambda t: 0.5 * np.sum(ev2 * c * c * (1 - a) ** (2 * t)) / g0
        lo, hi = 0, 1
        while gap(hi) > 1e-6 and hi < 1e12:
            hi *= 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if gap(mid) > 1e-6 else (lo, mid)
        Opr = Qf.T @ Op @ Qf
        wr = Qf.T @ W.ravel()
        Li = per_sample_curv(P, per_sample_U(X, Op, K, d))
        ops[kind] = Op
        ops[kind + "__wnorm"] = np.array(float(np.sqrt(wr @ np.linalg.solve(Opr, wr))))
        ops[kind + "__Li"] = Li
        table[kind] = {"desc": desc, "kappa": Lg / mu, "gd_iters_1e-06": int(hi),
                       "Li_max_over_median": float(Li.max() / np.median(Li))}
        log(f"{ds} {kind:7s} kappa {Lg / mu:10.3g} gd_it(1e-6) {hi:8d}  {desc}")
    tmp = f[:-4] + ".tmp.npz"
    np.savez(tmp, **ops)
    os.replace(tmp, f)                                   # atomic: a run reading the old file keeps it
    fj = os.path.join(METRIC_DIR, ds + "_extra.json")
    prev = json.load(open(fj)) if os.path.exists(fj) else {}
    prev.update(table)
    with open(fj, "w") as fh:
        json.dump(prev, fh, indent=1)
    return table


def diag_metrics(ds, log=print):
    """Diagonal metrics for any dataset (sparse included), stored as K x d arrays Dinv (step: gauge(lr * omega * Dinv)),
    scaled so that the largest eigenvalue of G diag(Dinv) G H_ref on the gauge subspace is 1 (power iteration with
    exact Hessian-vector products at W_ref)."""
    prob, X, y, W = load(ds)
    n, d = X.shape
    K, lam = prob.K, prob.lam
    P = probs(X, W)
    R = P.copy()
    R[np.arange(n), y] -= 1.0
    X2 = X.multiply(X).tocsr() if prob.sparse else X * X
    v = np.asarray((R * R).T @ X2) / n + 2 * lam * W * np.asarray((R.T @ X)) / n + lam * lam * W * W
    hd = np.asarray((P * (1 - P)).T @ X2) / n + lam
    vpos = v[v > 0].min() if np.any(v > 0) else 1.0          # empty features (sparse data): clip at the least positive v
    out = {"adam_sqrt": 1.0 / np.sqrt(np.maximum(v, vpos)), "hdiag": 1.0 / hd, "eye": np.ones((K, d))}

    def hv(V):
        A = np.asarray(X @ V.T)                                   # n x K
        Pa = P * A
        Z = Pa - P * Pa.sum(axis=1, keepdims=True)
        return np.asarray((Z.T @ X)) / n + lam * V

    res = {}
    rng = np.random.default_rng(3)
    for name, Dinv in out.items():
        V = core.gauge(rng.standard_normal((K, d)))
        for _ in range(60):
            V = core.gauge(Dinv * hv(V))
            V /= np.linalg.norm(V)
        Lg = float(np.vdot(V, core.gauge(Dinv * hv(V))))
        out[name] = Dinv / Lg
        wr = W - W.mean(axis=0, keepdims=True)
        res[name] = {"L_power": Lg, "wnorm": float(np.sqrt(np.vdot(wr, wr / out[name])))}
        log(f"{ds} {name}: largest eigenvalue {Lg:.4g}")
    f = os.path.join(METRIC_DIR, ds + "_diag.npz")
    tmp = f[:-4] + ".tmp.npz"
    np.savez(tmp, **{k: v for k, v in out.items()}, **{k + "__wnorm": np.array(r["wnorm"]) for k, r in res.items()})
    os.replace(tmp, f)
    return res
