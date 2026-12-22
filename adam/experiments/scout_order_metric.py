#!/usr/bin/env python3
"""Scout of the orchestrator (unreviewed): what limits SAGA with a matrix metric on ridge softmax MNIST?

Same problem, table, estimator and counting of passes as adam/experiments/n3_mnist.py (imported for its data,
objective and reference value). Two questions that notes N2 and N3 leave open:

  (1) Sampling order. With independent batches a table keeps a fraction about exp(-1) of entries older than one pass,
      which caps the contraction per pass of any table method. Compared here: `iid` (the paper's independent batches),
      `rr` (a fresh permutation per pass, consecutive blocks of b), `cyc` (one permutation, reused every pass).
  (2) Metric. The covariance (Sigma + delta I)^-1 is not the curvature of the softmax loss: the Hessian weights every
      sample by p (1 - p), which is small for the samples the model is sure of. Compared here: the covariance metric,
      and one d x d block per class, H_k = (1/n) sum_i p_ik (1 - p_ik) x_i x_i^T + (lam + tau) I, inverted. The
      probabilities are either those of the reference solution (`hess-opt`, an oracle that no method has, to see the
      floor) or those stored in the SAGA table, which cost no extra gradient (`hess-table`, refreshed at the passes
      listed in `refresh`; with `sub` < n the block is estimated on the first `sub` samples of a fixed permutation).

The step is W <- W - lr * (omega_k M_k)_k with omega the SAGA estimator, constant lr.

Usage (repository root):
  python3 adam/experiments/scout_order_metric.py --stage 1 --workers 16 --out adam/results/scout_order_metric_1.json
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n3_mnist as N  # noqa: E402

G = N.G
LAM, B, K = N.LAM, N.B, N.K


def blocks_from_probs(P, idx, tau):
    """Inverse of the class blocks (1/|idx|) sum_i p_ik (1 - p_ik) x_i x_i^T + (lam + tau) I, shape (K, d, d)."""
    X = G["X"][idx]
    d = X.shape[1]
    out = np.empty((K, d, d))
    for k in range(K):
        w = P[idx, k] * (1.0 - P[idx, k])
        H = (X * w[:, None]).T @ X / len(idx)
        H[np.diag_indices(d)] += LAM + tau
        out[k] = np.linalg.inv(H)
    return out


def shared_from_probs(P, idx, tau):
    """Inverse of one d x d matrix for all classes: (1/|idx|) sum_i a_i x_i x_i^T + (lam + tau) I, where a_i is the
    mean over classes of p_ik (1 - p_ik). K times cheaper to build than the class blocks."""
    X = G["X"][idx]
    d = X.shape[1]
    a = (P[idx] * (1.0 - P[idx])).mean(axis=1)
    H = (X * a[:, None]).T @ X / len(idx)
    H[np.diag_indices(d)] += LAM + tau
    return np.linalg.inv(H)


def apply_metric(omega, M):
    if M.ndim == 2:
        return omega @ M
    return np.matmul(omega[:, None, :], M)[:, 0, :]


def run(cfg, seed, passes):
    """One run. Returns [passes of gradients, gap] at every pass boundary (and at half passes up to 8)."""
    X, y, fref = G["X"], G["y"], G["fref"]
    n, d = X.shape
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    order, lr, metric = cfg["order"], cfg["lr"], cfg.get("metric", "none")
    step, q = cfg.get("step", "metric"), cfg.get("q", 1.0)
    st = {"m": np.zeros((K, d)), "v": np.zeros((K, d))} if step == "adam" else None
    tau = cfg.get("tau", 0.0)
    refresh = list(cfg.get("refresh", []))
    sub = cfg.get("sub", n)
    onehot = np.eye(K)
    W = np.zeros((K, d))
    R = N.residual_rows(X @ W.T, y)
    mean = (R.T @ X) / n
    fixed_perm = np.random.default_rng(12345).permutation(n)
    sub_idx = np.sort(fixed_perm[:sub])
    extra = 0.0                                   # passes of second-order work, counted apart (in units of n x d^2 K)
    if metric == "cov":
        M = N.cov_factor(cfg["delta"], -1.0)
    elif metric == "hess-opt":
        M = G["M_opt"][tau]
    elif metric in ("hess-table", "hess-shared"):
        build = blocks_from_probs if metric == "hess-table" else shared_from_probs
        M = build(R + onehot[y], sub_idx, tau)
        extra += sub / n
    elif metric != "none":
        raise ValueError(metric)
    alpha = cfg.get("alpha")                      # None: uniform batches; else mixing weight of the uniform law
    Cq = qlaw = stat = None
    law_every = max(1, (n // B) // 4)             # the law is recomputed four times per pass from the table

    def static_scores():
        """x_i^T M x_i for every sample (shared metric) or its class-weighted form (class blocks): n d^2 flops."""
        if M.ndim == 2:
            return np.einsum("ij,ij->i", X @ M, X)
        return np.stack([np.einsum("ij,ij->i", X @ M[k], X) for k in range(K)], axis=1)

    def law():
        P = R + onehot[y]
        a = P * (1.0 - P)
        lev = a.sum(axis=1) * stat if stat.ndim == 1 else (a * stat).sum(axis=1)
        lev = np.maximum(lev, 0.0)
        ql = (1.0 - alpha) * lev / lev.sum() + alpha / n
        return ql, np.cumsum(ql)

    if alpha is not None:
        stat = static_scores()
        qlaw, Cq = law()
    grads, steps = n, 0
    g0 = N.objective(W) - fref
    points = [[1.0, g0]]
    checkpoint = n + n // 2
    perm, pos = (fixed_perm if order == "cyc" else None), 0
    status = "complete"
    while grads < passes * n:
        if alpha is not None:
            if steps % law_every == 0 and steps > 0:
                qlaw, Cq = law()
            idx = np.minimum(np.searchsorted(Cq, rng.random(B) * Cq[-1]), n - 1)
        elif order == "iid":
            idx = rng.choice(n, B, replace=False, shuffle=False)
        else:
            if perm is None or pos >= n:
                if order == "rr":
                    perm = rng.permutation(n)
                pos = 0
            idx = perm[pos:pos + B]
            pos += B
        Xb = X[idx]
        cur = N.residual_rows(Xb @ W.T, y[idx])
        if alpha is not None:                     # unbiased for the law sampled; duplicates allowed in the batch
            dR = cur - R[idx]
            omega = mean + LAM * W + ((dR / (n * qlaw[idx])[:, None]).T @ Xb) / len(idx)
            uniq, first = np.unique(idx, return_index=True)
            delta = dR[first].T @ Xb[first]
            idx, cur = uniq, cur[first]
        else:
            delta = (cur - R[idx]).T @ Xb
            omega = mean + LAM * W + delta / len(idx)
        nb = B if alpha is not None else len(idx)
        lr_t = lr * q ** (grads / n - 1.0) if q != 1.0 else lr     # geometric cooldown per pass, as in the paper
        if step == "metric":
            S = lr_t * apply_metric(omega, M)
            if M.ndim == 3:                      # class blocks differ: project the step on the gauge subspace
                S -= S.mean(axis=0, keepdims=True)
        elif step == "polar":                    # the SAGA-Muon recipe
            S = lr_t * N.polar_gauge(omega)
        elif step == "adam":                     # table-fed Adam, eps = 0
            S = N.gauge(lr_t * N.adam_ratio(st, omega, steps + 1, cfg["b1"], cfg["b2"], 0.0))
        else:
            raise ValueError(step)
        W -= S
        mean += delta / n
        R[idx] = cur
        steps += 1
        grads += nb
        if metric in ("hess-table", "hess-shared") and refresh and grads >= refresh[0] * n:
            while refresh and grads >= refresh[0] * n:
                refresh.pop(0)
            M = build(R + onehot[y], sub_idx, tau)
            extra += sub / n
            if alpha is not None:
                stat = static_scores()
                qlaw, Cq = law()
                extra += 1.0
        if grads >= checkpoint:
            gap = N.objective(W) - fref
            points.append([grads / n, gap])
            while grads >= checkpoint:
                checkpoint += n // 2 if checkpoint < 8 * n else n
            if not np.isfinite(gap) or gap > 10 * g0:
                status = "diverged"
                break
            if gap < 1e-11:
                status = "stopped: below 1e-11"
                break
    return {"cfg": cfg, "seed": seed, "points": points, "status": status, "metric_builds": extra}


def first_pass_below(points, target):
    for p, g in points:
        if g <= target:
            return p
    return None


def rate(points, hi=1e-3, lo=1e-8):
    """Mean decrease of log(gap) per pass between the first points below hi and below lo."""
    a = next((pt for pt in points if pt[1] <= hi), None)
    b = next((pt for pt in points if pt[1] <= lo), None)
    if a is None:
        return None
    if b is None:
        b = points[-1]
    if b[0] <= a[0] or b[1] <= 0 or b[1] >= a[1]:
        return None
    return float(np.log(a[1] / b[1]) / (b[0] - a[0]))


def _work(task):
    cfg, seed, passes = task
    t0 = time.perf_counter()
    r = run(cfg, seed, passes)
    r["seconds"] = time.perf_counter() - t0
    return r


def stage_configs(stage):
    out = []
    if stage == 1:
        for order in ("iid", "rr", "cyc"):
            for delta, lrs in ((1.6, (4.096, 8.192, 16.384)), (0.1, (1.0, 2.0, 4.0, 8.0)),
                               (0.01, (0.25, 0.5, 1.0, 2.0, 4.0)), (0.001, (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0))):
                for lr in lrs:
                    out.append({"order": order, "metric": "cov", "delta": delta, "lr": lr})
            for tau in (0.0, 1e-3):
                for lr in (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0):
                    out.append({"order": order, "metric": "hess-opt", "tau": tau, "lr": lr})
    elif stage == 2:
        for order in ("iid", "rr"):
            for tau in (1e-3, 1e-2):
                for refresh in ([2], [2, 3, 5], [2, 3, 4, 6, 8, 12]):
                    for lr in (0.015625, 0.03125, 0.0625, 0.125, 0.25):
                        out.append({"order": order, "metric": "hess-table", "tau": tau, "refresh": refresh, "lr": lr})
            for sub in (2000, 8000):
                for lr in (0.015625, 0.03125, 0.0625, 0.125, 0.25):
                    out.append({"order": order, "metric": "hess-table", "tau": 1e-3, "refresh": [2, 3, 5], "sub": sub,
                                "lr": lr})
    elif stage == 3:
        for order in ("iid", "rr"):
            for q in (0.35, 0.45, 0.55, 0.65, 0.75):
                for lr in (0.16, 0.226, 0.32, 0.45, 0.64, 0.9, 1.28):
                    out.append({"order": order, "step": "polar", "q": q, "lr": lr})
                for lr in (0.011, 0.016, 0.0226, 0.032, 0.045, 0.064, 0.09):
                    out.append({"order": order, "step": "adam", "b1": 0.7, "b2": 0.7, "q": q, "lr": lr})
    elif stage == 4:
        # Curvature read in the table (subsample of 6000, rebuilt at every pass), small steps: is the limit then the
        # memory of the table, and does a fresh permutation per pass lift it?
        every = [1.5] + list(range(2, 40))
        for order in ("iid", "rr"):
            for metric in ("hess-table", "hess-shared"):
                for tau in (1e-3, 1e-2):
                    for lr in (0.0625, 0.125, 0.25, 0.5):
                        out.append({"order": order, "metric": metric, "tau": tau, "refresh": list(every),
                                    "sub": 6000, "lr": lr})
            out.append({"order": order, "metric": "cov", "delta": 1.6, "lr": 8.192})
    elif stage == 5:
        # Weak damping (tau near lam) needs steps below b / (largest leverage score) with uniform batches; sampling
        # proportionally to the leverage scores a_i x_i^T M x_i (mixed half and half with uniform) should lift that.
        lazy = [1.5, 2, 3, 4, 6, 8, 12, 16]
        for alpha in (0.5, 1.0):
            for tau in (1e-4, 3e-4, 1e-3):
                for lr in (0.03125, 0.0625, 0.125, 0.25):
                    out.append({"order": "iid", "metric": "hess-shared", "tau": tau, "refresh": list(lazy),
                                "sub": 60000, "lr": lr, "alpha": alpha})
        for lr in (0.0625, 0.125, 0.25):
            out.append({"order": "iid", "metric": "hess-table", "tau": 3e-4, "refresh": list(lazy), "sub": 20000,
                        "lr": lr, "alpha": 0.5})
    else:
        raise ValueError(stage)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--passes", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    N.setup()
    cfgs = stage_configs(a.stage)
    if any(c.get("metric") == "hess-opt" for c in cfgs):
        # reference point: a long run of the covariance-metric SAGA selected in N3 (gap about 1e-13)
        X, y = G["X"], G["y"]
        n, d = X.shape
        rng = np.random.default_rng(999)
        W = np.zeros((K, d))
        R = N.residual_rows(X @ W.T, y)
        mean = (R.T @ X) / n
        M = N.cov_factor(1.6, -1.0)
        for _ in range(45 * (n // B)):
            idx = rng.choice(n, B, replace=False, shuffle=False)
            Xb = X[idx]
            cur = N.residual_rows(Xb @ W.T, y[idx])
            delta = (cur - R[idx]).T @ Xb
            W -= 8.192 * ((mean + LAM * W + delta / B) @ M)
            mean += delta / n
            R[idx] = cur
        print("reference point: gap", N.objective(W) - G["fref"], flush=True)
        P = N.softmax_rows(X @ W.T)
        G["M_opt"] = {tau: blocks_from_probs(P, np.arange(n), tau) for tau in sorted({c.get("tau", 0.0) for c in cfgs
                                                                                    if c["metric"] == "hess-opt"})}
        w = P * (1 - P)
        print("mean p(1-p) per class at the reference point:", np.round(w.mean(axis=0), 4).tolist(), flush=True)
    tasks = [(c, s, a.passes) for c in cfgs for s in a.seeds]
    print(f"{len(tasks)} runs, {a.workers} workers", flush=True)
    t0 = time.perf_counter()
    res = []
    with mp.get_context("fork").Pool(a.workers) as pool:
        for r in pool.imap_unordered(_work, tasks, chunksize=1):
            res.append(r)
            c = r["cfg"]
            print(f"done {len(res)}/{len(tasks)}: {c} 1e-6 at pass {first_pass_below(r['points'], 1e-6)}, "
                  f"final {r['points'][-1][1]:.2e}@{r['points'][-1][0]:.1f}, {r['status']}, {r['seconds']:.0f} s",
                  flush=True)
            with open(a.out + ".partial", "w") as f:
                json.dump(res, f)
    rows = []
    for r in res:
        pts = r["points"]
        rows.append({"cfg": r["cfg"], "seed": r["seed"], "status": r["status"], "seconds": round(r["seconds"], 1),
                     "metric_builds": r["metric_builds"],
                     "passes_to": {str(t): first_pass_below(pts, t) for t in (1e-3, 1e-4, 1e-6, 1e-8)},
                     "rate_per_pass": rate(pts), "final": pts[-1], "points": [[round(p, 3), float(f"{g:.4g}")]
                                                                              for p, g in pts]})
    with open(a.out, "w") as f:
        json.dump({"stage": a.stage, "passes": a.passes, "seeds": a.seeds, "seconds": time.perf_counter() - t0,
                   "rows": rows}, f)
    key = lambda r: (r["cfg"].get("step", ""), r["cfg"].get("metric", ""),
                     r["cfg"].get("delta", r["cfg"].get("tau", 0)), str(r["cfg"].get("refresh")),
                     r["cfg"].get("sub", 0), r["cfg"]["order"], r["cfg"].get("q", 1.0), r["cfg"]["lr"])
    for r in sorted(rows, key=key):
        c = r["cfg"]
        if "metric" in c:
            tag = f"{c['metric']:10s} {'delta' if 'delta' in c else 'tau'}={c.get('delta', c.get('tau')):<7g}"
        else:
            tag = f"{c['step']:6s} q={c['q']:<5g}"
        if "refresh" in c:
            tag += f" refresh={len(c['refresh'])} sub={c.get('sub', 'n')}"
        pt = r["passes_to"]
        rt = "-" if r["rate_per_pass"] is None else f"{r['rate_per_pass']:.2f}"
        print(f"{tag} {c['order']:3s} lr={c['lr']:<7g} 1e-3:{pt['0.001']} 1e-6:{pt['1e-06']} 1e-8:{pt['1e-08']} "
              f"rate/pass={rt} final={r['final'][1]:.2e}@{r['final'][0]:.1f} {r['status']}")


if __name__ == "__main__":
    main()
