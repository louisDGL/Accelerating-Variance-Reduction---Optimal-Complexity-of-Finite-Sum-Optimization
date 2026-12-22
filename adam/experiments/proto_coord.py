#!/usr/bin/env python3
"""Design "coord" of the Adam study: a SAGA table driving multiplicative step sizes ("SAGA-Rprop"). The step-level
form (design A) is a negative result; the pass-level form with uniform steps (design B of the note, family
SAGA-Rprop-pass-u here; SAGA-Rprop-pass is the note's B-std) is a narrow one; see paper/adam/notes/design_coord.md.

Self-contained (numpy/scipy; sklearn only to load `digits`). Functions copied from adam/experiments/n3_mnist.py
(softmax_rows, residual_rows, polar_gauge, adam_ratio, the SAGA loop) and from muon/lab/problems.py (make_features,
make_softmax; covariance spectrum j^-alpha of vrlab/problems.py); nothing is imported from those files.

Model everywhere: ridge softmax regression F(W) = (1/n) sum_i [logsumexp(W x_i) - (W x_i)_{y_i}] + (lam/2)||W||_F^2,
W in R^{K x d}, W_0 = 0, a SAGA table of the n x K residuals filled at W_0 (this full gradient is the first pass),
batches of b distinct indices, estimator omega = mean + lam W + (R_new - R_old)^T X_B / |B|, W <- W - S(omega).
Costs are passes of component gradients. Sampling: 'iid' (independent batches, the paper's stream:
SeedSequence(seed).spawn(2)[0], Generator.choice(n, b, replace=False, shuffle=False)) or 'perm' (a fresh permutation
per pass cut into consecutive batches, the last one shorter).

Steps S (kind): saga (lr omega); polar (SAGA-Muon: lr_t polar factor on the gauge subspace); adam (lr_t m/sqrt(v),
eps = 0, bias-corrected, here beta1 = beta2 = 0.7); cov (lr omega (Sigma + delta lmax I)^-1, Sigma = X^T X / n, lmax its
top eigenvalue); diag with D = std (lr omega / (s_j^2 + delta mean(s^2)), s_j^2 = mean_i x_ij^2: SAGA on standardized
features) or D = G (lr omega / (D_G + delta mean(D_G at W_0))^(1/2), D_G = mean of the squared per-sample gradients at
the table, refreshed once per pass); rprop (design A: per-coordinate or global multiplicative control on the sign
agreement of successive estimators); pprop (design B: control at the pass level on the signs of the table mean;
scale="none" and d0="1/d" give uniform steps eta / s_med and the small start, the defaults of design B).
Cooldown: lr_t = lr_0 q^(passes of gradients since the first). Coordinatewise steps are centred over the K rows.

Problems (B1) mnist: 60000 x 784, K = 10, lam = 1e-4, b = 128, metric = objective gap, target 1e-6 (benchmark of
paper/paper_saga_to_muon.tex, harness of n3_mnist.py, its L-BFGS reference value). (B2) soft-cond / soft-axis: the
softmax instance of the paper (n = 200, 8 x 40, kappa = 1e4, alpha = 2, seed 0) with rotated features and its
axis-aligned twin, b = 16, metric = relative squared distance to the minimizer (Newton reference). (B3) digits:
sklearn load_digits, raw pixel values 0..16, lam = 1e-4, b = 16, objective gap; a9a (optional, LIBSVM text file given
by --a9a): 32561 x 123, K = 2, lam = 1e-4, b = 16.

Protocol of `bench`. Baselines: coarse scan of the step (9 values of ratio 4, 4 passes, seed 0), then a ratio-2 grid
of 12 configurations around the best coarse value (4 steps x 3 values of q or of the damping; SAGA: 14 steps of ratio
sqrt 2), two more step values when the selection sits on the edge of the step axis (at most twice), then the two
sqrt(2) neighbours; selection = median over the tuning seeds (0, 1) of the metric after --tune-passes passes (16 for
mnist, 60 for the others as run); the selected configuration is run on the seeds 10..14 for --passes passes. Designs A
and B: fixed grids of 12 (families()) + the sqrt(2) neighbours, no coarse scan; their DEFAULT configurations (no
tuning) are reported as separate rows.

Usage (repository root; heavy runs through adam/tools/cluster.py, part files under adam/results/ then merged):
  python3 adam/experiments/proto_coord.py explore --problem mnist --preset r1|r2|r3|r4 --passes 40 --out PART.json
  python3 adam/experiments/proto_coord.py bench --problem mnist --passes 65 --out PART.json [--methods A+B]
      [--defaults-only: only the untuned default rows] [--fixed FILE.json: confirm the selections {family: {cfg,
      configurations, score}} of an interrupted tuning run; families absent from the file get their default row only]
  python3 adam/experiments/proto_coord.py bench --problem a9a --a9a FILE --passes 30 --samplings iid ...   # as run
  python3 adam/experiments/proto_coord.py bench --problem soft-cond --passes 300 --tune-passes 60 --out PART.json
  python3 adam/experiments/proto_coord.py bench --problem digits --passes 200 --tune-passes 60 --out PART.json
  python3 adam/experiments/proto_coord.py merge PART.json ... [--fresh]   # -> adam/results/proto_coord.json
  python3 adam/experiments/proto_coord.py agreement --problem mnist --out PART.json   # after merge: diagnostics, timing
  python3 adam/experiments/proto_coord.py traces --out PART.json                       # three diagnostic runs
  python3 adam/experiments/proto_coord.py validate --out PART.json     # this harness against N3's stored runs
  python3 adam/experiments/proto_coord.py report                   # prints every number of the design note
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "adam" / "results" / "proto_coord.json"
MNIST = ROOT / "_scratch" / "neurips_review" / "repro" / "data" / "mnist.npz"
MNIST_FREF = 0.26721768066989693      # L-BFGS reference of n3_mnist.py (certificate 1.34e-11), adam/results/n3_mnist.json
TUNE_SEEDS, SEEDS = (0, 1), (10, 11, 12, 13, 14)
TUNE_PASSES = 16
TARGETS = (1e-3, 1e-4, 1e-6)
G = {}                                 # problem shared with the workers (fork)


# ------------------------------------------------------------------ model
def softmax_rows(Z):
    P = Z - Z.max(axis=1, keepdims=True)
    np.exp(P, out=P)
    P /= P.sum(axis=1, keepdims=True)
    return P


def _hostlabel():
    """Pseudonym of the machine (real machine names are never written to result files)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    import hostlabel
    return hostlabel.label()


def residual_rows(Z, y):
    P = softmax_rows(Z)
    P[np.arange(len(y)), y] -= 1.0
    return P


def value_grad(W, X, y, lam):
    Z = X @ W.T
    off = Z.max(axis=1)
    E = np.exp(Z - off[:, None])
    s = E.sum(axis=1)
    rows = np.arange(len(y))
    loss = (np.log(s) + off - Z[rows, y]).mean()
    E /= s[:, None]
    P = E.copy()
    E[rows, y] -= 1.0
    return float(loss + 0.5 * lam * np.vdot(W, W)), (E.T @ X) / len(y) + lam * W, P


def objective(W):
    X, y = G["X"], G["y"]
    Z = X @ W.T
    m = Z.max(axis=1)
    lse = np.log(np.exp(Z - m[:, None]).sum(axis=1)) + m
    return float((lse - Z[np.arange(len(y)), y]).mean() + 0.5 * G["lam"] * np.vdot(W, W))


def newton_reference(X, y, K, lam, iters=60):
    """Minimizer by damped Newton on the K d variables (small problems only); returns W_*, F_*, ||grad||."""
    n, d = X.shape
    W = np.zeros((K, d))
    f, g, P = value_grad(W, X, y, lam)
    for _ in range(iters):
        H = np.zeros((K, d, K, d))
        for k in range(K):
            for l in range(k, K):
                w = -P[:, k] * P[:, l]
                if k == l:
                    w = w + P[:, k]
                blk = (X * w[:, None]).T @ X / n
                H[k, :, l, :] = blk
                H[l, :, k, :] = blk.T
        H = H.reshape(K * d, K * d) + lam * np.eye(K * d)
        step = np.linalg.solve(H, g.ravel()).reshape(K, d)
        t = 1.0
        while True:
            f2, g2, P2 = value_grad(W - t * step, X, y, lam)
            if f2 <= f + 1e-12 * abs(f) or t < 1e-6:
                break
            t *= 0.5
        W, f, g, P = W - t * step, f2, g2, P2
        if np.linalg.norm(g) < 1e-15 * max(1.0, np.abs(X).max()):
            break
    W = W - W.mean(axis=0, keepdims=True)
    f, g, _ = value_grad(W, X, y, lam)
    return W, f, float(np.linalg.norm(g))


# ------------------------------------------------------------------ problems
def make_features(n, d, alpha, rng, rotate):
    ev = np.arange(1, d + 1, dtype=np.float64) ** (-float(alpha))
    Gm = rng.standard_normal((n, d))
    X = Gm * np.sqrt(ev)[None, :]
    if rotate:
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        X = X @ Q.T
    X *= 1.0 / np.sqrt(np.einsum("ij,ij->i", X, X).max())
    return X


def make_softmax(n, d, K, kappa, alpha, seed, rotate, snr=2.0):
    rng = np.random.default_rng(seed)
    X = make_features(n, d, alpha, rng, rotate)
    W0 = rng.standard_normal((K, d))
    W0 *= snr / (X @ W0.T).std()
    P = softmax_rows(X @ W0.T)
    u = rng.random(n)
    y = np.minimum((np.cumsum(P, axis=1) < u[:, None]).sum(axis=1), K - 1)
    lam = 0.5 * float(np.einsum("ij,ij->i", X, X).max()) / (kappa - 1.0)
    return X, y.astype(np.int64), lam


def load_a9a(path):
    rows, cols, vals, ys = [], [], [], []
    with open(path, "r") as fh:
        for i, line in enumerate(fh):
            parts = line.split()
            if not parts:
                continue
            ys.append(1 if float(parts[0]) > 0 else 0)
            for tok in parts[1:]:
                j, v = tok.split(":")
                rows.append(len(ys) - 1)
                cols.append(int(j) - 1)
                vals.append(float(v))
    n, d = len(ys), max(cols) + 1
    X = np.zeros((n, d))
    X[rows, cols] = vals
    return X, np.array(ys, dtype=np.int64)


def setup(problem, a9a=None, scale_seed=None):
    """Fill G. scale_seed: multiply feature j by 10^u_j, u_j uniform in [-2, 2] (test of scaling invariance)."""
    t0 = time.perf_counter()
    if problem == "mnist":
        with np.load(MNIST) as dd:
            y = dd["y_train"].astype(np.int64)
            X = dd["x_train"].reshape(len(y), -1).astype(np.float64)
        X /= 255.0
        K, lam, b, metric = 10, 1e-4, 128, "gap"
    elif problem in ("soft-cond", "soft-axis"):
        X, y, lam = make_softmax(200, 40, 8, 1e4, 2.0, 0, rotate=(problem == "soft-cond"))
        K, b, metric = 8, 16, "dist"
    elif problem == "digits":
        from sklearn.datasets import load_digits
        dd = load_digits()
        X, y = dd.data.astype(np.float64), dd.target.astype(np.int64)
        K, lam, b, metric = 10, 1e-4, 16, "gap"
    elif problem == "a9a":
        X, y = load_a9a(a9a)
        K, lam, b, metric = 2, 1e-4, 16, "gap"
    else:
        raise ValueError(problem)
    if scale_seed is not None:
        X = X * 10.0 ** np.random.default_rng(scale_seed).uniform(-2, 2, X.shape[1])[None, :]
    n, d = X.shape
    G.clear()
    G.update(X=X, y=y, K=K, lam=lam, b=b, metric=metric, name=problem, n=n, d=d)
    if problem == "mnist" and scale_seed is None:
        G["fref"], G["Wstar"], G["ref_grad"] = MNIST_FREF, None, 5.18e-8
    else:
        Ws, fs, gn = newton_reference(X, y, K, lam)
        G["fref"], G["Wstar"], G["ref_grad"] = fs, Ws, gn
        G["dist0"] = float(np.vdot(Ws, Ws))
    t1 = time.perf_counter()
    G["X2"] = X * X
    G["s2"] = G["X2"].mean(axis=0)                             # diag(X^T X / n)
    C = np.eye(K) - np.full((K, K), 1.0 / K)
    G["Q"] = np.linalg.qr(C[:, :K - 1])[0]
    t2 = time.perf_counter()
    S = (X.T @ X) / n
    t3 = time.perf_counter()
    h, V = np.linalg.eigh(S)
    t4 = time.perf_counter()
    G["cov_eig"] = (np.maximum(h, 0.0), V)
    G["lmax"] = float(h.max())
    pos = G["s2"] > 0
    G["smed"] = float(np.sqrt(np.median(G["s2"][pos])))
    G["setup"] = dict(reference_seconds=t1 - t0, second_moment_seconds=t2 - t1, covariance_seconds=t3 - t2,
                      eigh_seconds=t4 - t3, lmax=G["lmax"], trace=float(h.sum()), median_feature_rms=G["smed"],
                      zero_features=int((~pos).sum()), n=n, d=d, K=K, lam=lam, b=b, metric=metric,
                      fref=G["fref"], reference_gradient_norm=G["ref_grad"])


def metric_of(W):
    if G["metric"] == "gap":
        return objective(W) - G["fref"]
    D = W - G["Wstar"]
    return float(np.vdot(D, D)) / G["dist0"]


# ------------------------------------------------------------------ steps
def gauge(S):
    S -= S.mean(axis=0, keepdims=True)
    return S


def polar_gauge(M):
    Q = G["Q"]
    U, s, Vt = np.linalg.svd(Q.T @ M, full_matrices=False)
    k = int(np.count_nonzero(s > 1e-15 * s[0]))
    return Q @ (U[:, :k] @ Vt[:k])


def adam_ratio(st, g, t1, b1, b2):
    """Bias-corrected m / sqrt(v), eps = 0 (0/0 -> 0)."""
    m, v = st["m"], st["v"]
    m *= b1
    m += (1 - b1) * g
    v *= b2
    v += (1 - b2) * g * g
    mh = m / (1 - b1 ** t1) if b1 > 0 else m
    den = np.sqrt(v / (1 - b2 ** t1)) if b2 > 0 else np.sqrt(v)
    r = np.zeros_like(mh)
    np.divide(mh, den, out=r, where=den > 0)
    return r


def run(task):
    """One run. task = (cfg, seed, passes, sampling, checkpoints). Returns the metric at the end, the checkpoints
    [passes, metric] (every half pass up to 8 passes, every pass after), the loop time per update."""
    cfg, seed, passes, sampling, ckpt = task
    np.seterr(all="ignore")
    X, y, K, lam, b = G["X"], G["y"], G["K"], G["lam"], G["b"]
    n, d = X.shape
    kind = cfg["kind"]
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    W = np.zeros((K, d))
    R = residual_rows(X @ W.T, y)
    mean = (R.T @ X) / n
    st = {}
    lr0, q = cfg.get("lr", 1.0), cfg.get("q", 1.0)
    if kind in ("adam",) or (kind == "rprop" and cfg.get("dir", "sign") == "adam"):
        st["m"], st["v"] = np.zeros((K, d)), np.zeros((K, d))
    if kind == "diag":
        X2, onehot = G["X2"], np.eye(K)
        if cfg["D"] == "std":
            Dstep = np.broadcast_to(G["s2"][None, :], (K, d)).copy()
        elif cfg["D"] == "H":
            P = R + onehot[y]
            Dsum = (P * (1 - P)).T @ X2
            Dstep = Dsum / n + lam
        else:
            Dsum = (R * R).T @ X2
            Dstep = Dsum / n
        dref = float(Dstep.mean())
    if kind == "cov":
        h, V = G["cov_eig"]
        M = (V / (h + cfg["delta"] * G["lmax"])) @ V.T
    if kind == "rprop":
        s2 = G["s2"]
        inv = np.zeros(d)
        np.divide(1.0, np.sqrt(s2), out=inv, where=s2 > 0)
        if cfg.get("scale", "std") == "none":
            inv = np.where(s2 > 0, 1.0 / G["smed"], 0.0)
        d0 = cfg.get("d0", 1.0 / d)
        Delta = np.broadcast_to(d0 * inv[None, :], (K, d)).copy()        # per-coordinate step sizes
        dmax = cfg.get("dmax", d ** -0.5)                                  # cap: typical logit change <= 1
        Dmax = dmax * inv[None, :]
        glr = d0                                                           # global variant: one scalar
        a, pstar = cfg["a"], cfg["pstar"]
        up, down = math.exp(a * (1 - pstar)), math.exp(-a * pstar)
        prev = np.zeros((K, d))
        beta = cfg.get("beta", 0.7)
    if kind == "pprop":                # Rprop at the pass level, on the sign of the table mean (see the design note)
        s2 = G["s2"]
        inv = np.zeros(d)
        np.divide(1.0, np.sqrt(s2), out=inv, where=s2 > 0)
        if cfg.get("scale", "std") == "none":           # uniform steps (in units of the median feature scale)
            inv = np.where(s2 > 0, 1.0 / G["smed"], 0.0)
        d0 = cfg.get("d0", d ** -0.5)
        d0 = 1.0 / d if d0 == "1/d" else d0
        dmax = cfg.get("dmax", d ** -0.5)
        Delta = np.broadcast_to(d0 * inv[None, :], (K, d)).copy()
        Dmax = dmax * inv[None, :]
        glr = d0
        up, down = cfg.get("up", 1.2), cfg.get("down", 0.5)
        every = max(1, round(cfg.get("T", 1.0) * n / b))
        sprev = np.sign(mean + lam * W)
        beta = cfg.get("beta", 0.7)
        st["m"], st["v"] = np.zeros((K, d)), np.zeros((K, d))
    period = max(1, round(n / b))
    trace, tr_rows = ([0, 0] if cfg.get("trace") else None), []
    grads, steps = n, 0
    m0 = metric_of(W)
    pts = [[1.0, m0]]
    nxt = n + n // 2
    status, order, pos = "complete", None, n
    elapsed, t0 = 0.0, time.perf_counter()
    while True:
        if sampling == "iid":
            if grads + b > passes * n:
                break
            idx = rng.choice(n, b, replace=False, shuffle=False)
        else:
            if pos >= n:
                order, pos = rng.permutation(n), 0
            idx = order[pos:pos + b]
            if grads + len(idx) > passes * n:
                break
            pos += b
        bb = len(idx)
        Xb = X[idx]
        cur = residual_rows(Xb @ W.T, y[idx])
        old = R[idx]
        dlt = (cur - old).T @ Xb
        omega = mean + lam * W + dlt / bb
        lr = lr0 * q ** ((grads - n) / n) if q != 1.0 else lr0
        if trace is not None and kind not in ("rprop", "pprop"):     # diagnostic: sign agreement of successive omega
            sg_ = np.sign(omega)
            if steps:
                ag_ = sg_ * prev_
                trace[0] += np.count_nonzero(ag_ > 0)
                trace[1] += np.count_nonzero(ag_)
            prev_ = sg_
        if kind == "saga":
            S = lr * omega
        elif kind == "polar":
            S = lr * polar_gauge(omega)
        elif kind == "adam":
            S = gauge(lr * adam_ratio(st, omega, steps + 1, cfg["b1"], cfg["b2"]))
        elif kind == "diag":
            den = (Dstep + cfg["delta"] * dref) ** cfg["p"]
            S = np.zeros((K, d))
            np.divide(lr * omega, den, out=S, where=den > 0)
            S = gauge(S)
        elif kind == "cov":
            S = lr * (omega @ M)
        elif kind == "rprop":
            sg = np.sign(omega)
            ref = prev if cfg.get("agree", "omega") == "omega" else np.sign(st["m"])
            ag = sg * ref
            if trace is not None:
                trace[0] += np.count_nonzero(ag > 0)
                trace[1] += np.count_nonzero(ag)
            if cfg.get("scope", "coord") == "coord":
                Delta *= np.where(ag > 0, up, np.where(ag < 0, down, 1.0))
                np.minimum(Delta, Dmax, out=Delta)
                step = Delta
            else:
                nz = np.count_nonzero(ag)
                if nz:
                    glr *= math.exp(a * (np.count_nonzero(ag > 0) / nz - pstar))
                    glr = min(glr, dmax)
                step = glr * inv[None, :]
            if cfg.get("dir", "sign") == "sign":
                S = gauge(step * sg)
            elif cfg["dir"] == "adam":
                S = gauge(step * adam_ratio(st, omega, steps + 1, beta, beta))
            else:
                raise ValueError(cfg["dir"])
            prev = sg
        elif kind == "pprop":
            step = Delta if cfg.get("scope", "coord") == "coord" else glr * inv[None, :]
            if cfg.get("dir", "adam") == "adam":
                S = gauge(step * adam_ratio(st, omega, steps + 1, beta, beta))
            else:
                S = gauge(step * np.sign(omega))
        else:
            raise ValueError(kind)
        if kind == "diag" and cfg["D"] != "std":
            Xb2 = X2[idx]
            if cfg["D"] == "H":
                Pc, Po = cur + onehot[y[idx]], old + onehot[y[idx]]
                Dsum += (Pc * (1 - Pc) - Po * (1 - Po)).T @ Xb2
            else:
                Dsum += (cur * cur - old * old).T @ Xb2
        mean += dlt / n
        R[idx] = cur
        W -= S
        steps += 1
        grads += bb
        if kind == "pprop" and steps % every == 0:           # compare the signs of the table gradient, T passes apart
            sg = np.sign(mean + lam * W)
            ag = sg * sprev
            if cfg.get("scope", "coord") == "coord":
                Delta *= np.where(ag > 0, up, np.where(ag < 0, down, 1.0))
                np.minimum(Delta, Dmax, out=Delta)
            else:
                nz = np.count_nonzero(ag)
                f = np.count_nonzero(ag > 0) / max(nz, 1)
                glr = min(glr * up ** f * down ** (1 - f), dmax)
            if trace is not None:
                trace[0] += np.count_nonzero(ag > 0)
                trace[1] += np.count_nonzero(ag)
            sprev = sg
        if kind == "diag" and cfg["D"] != "std" and steps % period == 0:
            Dstep = Dsum / n + (lam if cfg["D"] == "H" else 0.0)
        if grads >= nxt:
            elapsed += time.perf_counter() - t0
            bad = not np.isfinite(W).all() or np.abs(W).max() > 1e12
            if ckpt or bad:
                val = float("inf") if bad else metric_of(W)
                pts.append([grads / n, val])
                if trace is not None:                  # agreement rate since the last checkpoint, step sizes
                    if kind not in ("rprop", "pprop"):
                        sc = []
                    elif cfg.get("scope", "coord") == "coord":
                        sc = np.quantile((Delta * np.sqrt(G["s2"])[None, :])[:, G["s2"] > 0], [0.05, 0.5, 0.95]).tolist()
                    else:
                        sc = [glr]
                    tr_rows.append([grads / n, val, trace[0] / max(trace[1], 1)] + sc)
                    trace[0] = trace[1] = 0
                if bad or not np.isfinite(val) or val > 1e3 * max(m0, 1.0):
                    status = "diverged"
                    break
            while grads >= nxt:
                nxt += n // 2 if nxt < 8 * n else n
            t0 = time.perf_counter()
    if status == "complete":
        elapsed += time.perf_counter() - t0
        final = metric_of(W)
        if not np.isfinite(final):
            final, status = float("inf"), "diverged"
        if pts[-1][0] != grads / n:
            pts.append([grads / n, final])
    else:
        final = float("inf")
    out = {"cfg": cfg, "seed": seed, "sampling": sampling, "final": final, "status": status, "steps": steps,
           "us_per_update": 1e6 * elapsed / max(steps, 1), "points": pts}
    if tr_rows:
        out["trace"] = tr_rows
    if kind in ("rprop", "pprop") and cfg.get("scope", "coord") == "coord":
        act = Delta[:, G["s2"] > 0] * np.sqrt(G["s2"][G["s2"] > 0])[None, :]
        out["delta_quantiles"] = [float(v) for v in np.quantile(act, [0.05, 0.5, 0.95])]
    return out


def pass_to(points, target):
    return next((p[0] for p in points if p[1] <= target), None)


# ------------------------------------------------------------------ method families and grids
RPROP_DEFAULT = dict(kind="rprop", scope="coord", dir="sign", a=0.0125, pstar=0.53)     # after rounds 1-2 on MNIST
PPROP_DEFAULT = dict(kind="pprop", scope="global", dir="adam", beta=0.7, up=1.2, down=0.5, T=0.25)   # after round 3
PPROPU_DEFAULT = dict(PPROP_DEFAULT, scale="none", d0="1/d")       # after round 4: uniform steps, small start


def families():
    """name -> dict(base cfg, step axis, coarse base value, secondary axis name and its 3 values)."""
    sm = G["smed"]
    F = {
        "SAGA": dict(cfg=dict(kind="saga"), axis="lr", base=1.0 / (0.5 * G["lmax"] + G["lam"]), sec=None),
        "SAGA-Muon": dict(cfg=dict(kind="polar"), axis="lr", base=0.05 / sm, sec=("q", (0.65, 0.75, 0.85))),
        "Adam(0.7,0.7)-cool": dict(cfg=dict(kind="adam", b1=0.7, b2=0.7), axis="lr", base=0.005 / sm,
                                   sec=("q", (0.65, 0.75, 0.85))),
        "cov-SAGA": dict(cfg=dict(kind="cov"), axis="lr", base=4.0, sec=("delta", (0.0105, 0.042, 0.168))),
        "std-SAGA": dict(cfg=dict(kind="diag", D="std", p=1.0), axis="lr", base=0.05,
                         sec=("delta", (1e-3, 1e-2, 1e-1))),
        "diagG-SAGA-p0.5": dict(cfg=dict(kind="diag", D="G", p=0.5), axis="lr", base=0.02 / sm,
                                sec=("delta", (0.0, 1e-3, 1e-1))),
        "SAGA-Rprop": dict(cfg=dict(RPROP_DEFAULT), axis="a", base=None, sec=("pstar", (0.51, 0.53, 0.55, 0.65)),
                           steps_axis=[0.0125, 0.05, 0.2], default=RPROP_DEFAULT),
        "SAGA-Rprop-pass": dict(cfg=dict(PPROP_DEFAULT), axis="T", base=None, sec=("down", (0.35, 0.5, 0.7)),
                                steps_axis=[0.125, 0.25, 0.5, 1.0], default=PPROP_DEFAULT),
        "SAGA-Rprop-pass-u": dict(cfg=dict(PPROPU_DEFAULT), axis="T", base=None, sec=("down", (0.35, 0.5, 0.7)),
                                  steps_axis=[0.125, 0.25, 0.5, 1.0], default=PPROPU_DEFAULT),
    }
    return F


def with_(cfg, **kw):
    c = dict(cfg)
    c.update(kw)
    return c


def key(cfg):
    return json.dumps(cfg, sort_keys=True)


def score_grid(pool, cfgs, sampling, passes=TUNE_PASSES, seeds=TUNE_SEEDS, cache=None):
    """Median over the tuning seeds of the metric after `passes` passes, for every cfg (cached by cfg)."""
    cache = {} if cache is None else cache
    todo = [c for c in cfgs if key(c) not in cache]
    tasks = [(c, s, passes, sampling, False) for c in todo for s in seeds]
    res = pool.map(run, tasks, chunksize=1) if tasks else []
    for i, c in enumerate(todo):
        vals = [r["final"] for r in res[i * len(seeds):(i + 1) * len(seeds)]]
        cache[key(c)] = float(np.median(vals))
    return cache


def tune(pool, name, fam, sampling, tp=TUNE_PASSES):
    """Coarse scan, ratio-2 grid of 12, edge extension, sqrt(2) refinement. Returns the selection and the record."""
    axis, sec = fam["axis"], fam["sec"]
    rec = {"coarse": [], "grid": [], "configurations": 0}
    own = "steps_axis" in fam                      # the two designs of this note: fixed grids, no coarse scan
    if own:
        steps_axis = fam["steps_axis"]
    else:
        mid = {sec[0]: sec[1][1]} if sec else {}
        coarse = [with_(fam["cfg"], **{axis: float(fam["base"] * 4.0 ** k)}, **mid) for k in range(-4, 5)]
        sc = score_grid(pool, coarse, sampling, passes=4, seeds=(0,))
        rec["coarse"] = [[c[axis], sc[key(c)]] for c in coarse]
        centre = min(coarse, key=lambda c: sc[key(c)])[axis]
        steps_axis = ([centre * 2.0 ** k for k in (-2, -1, 0, 1)] if sec
                      else [centre * 2.0 ** (k / 2) for k in range(-7, 7)])
    secs = [{sec[0]: v} for v in sec[1]] if sec else [{}]
    cache = {}
    cfgs = [with_(fam["cfg"], **{axis: float(v)}, **s) for v in steps_axis for s in secs]
    for rnd in range(3):
        score_grid(pool, cfgs, sampling, passes=tp, cache=cache)
        best = min(cfgs, key=lambda c: cache[key(c)])
        vals = sorted({c[axis] for c in cfgs})
        if rnd == 2 or own or not sec:
            break
        if best[axis] == vals[0]:
            new = [vals[0] / 4, vals[0] / 2]
        elif best[axis] == vals[-1]:
            new = [vals[-1] * 2, vals[-1] * 4]
        else:
            break
        cfgs += [with_(fam["cfg"], **{axis: float(v)}, **s) for v in new for s in secs]
    if sec or own:
        refine = [with_(best, **{axis: float(best[axis] * f)}) for f in (2 ** -0.5, 2 ** 0.5)]
        cfgs += refine
        score_grid(pool, cfgs, sampling, passes=tp, cache=cache)
        best = min(cfgs, key=lambda c: cache[key(c)])
    rec["grid"] = [[c, cache[key(c)]] for c in cfgs]
    rec["configurations"] = len(cfgs)
    rec["selected"] = best
    rec["selected_score"] = cache[key(best)]
    vals = sorted({c[axis] for c in cfgs})
    rec["edge"] = bool(best[axis] in (vals[0], vals[-1]))
    return best, rec


def summarize(runs):
    out = {"per_seed": {}, "final_median": float(np.median([r["final"] for r in runs])),
           "us_per_update_pool": float(np.median([r["us_per_update"] for r in runs])),
           "status": sorted({r["status"] for r in runs})}
    for t in TARGETS:
        hits = [pass_to(r["points"], t) for r in runs]
        ok = [h for h in hits if h is not None]
        out[f"passes_{t:g}"] = dict(median=float(np.median(ok)) if ok else None, reached=len(ok), of=len(runs),
                                    per_seed=hits)
    L = min(len(r["points"]) for r in runs)
    out["median_curve"] = [[runs[0]["points"][i][0], float(f"{np.median([r['points'][i][1] for r in runs]):.4g}")]
                           for i in range(L)]
    if "delta_quantiles" in runs[0]:
        out["delta_quantiles_seed0"] = runs[0]["delta_quantiles"]
    return out


def make_pool(workers):
    import multiprocessing as mp
    return mp.get_context("fork").Pool(workers)


def bench(args):
    setup(args.problem, a9a=args.a9a, scale_seed=args.scale_seed)
    passes = args.passes
    F = families()
    names = [m for m in F if not args.methods or m in args.methods.split("+")]
    samplings = args.samplings.split(",")
    fixed = json.loads(Path(args.fixed).read_text()) if args.fixed else {}
    G["setup"]["tune_passes"] = args.tune_passes
    res = {"problem": args.problem, "scale_seed": args.scale_seed, "setup": G["setup"], "passes": passes,
           "tuning": {}, "confirm": {}, "timing": {}, "host": _hostlabel()}
    t00 = time.perf_counter()
    with make_pool(args.workers) as pool:
        sel = {}
        for sp in samplings:
            for name in ([] if args.defaults_only else names):
                if fixed:                           # selections of an interrupted tuning run: confirmation only
                    if name in fixed:
                        sel[(name, sp)] = fixed[name]["cfg"]
                        res["tuning"][f"{name}|{sp}"] = dict(configurations=fixed[name]["configurations"], grid=[],
                                                             coarse=[], edge=False, fixed=True,
                                                             selected_score=fixed[name]["score"])
                    continue
                best, rec = tune(pool, name, F[name], sp, args.tune_passes)
                sel[(name, sp)] = best
                res["tuning"][f"{name}|{sp}"] = rec
                print(f"[tune {time.perf_counter() - t00:6.0f}s] {args.problem} {sp:4s} {name:20s} "
                      f"{rec['configurations']:3d} cfg  best {json.dumps(best)}  score {rec['selected_score']:.3g}"
                      f"{'  EDGE' if rec['edge'] else ''}", flush=True)
            for name in names:
                if "default" in F[name]:
                    sel[(name + " [default]", sp)] = dict(F[name]["default"])
        labels = list(sel)
        tasks = [(sel[k], s, passes, k[1], True) for k in labels for s in SEEDS]
        out = pool.map(run, tasks, chunksize=1)
        for i, k in enumerate(labels):
            rr = out[i * len(SEEDS):(i + 1) * len(SEEDS)]
            sm = summarize(rr)
            sm["cfg"] = sel[k]
            res["confirm"][f"{k[0]}|{k[1]}"] = sm
            t6 = sm[f"passes_{TARGETS[-1]:g}"]
            print(f"[confirm] {args.problem} {k[1]:4s} {k[0]:22s} 1e-6: {t6['median']} ({t6['reached']}/{t6['of']}) "
                  f"per seed {t6['per_seed']}  final {sm['final_median']:.2g}", flush=True)
    # time per update: one process, one thread, 3 passes, seed 10, sequentially on this node
    for k in labels:
        if k[1] != samplings[0]:
            continue
        r = run((sel[k], 10, 3, k[1], False))
        res["timing"][k[0]] = r["us_per_update"]
        print(f"[time] {k[0]:22s} {r['us_per_update']:.0f} us/update", flush=True)
    res["seconds"] = time.perf_counter() - t00
    save(args.out, res)


EXPLORE = []
for _a in (0.05, 0.1, 0.2, 0.4):
    for _p in (0.6, 0.7, 0.8, 0.9):
        EXPLORE.append(dict(kind="rprop", scope="coord", dir="sign", a=_a, pstar=_p))
for _a in (0.1, 0.4):
    for _p in (0.6, 0.7, 0.8, 0.9):
        EXPLORE.append(dict(kind="rprop", scope="coord", dir="adam", beta=0.7, a=_a, pstar=_p))
for _a in (0.1, 0.4, 1.6):
    for _p in (0.6, 0.7, 0.8):
        EXPLORE.append(dict(kind="rprop", scope="global", dir="sign", a=_a, pstar=_p))
for _a in (0.4, 1.6):
    for _p in (0.6, 0.7, 0.8):
        EXPLORE.append(dict(kind="rprop", scope="global", dir="adam", beta=0.7, a=_a, pstar=_p))
EXPLORE.append(dict(kind="rprop", scope="coord", dir="sign", a=math.log(1.2) + math.log(2.0),
                    pstar=math.log(2.0) / (math.log(1.2) + math.log(2.0))))           # classic Rprop (1.2, 0.5)
for _dm in (1.0 / 784, 1.0):
    EXPLORE.append(dict(kind="rprop", scope="coord", dir="sign", a=0.1, pstar=0.7, dmax=_dm))
for _d0 in (1e-5, 1e-4, 1e-2):
    EXPLORE.append(dict(kind="rprop", scope="coord", dir="sign", a=0.1, pstar=0.7, d0=_d0))
EXPLORE.append(dict(kind="rprop", scope="coord", dir="sign", a=0.1, pstar=0.7, scale="none"))


# round 2 (after round 1 showed that lower agreement targets and lower gains are better): targets close to 1/2
EXPLORE2 = []
for _p in (0.5, 0.52, 0.54, 0.56, 0.58):
    for _a in (0.4, 1.6):
        EXPLORE2.append(dict(kind="rprop", scope="global", dir="adam", beta=0.7, a=_a, pstar=_p))
for _p in (0.52, 0.55):
    EXPLORE2.append(dict(kind="rprop", scope="global", dir="sign", a=1.6, pstar=_p))
for _p in (0.51, 0.53, 0.55):
    for _a in (0.0125, 0.05):
        EXPLORE2.append(dict(kind="rprop", scope="coord", dir="sign", a=_a, pstar=_p))
for _p in (0.53, 0.55):
    for _a in (0.0125, 0.05):
        EXPLORE2.append(dict(kind="rprop", scope="coord", dir="adam", beta=0.7, a=_a, pstar=_p))
for _p in (0.55, 0.6, 0.65, 0.7):
    EXPLORE2.append(dict(kind="rprop", scope="global", dir="adam", beta=0.7, a=1.6, pstar=_p, agree="mom"))
EXPLORE2.append(dict(kind="rprop", scope="global", dir="adam", beta=0.7, a=1.6, pstar=0.55, dmax=1.0))
# round 3: the control moved to the pass level (signs of the table mean, T passes apart)
EXPLORE3 = []
for _sc in ("coord", "global"):
    EXPLORE3.append(dict(kind="pprop", scope=_sc, dir="sign", up=1.2, down=0.5, T=1.0))
    for _u, _dn in ((1.2, 0.5), (1.1, 0.7), (1.5, 0.5), (1.2, 0.7)):
        for _T in (1.0, 0.25):
            EXPLORE3.append(dict(kind="pprop", scope=_sc, dir="adam", beta=0.7, up=_u, down=_dn, T=_T))
for _d0 in (1.0 / 784, 0.01, 0.1):
    EXPLORE3.append(dict(kind="pprop", scope="coord", dir="adam", beta=0.7, up=1.2, down=0.5, T=1.0, d0=_d0,
                         dmax=max(_d0, 784 ** -0.5)))
# round 4 (after the benchmark): is design B behind the tuned cooldown because of its start or of its steady state?
EXPLORE4 = [dict(PPROP_DEFAULT, scale=_s, d0=_d0) for _s in ("std", "none")
            for _d0 in (784 ** -0.5, 784 ** -0.75, 1.0 / 784)]
PRESETS = {"r1": EXPLORE, "r2": EXPLORE2, "r3": EXPLORE3, "r4": EXPLORE4}


def explore(args):
    """Screening of the variants of the multiplicative control (tuning seeds only)."""
    setup(args.problem, a9a=args.a9a)
    cfgs = PRESETS[args.preset] if not args.extra else json.loads(args.extra)
    samplings = args.samplings.split(",")
    tasks = [(c, s, args.passes, sp, True) for sp in samplings for c in cfgs for s in TUNE_SEEDS]
    with make_pool(args.workers) as pool:
        out = pool.map(run, tasks, chunksize=1)
    rows, i = [], 0
    for sp in samplings:
        for c in cfgs:
            rr = out[i:i + len(TUNE_SEEDS)]
            i += len(TUNE_SEEDS)
            g16 = [next((p[1] for p in r["points"] if p[0] >= TUNE_PASSES), r["final"]) for r in rr]
            p6 = [pass_to(r["points"], 1e-6) for r in rr]
            rows.append({"cfg": c, "sampling": sp, "gap16": float(np.median(g16)), "passes_1e-6": p6,
                         "final": float(np.median([r["final"] for r in rr])),
                         "delta_quantiles": rr[0].get("delta_quantiles")})
            print(f"{sp:4s} {json.dumps(c):110s} gap16 {rows[-1]['gap16']:.2e}  to 1e-6 {p6}  "
                  f"final {rows[-1]['final']:.1e}", flush=True)
    save(args.out, {"problem": args.problem, "explore": rows, "passes": args.passes})


def agreement(args):
    """Diagnostic: rate of sign agreement between successive SAGA estimators along the tuned runs of the baselines
    (seed 10, iid batches), averaged over windows of passes; and time per update of every confirmed configuration,
    one process, one thread, 3 passes, all on this node."""
    data = json.loads(OUT.read_text())
    Bn = data["bench"][args.problem]
    setup(args.problem, a9a=args.a9a)
    rows = {}
    for lab, sm in Bn["confirm"].items():
        name, sp = lab.split("|")
        if sp != "iid":
            continue
        r = run((dict(sm["cfg"], trace=1), 10, 30, "iid", True))
        tr = r["trace"]
        win = {}
        for lo, hi in ((1, 4), (4, 8), (8, 16), (16, 30)):
            v = [t[2] for t in tr if lo < t[0] <= hi + 0.01]
            win[f"{lo}-{hi}"] = float(np.mean(v)) if v else None
        t3 = run((sm["cfg"], 10, 3, "iid", False))["us_per_update"]
        rows[name] = {"agreement": win, "us_per_update": t3}
        print(f"{name:26s} agreement by window of passes {json.dumps({k: (None if v is None else round(v, 4)) for k, v in win.items()})}"
              f"  {t3:.0f} us/update", flush=True)
    save(args.out, {"problem": args.problem, "agreement": rows, "host": _hostlabel()})


def traces(args):
    """Three diagnostic runs quoted in the design note (agreement rate and step sizes along the run)."""
    out = {}
    fmt = lambda rows, k: [[round(t[0], 1)] + [float(f"{v:.3g}") for v in t[1:]] for t in rows[::k]]
    setup("digits")
    r = run((dict(kind="rprop", scope="coord", dir="sign", a=0.1, pstar=0.65, trace=1), 0, 40, "iid", True))
    out["digits | A with a=0.1, p*=0.65 | seed 0 | iid"] = fmt(r["trace"], 4)
    r = run((dict(kind="rprop", scope="global", dir="sign", a=0.4, pstar=0.65, trace=1), 0, 40, "iid", True))
    out["digits | step-level global control, sign steps, a=0.4, p*=0.65 | seed 0 | iid"] = fmt(r["trace"], 4)
    setup("soft-axis")
    r = run((dict(PPROP_DEFAULT, trace=1), 10, 100, "perm", True))
    out["soft-axis | B-std default | seed 10 | perm"] = fmt(r["trace"], 8)
    r = run((dict(PPROP_DEFAULT, scope="coord", trace=1), 10, 100, "perm", True))
    out["soft-axis | B-std per coordinate, same factors | seed 10 | perm"] = fmt(r["trace"], 8)
    save(args.out, {"traces": out})


def validate(args):
    """Cross-check of this harness against the stored runs of adam/results/n3_mnist.json (read only): same seed, same
    configuration, first 6 passes; largest relative difference of the gap at the common checkpoints (N3 stores 6
    significant digits)."""
    n3 = json.loads((ROOT / "adam" / "results" / "n3_mnist.json").read_text())["confirm"]
    setup("mnist")
    out = {}
    for lab, kind, extra in (("SAGA", "saga", {}), ("SAGA-Muon [paper rule]", "polar", {}),
                             ("Adam(0.7,0.7)", "adam", {"b1": 0.7, "b2": 0.7}), ("cov-SAGA", "cov", {})):
        if lab not in n3:
            continue
        ref = n3[lab]["runs"][0]
        cfg = dict(kind=kind, **{k: v for k, v in ref["cfg"].items() if k != "delta"}, **extra)
        if kind == "cov":
            cfg["delta"] = ref["cfg"]["delta"] / G["lmax"]
        r = run((cfg, ref["seed"], 6, "iid", True))
        mine = {round(p_[0], 3): p_[1] for p_ in r["points"]}
        diffs = [abs(mine[round(q_[1], 3)] - q_[3]) / abs(q_[3]) for q_ in ref["points"][1:] if round(q_[1], 3) in mine]
        out[lab] = {"cfg": ref["cfg"], "seed": ref["seed"], "checkpoints": len(diffs),
                    "max_relative_difference": float(max(diffs)) if diffs else None}
        print(f"{lab:24s} seed {ref['seed']} {json.dumps(ref['cfg'])}: {len(diffs)} common checkpoints, largest "
              f"relative difference of the gap {out[lab]['max_relative_difference']}", flush=True)
    save(args.out, {"validation": out})


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, separators=(",", ":"))
    os.replace(tmp, path)
    print(f"saved {path.name} ({path.stat().st_size / 1e3:.0f} kB)", flush=True)


def merge(args):
    data = json.loads(OUT.read_text()) if OUT.exists() and not args.fresh else {"bench": {}, "explore": {}}
    for p in args.parts:
        part = json.loads(Path(p).read_text())
        if "validation" in part:
            data["validation"] = part["validation"]
        elif "traces" in part:
            data["traces"] = part["traces"]
        elif "agreement" in part:
            data.setdefault("agreement", {})[part["problem"]] = dict(rows=part["agreement"], host=part["host"])
        elif "explore" in part:
            data["explore"].setdefault(part["problem"], []).extend(part["explore"])
        else:
            tag = part["problem"] + (f"@scaled{part['scale_seed']}" if part.get("scale_seed") is not None else "")
            cur = data["bench"].setdefault(tag, {"tuning": {}, "confirm": {}, "timing": {}})
            for k in ("tuning", "confirm", "timing"):
                cur[k].update(part[k])
            cur.update(setup=part["setup"], passes=part["passes"], host=part["host"])
    for b_ in data["bench"].values():                       # compact: grids keep [varying values..., score]
        for rec in b_["tuning"].values():
            if rec["grid"] and isinstance(rec["grid"][0][0], dict):
                cfgs = [c for c, _ in rec["grid"]]
                vary = [k for k in cfgs[0] if len({json.dumps(c.get(k)) for c in cfgs}) > 1]
                rec["grid_keys"] = vary
                rec["grid"] = [[float(f"{c[k]:.5g}") for k in vary] + [float(f"{sc:.3g}")] for c, sc in rec["grid"]]
                rec["coarse"] = [[float(f"{v:.4g}"), float(f"{sc:.3g}")] for v, sc in rec["coarse"]]
        for sm in b_["confirm"].values():
            mc = sm["median_curve"]
            sm["median_curve"] = [[round(p_, 2), float(f"{v:.3g}")] for i, (p_, v) in enumerate(mc)
                                  if p_ <= 40 or i % 5 == 0 or i == len(mc) - 1]
            for t in TARGETS:
                sm[f"passes_{t:g}"]["per_seed"] = [None if h is None else round(h, 2)
                                                  for h in sm[f"passes_{t:g}"]["per_seed"]]
    save(OUT, data)


def report(args):
    data = json.loads(OUT.read_text())
    f1 = lambda v: "-" if v is None else f"{v:.1f}"
    for tag, B_ in data["bench"].items():
        s = B_["setup"]
        same = data.get("agreement", {}).get(tag, {}).get("rows", {})
        print(f"\n== {tag}: n={s['n']} d={s['d']} K={s['K']} lam={s['lam']:.3g} b={s['b']} metric={s['metric']}, "
              f"target 1e-6, selection after {s.get('tune_passes', TUNE_PASSES):g} passes, confirmation "
              f"{B_['passes']:g} passes; F_ref={s['fref']:.15g} (|grad| {s['reference_gradient_norm']:.1e}); set-up "
              f"seconds: X^TX {s['covariance_seconds']:.3f}, eigh {s['eigh_seconds']:.3f}, "
              f"diag {s['second_moment_seconds']:.3f}; us/upd: "
              f"{'one node (' + data['agreement'][tag]['host'] + '), 3 passes' if same else 'nodes differ between jobs'}")
        print(f"{'method':26s}{'smp':5s}{'cfgs':>4s} {'1e-3':>6s} {'1e-4':>6s} {'1e-6':>6s} {'hit':>4s} "
              f"{'1e-6 per seed':30s}{'final':>9s} {'us/upd':>6s}  selected")
        for sp in ("iid", "perm"):
            for lab, sm in B_["confirm"].items():
                name, sp_ = lab.split("|")
                if sp_ != sp:
                    continue
                tn = B_["tuning"].get(lab, {})
                t6 = sm["passes_1e-06"]
                us = same.get(name, {}).get("us_per_update", B_["timing"].get(name))
                cf = {k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in sm["cfg"].items()
                      if k not in ("kind", "scope", "dir", "beta", "D", "p", "b1", "b2")}
                print(f"{name:26s}{sp:5s}{tn.get('configurations', 0):4d} {f1(sm['passes_0.001']['median']):>6s} "
                      f"{f1(sm['passes_0.0001']['median']):>6s} {f1(t6['median']):>6s} {t6['reached']:>2d}/{t6['of']:<1d} "
                      f"{' '.join(f1(h) for h in t6['per_seed']):30s}{sm['final_median']:9.1e} "
                      f"{'-' if us is None else round(us):>6}  {json.dumps(cf)}{'  EDGE' if tn.get('edge') else ''}")
    for prob, A in data.get("agreement", {}).items():
        print(f"\n== {prob}: rate of sign agreement between successive SAGA estimators (pass-level design: between "
              f"table means at successive checks), seed 10, independent batches, by window of passes")
        for name, r in A["rows"].items():
            print(f"{name:26s} " + "  ".join(f"{k}: {'-' if v is None else format(v, '.3f')}"
                                             for k, v in r["agreement"].items()))
    if data.get("validation"):
        print("\n== cross-check against the stored runs of n3_mnist.json (same seed and configuration, 6 passes)")
        for lab, v in data["validation"].items():
            print(f"{lab:24s} seed {v['seed']} {json.dumps(v['cfg'])}: {v['checkpoints']} checkpoints, largest relative "
                  f"difference of the gap {v['max_relative_difference']:.1e}")
    for lab, rows in data.get("traces", {}).items():
        print(f"\n== trace: {lab}: passes, metric, agreement rate since the previous row's checkpoint, step sizes "
              f"(times s_j: 5 %, 50 %, 95 % quantiles, or the scalar)")
        for t in rows:
            print("   " + "  ".join(f"{v:9.3g}" for v in t))
    for prob, rows in data.get("explore", {}).items():
        print(f"\n== exploration on {prob} (tuning seeds {TUNE_SEEDS}, 40 passes): gap after 16 passes, passes to 1e-6 "
              f"per seed, gap after 40 passes")
        for r in rows:
            c = {k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in r["cfg"].items() if k != "kind"}
            print(f"{r['sampling']:5s}{r['cfg']['kind']:6s}{json.dumps(c):100s} {r['gap16']:.2e}  "
                  f"{r['passes_1e-6']}  {r['final']:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("explore", "bench", "merge", "report", "agreement", "traces", "validate"))
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--problem", default="mnist")
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", default="/tmp/adam-study/design-coord/part.json")
    ap.add_argument("--methods", default="")
    ap.add_argument("--samplings", default="iid,perm")
    ap.add_argument("--passes", type=float, default=65)
    ap.add_argument("--a9a", default=None)
    ap.add_argument("--scale-seed", type=int, default=None)
    ap.add_argument("--extra", default="")
    ap.add_argument("--preset", default="r1")
    ap.add_argument("--tune-passes", type=float, default=TUNE_PASSES)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--defaults-only", action="store_true")
    ap.add_argument("--fixed", default=None)
    args = ap.parse_args()
    {"explore": explore, "bench": bench, "merge": merge, "report": report, "agreement": agreement,
     "traces": traces, "validate": validate}[args.cmd](args)


if __name__ == "__main__":
    main()
