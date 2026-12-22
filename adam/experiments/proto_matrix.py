#!/usr/bin/env python3
"""Design "matrix" of the Adam study: table methods for matrix parameters (ridge softmax, multi-output least squares).

One loop, one SAGA table (the n x K residuals; omega = mean + lam W + (R_new - R_old)^T X_B / |B|), and three choices:
  order   'iid'  : batches of b distinct indices drawn independently (for MNIST: the paper's stream, as n3_mnist.py);
          'perm' : a fresh permutation per pass, cut into consecutive batches (the last one may be shorter);
  metric  'id' (SAGA), 'std' (diag(X^T X / n) + delta), 'diagG' ((mean of the squared per-sample gradients at the
          table + delta)^p, refreshed once per pass: the best diagonal table method of note N3), 'cov' (X^T X / n +
          delta I, dense, fixed), 'covr' (rank-r randomized approximation of it from a uniform subsample of m rows,
          tail treated as zero, fixed), 'tab' / 'tabr' (the curvature-weighted covariance read off the table,
          S_w = (1/n) sum_i w_i x_i x_i^T + delta I with w_i = 1 - |p_i|^2 = tr(diag(p_i) - p_i p_i^T) from the table
          probabilities p_i, dense or rank r, from an importance subsample of m rows drawn with probability
          proportional to w_i, refreshed once per pass), 'blkr' (one rank-r metric per class, weights
          p_ik (1 - p_ik): the block-diagonal Gauss-Newton metric);
  step    'lin'   : W <- W - lr omega M (constant lr);
          'polar' : W <- W - lr_t polar(omega M^(1/2)) M^(1/2), lr_t = lr q^(passes of updates) (the SAGA-Muon recipe
                    in the coordinates of the metric; metric 'id' is the recipe of the paper);
          'auto'  : the same with lr_t multiplied after every step by exp(gamma c_t), c_t = <U_t, U_{t-1}> / rank
                    (cosine between successive polar factors): no schedule;
          'hyper' : the same with c_t = <omega_t M^(1/2), U_{t-1}> / |omega_t M^(1/2)|_* (nuclear norm): the
                    normalized hypergradient of the step length, unbiased in sign thanks to the table.
Softmax steps live on the gauge subspace 1^T W = 0 (polar factor on it, as n3_mnist.py; per-class metrics are
projected). Passes count component gradients; the full gradient that fills the table is the first pass.

Benchmarks: mnist (the paper's, b = 128, objective gap, F_ref of note N3; `ref` recomputes it), digits (sklearn, pixels
/ 16, b = 4, reference by L-BFGS at start), usps (LIBSVM usps, training part, read from adam/data/usps.npz, a file
fetched by another agent of the study; b = 16, reference by L-BFGS at start), soft-cond / ls-cond / soft-axis /
ls-axis (instances of the SAGA-to-Muon paper through muon/experiments/common.py, read only; b = 1, relative squared
distance to the exact minimizer).
Protocol (every family the same): scan (lr = base 4^k, k = -4..4, 4 passes, seed 0, per value of the second
parameter) -> grid of ratio 2 (5 lr around the scan's best, per value of the second parameter), tuning seeds 0 and 1,
score = median value after 16 passes -> up to 2 extensions if the best sits at an edge -> refinement (lr x 2^(+-1/2);
second parameter one half-step each side: delta x 10^(+-1/2), q +- 0.075, gamma x 3^(+-1/2)) -> the selected configuration on seeds 10..14 for the full budget.

Usage (repository root):
  python3 adam/experiments/proto_matrix.py job --bench mnist --group A --workers N   # part file in adam/results/
      runs behind the note: mnist x groups A B C D1 D2 E1 FIX, and C16 with --b 16; digits x S (also --b 16);
      soft-cond ls-cond soft-axis ls-axis x S; usps x U (also --b 128); digits, usps and the four instances again
      with --rule target (score = passes to the target on the tuning seeds instead of the value after 16 passes)
  python3 adam/experiments/proto_matrix.py merge       # parts -> adam/results/proto_matrix.json (parts deleted)
  python3 adam/experiments/proto_matrix.py report      # prints every number of paper/adam/notes/design_matrix.md
  python3 adam/experiments/proto_matrix.py timing      # one process: time per update, set-up and refresh costs
  python3 adam/experiments/proto_matrix.py ref         # recompute F_ref of MNIST by L-BFGS (3 minutes)
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "adam" / "results"
OUT = RES / "proto_matrix.json"
MNIST = ROOT / "_scratch" / "neurips_review" / "repro" / "data" / "mnist.npz"
MNIST_FREF = 0.26721768066989693          # note N3 (L-BFGS-B, certificate 1.34e-11); `ref` recomputes it
TUNE_SEEDS, SEEDS = (0, 1), (10, 11, 12, 13, 14)
MARK, TARGET = 16.0, 1e-6
RULE = ["mark"]          # 'mark': score = value after 16 passes; 'target': score = passes to the target (full budget)
G = {}


# ------------------------------------------------------------------ problems
def softmax_rows(Z):
    P = Z - Z.max(axis=1, keepdims=True)
    np.exp(P, out=P)
    P /= P.sum(axis=1, keepdims=True)
    return P


class Prob:
    def __init__(self, name, X, y, K, lam, loss, b, passes, fref=None, wstar=None, fine=True):
        self.name, self.X, self.K, self.lam, self.loss, self.b = name, np.ascontiguousarray(X), K, lam, loss, b
        self.n, self.d = X.shape
        self.passes, self.fine = passes, fine
        if loss == "softmax":
            self.y = np.asarray(y, dtype=np.int64)
            self.onehot = np.eye(K)[self.y]
            Q = np.linalg.qr(np.eye(K) - 1.0 / K)[0][:, :K - 1]
            self.Q = Q                                    # orthonormal basis of the gauge subspace
        else:
            self.Y = np.asarray(y, dtype=float)
        self.fref, self.wstar = fref, wstar
        self.floor = 0.0                                  # resolution of the reference (scores are clamped to it)
        self.cost = {}

    def resid(self, Z, idx=None):
        if self.loss == "softmax":
            P = softmax_rows(Z)
            P -= self.onehot if idx is None else self.onehot[idx]
            return P
        return Z - (self.Y if idx is None else self.Y[idx])

    def objective(self, W):
        Z = self.X @ W.T
        if self.loss == "softmax":
            m = Z.max(axis=1)
            lse = np.log(np.exp(Z - m[:, None]).sum(axis=1)) + m
            v = (lse - Z[np.arange(self.n), self.y]).mean()
        else:
            v = 0.5 * ((Z - self.Y) ** 2).sum() / self.n
        return float(v + 0.5 * self.lam * np.vdot(W, W))

    def value(self, W):
        if self.wstar is not None:
            return float(np.sum((W - self.wstar) ** 2) / np.sum(self.wstar ** 2))
        return self.objective(W) - self.fref

    def grad(self, W):
        return self.resid(self.X @ W.T).T @ self.X / self.n + self.lam * W

    def weights(self, R, per_class=False):
        """Curvature weights read off the table: softmax p_i = r_i + e_{y_i}; least squares: one."""
        if self.loss != "softmax":
            return np.ones((self.n, self.K)) if per_class else np.ones(self.n)
        P = R + self.onehot
        return P * (1.0 - P) if per_class else 1.0 - np.einsum("ij,ij->i", P, P)

    def polar(self, M, nuc=False):
        """Polar factor (on the gauge subspace for softmax); with nuc=True also the nuclear norm of M there."""
        if self.loss == "softmax":
            U, s, Vt = np.linalg.svd(self.Q.T @ M, full_matrices=False)
            k = int(np.count_nonzero(s > 1e-15 * s[0]))
            out = self.Q @ (U[:, :k] @ Vt[:k])
        else:
            U, s, Vt = np.linalg.svd(M, full_matrices=False)
            k = int(np.count_nonzero(s > 1e-15 * s[0]))
            out = U[:, :k] @ Vt[:k]
        return (out, float(s.sum())) if nuc else out


def lbfgs_ref(P, maxiter=4000):
    from scipy.optimize import minimize

    def fg(flat):
        W = flat.reshape(P.K, P.d)
        return P.objective(W), P.grad(W).ravel()
    sol = minimize(fg, np.zeros(P.K * P.d), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": maxiter, "maxcor": 20, "maxfun": 3 * maxiter})
    W = sol.x.reshape(P.K, P.d)
    if P.loss == "softmax":
        W = W - W.mean(axis=0, keepdims=True)
    g = float(np.linalg.norm(P.grad(W)))
    return P.objective(W), g * g / (2 * P.lam), int(sol.nit)


def load(bench):
    if bench == "mnist":
        with np.load(MNIST) as dd:
            y = dd["y_train"].astype(np.int64)
            X = dd["x_train"].reshape(len(y), -1).astype(np.float64)
        X /= 255.0
        P = Prob("mnist", X, y, 10, 1e-4, "softmax", 128, 65, fref=MNIST_FREF, fine=os.environ.get("PM_FINE", "1") == "1")
        P.floor = 2.7e-11                                 # twice the certificate of F_ref
        return P
    if bench == "digits":
        from sklearn.datasets import load_digits
        dg = load_digits()
        P = Prob("digits", dg.data.astype(float) / 16.0, dg.target, 10, 1e-4, "softmax", 4, 65)
        P.fref, cert, its = lbfgs_ref(P)
        P.cost["reference"] = {"objective": P.fref, "gap_certificate": cert, "lbfgs_iterations": its}
        P.floor = 2 * cert
        return P
    if bench == "usps":
        # LIBSVM "usps" (training part, 7291 x 256, features in [-1, 1] as distributed, no preprocessing). The file
        # adam/data/usps.npz was fetched by another agent of the study (its field "source" holds the URL); it is
        # read as plain arrays. Batch 16 = about the same number of updates per pass as MNIST at 128 (set a priori).
        with np.load(ROOT / "adam" / "data" / "usps.npz", allow_pickle=False) as dd:
            X, y = dd["X"].astype(np.float64), dd["y"].astype(np.int64)
        P = Prob("usps", X, y, 10, 1e-4, "softmax", 16, 65)
        P.fref, cert, its = lbfgs_ref(P, maxiter=30000)
        P.cost["reference"] = {"objective": P.fref, "gap_certificate": cert, "lbfgs_iterations": its}
        P.floor = 2 * cert
        return P
    sys.path[:0] = [str(ROOT / "muon"), str(ROOT / "muon" / "experiments")]
    import common as C                              # muon/experiments/common.py (read only)
    loss = "softmax" if bench.startswith("soft") else "ls"
    kw = dict(loss=loss, n=200, d=40, K=8, kappa=1e4, alpha=2.0, seed=0)
    if bench.endswith("axis"):
        kw["rotate"] = False
    pr = C.problem(C.spec(**kw))
    P = Prob(bench, pr.X, pr.y, pr.K, pr.lam, loss, 1, 100, wstar=np.array(pr.W_star))
    W = np.random.default_rng(1).standard_normal((P.K, P.d))
    assert np.allclose(P.grad(W), pr.grad(W), rtol=1e-9, atol=1e-12), "gradient differs from muon/lab"
    assert np.linalg.norm(P.grad(P.wstar)) < 1e-8
    return P


# ------------------------------------------------------------------ metrics
def rand_eig(Xs, scale, r, rng, iters=1):
    """Top-r eigenpairs of scale * Xs^T Xs by randomized subspace iteration (oversampling 8)."""
    k = min(r + 8, Xs.shape[1], Xs.shape[0])
    Q = np.linalg.qr(Xs.T @ (Xs @ rng.standard_normal((Xs.shape[1], k))))[0]
    for _ in range(iters):
        Q = np.linalg.qr(Xs.T @ (Xs @ Q))[0]
    Bm = Xs @ Q
    h, U = np.linalg.eigh(Bm.T @ Bm)
    r = min(r, k)
    return Q @ U[:, ::-1][:, :r], np.maximum(h[::-1][:r], 0.0) * scale


class Metric:
    """Right metric M (d x d, or one per class): apply(G) = G M, half(G) = G M^(1/2)."""

    def __init__(self, P, fam, cfg, rng, need_half):
        self.P, self.kind, self.rng, self.need_half = P, fam["metric"], rng, need_half
        self.delta, self.r, self.m, self.p = cfg.get("delta", 0.0), fam.get("r"), fam.get("m"), fam.get("p", 1.0)
        self.table = self.kind in ("tab", "tabr", "blkr", "diagG")
        self.t_refresh, self.n_refresh = 0.0, 0

    def _dense(self, S):
        h, V = np.linalg.eigh(S)
        self._dense_eig(np.maximum(h, 0.0), V)

    def _dense_eig(self, h, V):
        self.Minv = (V / (h + self.delta)) @ V.T
        if self.need_half:
            self.Mhalf = (V / np.sqrt(h + self.delta)) @ V.T

    def _low(self, V, h):
        self.V, self.c1, self.c2 = V, h / (h + self.delta), 1.0 - np.sqrt(self.delta / (h + self.delta))

    def _sub(self, w):
        """Rows drawn with probability proportional to w (all rows, weighted, if m is None) and the scale."""
        P = self.P
        if self.m is None or self.m >= P.n:
            return P.X * np.sqrt(w)[:, None], 1.0 / P.n
        idx = self.rng.choice(P.n, self.m, p=w / w.sum())
        return P.X[idx], float(w.mean()) / self.m

    def setup(self, R):
        t0 = time.perf_counter()
        P, k = self.P, self.kind
        if k == "std":
            self.Dinv = 1.0 / (np.einsum("ij,ij->j", P.X, P.X) / P.n + self.delta)
        elif k == "cov":
            self._dense_eig(*G["cov_eig"])            # eigendecomposition of X^T X / n: P.cost['cov_setup_s']
        elif k == "covr":
            Xs, sc = self._sub(np.ones(P.n))
            self._low(*rand_eig(Xs, sc, self.r, self.rng))
        elif k == "diagG":
            self.Dsum = (R * R).T @ G["X2"]
        if self.table:
            self.refresh(R, timed=False)
        return time.perf_counter() - t0

    def refresh(self, R, timed=True):
        t0 = time.perf_counter()
        P, k = self.P, self.kind
        if k == "diagG":
            self.Dinv = 1.0 / (self.Dsum / P.n + self.delta) ** self.p
        elif k in ("tab", "tabr"):
            Xs, sc = self._sub(np.maximum(P.weights(R), 1e-300))
            if k == "tab":
                self._dense(sc * (Xs.T @ Xs))
            else:
                self._low(*rand_eig(Xs, sc, self.r, self.rng))
        elif k == "blkr":
            Wk = np.maximum(P.weights(R, per_class=True), 1e-300)
            Vs, hs = [], []
            for j in range(P.K):
                Xs, sc = self._sub(Wk[:, j])
                V, h = rand_eig(Xs, sc, self.r, self.rng)
                Vs.append(V)
                hs.append(h)
            h = np.array(hs)
            self.Vk, self.c1k = np.array(Vs), h / (h + self.delta)
        if timed:
            self.t_refresh += time.perf_counter() - t0
            self.n_refresh += 1

    def apply(self, Gm):
        k = self.kind
        if k == "id":
            return Gm
        if k in ("std", "diagG"):
            return Gm * self.Dinv
        if k in ("cov", "tab"):
            return Gm @ self.Minv
        if k in ("covr", "tabr"):
            return (Gm - ((Gm @ self.V) * self.c1) @ self.V.T) / self.delta
        T = np.einsum("kd,kdr->kr", Gm, self.Vk) * self.c1k
        return (Gm - np.einsum("kr,kdr->kd", T, self.Vk)) / self.delta

    def half(self, Gm):
        k = self.kind
        if k == "id":
            return Gm
        if k == "std":
            return Gm * np.sqrt(self.Dinv)
        if k in ("cov", "tab"):
            return Gm @ self.Mhalf
        if k in ("covr", "tabr"):
            return (Gm - ((Gm @ self.V) * self.c2) @ self.V.T) / np.sqrt(self.delta)
        raise ValueError(k)


# ------------------------------------------------------------------ the loop
def run(fam, cfg, seed, passes, early=True, stop=False):
    P = G["P"]
    X, n, d, K, lam, b = P.X, P.n, P.d, P.K, P.lam, P.b
    perm_order, step = fam["order"] == "perm", fam["step"]
    ss = np.random.SeedSequence(seed).spawn(2)
    draw, rng_m = np.random.default_rng(ss[0]), np.random.default_rng(ss[1])
    W = np.zeros((K, d))
    R = P.resid(X @ W.T)
    mean = R.T @ X / n
    met = Metric(P, fam, cfg, rng_m, step != "lin")
    t_setup = met.setup(R)
    soft, diagG = P.loss == "softmax", fam["metric"] == "diagG"
    center = soft and fam["metric"] in ("diagG", "blkr")
    lr, q, gamma = cfg["lr"], cfg.get("q", 1.0), cfg.get("gamma", 0.0)
    period = round(n / b)
    u_mark = int((MARK * n - n) // b)
    rank = min(K - 1 if soft else K, d)
    v0 = P.value(W)
    pts, mark, status = [[1.0, v0]], None, "complete"
    grads, steps, ck = n, 0, 1.5 * n
    perm, ptr, Uprev = None, n, None
    loop_t, t0 = 0.0, time.perf_counter()
    while True:
        if perm_order:
            if ptr >= n:
                perm, ptr = draw.permutation(n), 0
            idx = perm[ptr:ptr + b]
            ptr += b
        else:
            idx = draw.choice(n, b, replace=False, shuffle=False)
        nb = len(idx)
        if grads + nb > passes * n:
            break
        Xb = X[idx]
        cur = P.resid(Xb @ W.T, idx)
        old = R[idx]
        dlt = (cur - old).T @ Xb
        omega = mean + lam * W + dlt / nb
        if step == "lin":
            S = lr * met.apply(omega)
        elif step == "hyper":                  # normalized hypergradient: <whitened estimator, previous direction>
            Wh = met.half(omega)
            U, nuc = P.polar(Wh, nuc=True)
            if Uprev is not None and nuc > 0:
                lr *= np.exp(gamma * float(np.vdot(Wh, Uprev)) / nuc)
            Uprev = U
            S = lr * met.half(U)
        else:
            U = P.polar(met.half(omega))
            if step == "polar":
                S = (lr * q ** ((grads - n) / n)) * met.half(U)
            else:
                if Uprev is not None:
                    lr *= np.exp(gamma * float(np.vdot(U, Uprev)) / rank)
                Uprev = U
                S = lr * met.half(U)
        if center:
            S = S - S.mean(axis=0, keepdims=True)
        if diagG:
            Xb2 = G["X2"][idx]
            met.Dsum += (cur * cur - old * old).T @ Xb2
        mean += dlt / n
        R[idx] = cur
        W -= S
        steps += 1
        grads += nb
        end_pass = ptr >= n if perm_order else steps % period == 0
        at_mark = grads == MARK * n if perm_order else steps == u_mark
        if (end_pass and met.table) or at_mark or grads >= ck:
            loop_t += time.perf_counter() - t0
            if end_pass and met.table:
                met.refresh(R)
            if at_mark or grads >= ck:
                v = P.value(W)
                if at_mark:
                    mark = v
                if grads >= ck:
                    pts.append([grads / n, v])
                    while grads >= ck:
                        ck += n / 2 if (P.fine or ck < 8 * n) else n
                if not np.isfinite(v) or v > 10 * max(v0, 1.0):
                    status = "diverged"
                    break
                if early and mark is not None and passes <= MARK:
                    break
                if stop and v <= TARGET:
                    break
            t0 = time.perf_counter()
    if status == "complete" and pts[-1][0] != grads / n:
        pts.append([grads / n, P.value(W) if not (early and passes <= MARK and mark is not None) else mark])
    if status == "diverged" and mark is None:
        mark = float("inf")
    hit = next((p[0] for p in pts if p[1] <= TARGET), None)
    return {"pts": pts, "mark": mark, "status": status, "hit": hit, "final": pts[-1][1], "steps": steps,
            "sec_upd": loop_t / max(steps, 1), "sec_setup": t_setup,
            "sec_refresh": met.t_refresh / max(met.n_refresh, 1)}


def task(t):
    fam, cfg, seed, passes = t[:4]
    try:
        with np.errstate(all="ignore"):
            r = run(FAMILIES[fam], cfg, seed, passes, stop=len(t) > 4)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as e:
        r = {"pts": [], "mark": float("inf"), "status": "error: " + type(e).__name__, "hit": None,
             "final": float("inf"), "steps": 0, "sec_upd": 0.0, "sec_setup": 0.0, "sec_refresh": 0.0}
    return r


# ------------------------------------------------------------------ families
def _fam(metric, step, order, **kw):
    d = dict(metric=metric, step=step, order=order)
    d.update(kw)
    return d


DELTAS = {"std": (1e-4, 1e-3, 1e-2, 1e-1, 1.0), "diagG": (1e-10, 1e-8, 1e-6, 1e-4, 1e-2),
          "cov": (1e-3, 1e-2, 1e-1, 1.0, 10.0)}
DELTAS_SMALL = {"std": (1e-7, 1e-6, 1e-5, 1e-4, 1e-3), "diagG": (1e-10, 1e-8, 1e-6, 1e-4, 1e-2),
                "cov": (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)}
QS, GAMMAS = (0.3, 0.45, 0.6, 0.75, 0.9), (0.01, 0.03, 0.1, 0.3, 1.0)   # five values of every second parameter
FAMILIES = {}
for _o in ("iid", "perm"):
    FAMILIES[f"SAGA/{_o}"] = _fam("id", "lin", _o)
    FAMILIES[f"SAGA-Muon/{_o}"] = _fam("id", "polar", _o)
    FAMILIES[f"std-SAGA/{_o}"] = _fam("std", "lin", _o)
    FAMILIES[f"diagG-SAGA-p0.5/{_o}"] = _fam("diagG", "lin", _o, p=0.5)
    FAMILIES[f"cov-SAGA/{_o}"] = _fam("cov", "lin", _o)
    FAMILIES[f"cov-Muon/{_o}"] = _fam("cov", "polar", _o, parent=f"cov-SAGA/{_o}")
    FAMILIES[f"tab-SAGA/{_o}"] = _fam("tab", "lin", _o, m=4000)
    for _r in (8, 32, 128):
        FAMILIES[f"cov{_r}-SAGA/{_o}"] = _fam("covr", "lin", _o, r=_r, m=4000)
        FAMILIES[f"cov{_r}-Muon/{_o}"] = _fam("covr", "polar", _o, r=_r, m=4000, parent=f"cov{_r}-SAGA/{_o}")
        FAMILIES[f"tab{_r}-SAGA/{_o}"] = _fam("tabr", "lin", _o, r=_r, m=4000)
        FAMILIES[f"cov{_r}-auto/{_o}"] = _fam("covr", "auto", _o, r=_r, m=4000, parent=f"cov{_r}-SAGA/{_o}")
    FAMILIES[f"blk16-SAGA/{_o}"] = _fam("blkr", "lin", _o, r=16, m=2000)
    FAMILIES[f"tab32-Muon/{_o}"] = _fam("tabr", "polar", _o, r=32, m=4000, parent=f"tab32-SAGA/{_o}")
    FAMILIES[f"tab32-auto/{_o}"] = _fam("tabr", "auto", _o, r=32, m=4000, parent=f"tab32-SAGA/{_o}")
    FAMILIES[f"cov-auto/{_o}"] = _fam("cov", "auto", _o, parent=f"cov-SAGA/{_o}")
    FAMILIES[f"Muon-auto/{_o}"] = _fam("id", "auto", _o)
    # second automatic rule, added after 'auto' failed at b = 1 and b = 4 (see the note): lr multiplied by
    # exp(gamma <omega M^(1/2), U_{t-1}> / |omega M^(1/2)|_*), the normalized hypergradient of the step length
    FAMILIES[f"Muon-hyper/{_o}"] = _fam("id", "hyper", _o)
    FAMILIES[f"cov-hyper/{_o}"] = _fam("cov", "hyper", _o, parent=f"cov-SAGA/{_o}")
    FAMILIES[f"cov8-hyper/{_o}"] = _fam("covr", "hyper", _o, r=8, m=4000, parent=f"cov8-SAGA/{_o}")
    FAMILIES[f"cov-hyper@1/{_o}"] = _fam("cov", "hyper", _o, fixed={"delta": 1.0})
    FAMILIES[f"cov32-hyper@1/{_o}"] = _fam("covr", "hyper", _o, r=32, m=4000, fixed={"delta": 1.0})
    # post hoc (group E, after groups A-D): polar steps with a damping of their own instead of the one selected for
    # the linear step in the same metric (a third tuning axis explored by hand: not an equal-budget comparison)
    for _dl in (0.1, 0.01):
        FAMILIES[f"cov-Muon@{_dl:g}/{_o}"] = _fam("cov", "polar", _o, fixed={"delta": _dl})
        FAMILIES[f"cov32-Muon@{_dl:g}/{_o}"] = _fam("covr", "polar", _o, r=32, m=4000, fixed={"delta": _dl})
    for _dl in (1.0, 0.1):
        FAMILIES[f"cov32-auto@{_dl:g}/{_o}"] = _fam("covr", "auto", _o, r=32, m=4000, fixed={"delta": _dl})
# rules selected elsewhere, rerun in this harness (group FIX): the paper's and note N3's selections
FIXED = {"SAGA/iid [paper rule]": ("SAGA/iid", {"lr": 1.25}),
         "SAGA-Muon/iid [paper rule]": ("SAGA-Muon/iid", {"lr": 0.04, "q": 0.85}),
         "SAGA-Muon/iid [N3 rule]": ("SAGA-Muon/iid", {"lr": 0.22627416997969524, "q": 0.75}),
         "cov-SAGA/iid [N3 rule]": ("cov-SAGA/iid", {"lr": 8.192, "delta": 1.6}),
         "cov-Muon/iid [N3 rule]": ("cov-Muon/iid", {"lr": 0.05656854249492381, "q": 0.85, "delta": 1.6})}
for _l, (_f, _c) in FIXED.items():
    FAMILIES[_l] = FAMILIES[_f]
GROUPS = {
    "A": ["SAGA", "SAGA-Muon", "std-SAGA", "diagG-SAGA-p0.5"],
    "B": ["cov-SAGA", "cov-Muon", "cov-auto"],
    "C": ["tab32-SAGA", "tab32-Muon", "cov32-SAGA", "cov32-Muon", "tab32-auto"],
    "D1": ["tab-SAGA", "tab8-SAGA"],
    "D2": ["Muon-auto", "cov8-SAGA", "cov8-Muon", "cov8-auto"],
    "D3": ["blk16-SAGA"],
    "H": ["cov32-hyper@1", "cov-hyper@1", "Muon-hyper"],
    "SH": ["cov-SAGA", "cov-hyper", "cov8-SAGA", "cov8-hyper", "Muon-hyper"],
    "C16": ["cov32-SAGA", "cov32-Muon", "cov32-auto"],       # MNIST at another batch size (--b 16)
    "E1": ["cov32-Muon@0.1", "cov32-Muon@0.01", "cov32-auto@1", "cov32-auto@0.1"],
    "E2": ["cov128-SAGA", "cov128-Muon", "cov-Muon@0.1"],
    "T": ["SAGA", "cov-SAGA", "cov-Muon"],                 # test of the pipeline
    "U": ["SAGA", "SAGA-Muon", "std-SAGA", "diagG-SAGA-p0.5", "cov-SAGA", "cov-Muon", "cov-auto",
          "cov32-SAGA", "cov32-Muon", "cov32-auto"],                                   # USPS
    "S": ["SAGA", "SAGA-Muon", "std-SAGA", "diagG-SAGA-p0.5", "cov-SAGA", "cov-Muon", "tab-SAGA", "tab8-SAGA",
          "cov8-SAGA", "cov8-Muon", "cov8-auto", "cov-auto", "Muon-auto"],
}


def second(fam):
    """Name and values of the second tuning parameter of a family (None for one-parameter families)."""
    f = FAMILIES[fam]
    if f["step"] == "polar":
        return "q", QS
    if f["step"] in ("auto", "hyper"):
        return "gamma", GAMMAS
    if f["metric"] == "id":
        return None, (None,)
    tab = DELTAS if G["P"].name in ("mnist", "digits", "usps") else DELTAS_SMALL   # paper instances: lam = 5e-5
    return "delta", tab.get(f["metric"], tab["cov"])


def mk(fam, lr, val, inherited):
    c = {"lr": float(lr)}
    name, _ = second(fam)
    if name:
        c[name] = float(val)
    c.update(inherited.get(fam, {}))
    return c


def half_steps(name, v):
    if name == "q":
        return [x for x in (round(v - 0.075, 3), round(v + 0.075, 3)) if 0.1 < x < 0.999]
    return [v / 10 ** 0.5, v * 10 ** 0.5] if name == "delta" else [v / 3 ** 0.5, v * 3 ** 0.5]


def tune(fams, pool, log, preset=None):
    """Scan, ratio-2 grid, extensions, sqrt-2 refinement; returns {family: record}. With preset = {label: cfg} the
    tuning is skipped and the given configurations are confirmed (rules selected elsewhere, group FIX)."""
    P = G["P"]
    inherited, rec = {}, {}
    waves = [[f for f in fams if "parent" not in FAMILIES[f]], [f for f in fams if "parent" in FAMILIES[f]]]
    if preset:
        waves = []
        rec = {f: {"tuning": [], "scan": [], "selected": dict(preset[f]), "n_configs": 0, "score": None} for f in fams}
    for wave in waves:
        if not wave:
            continue
        for f in wave:
            par = FAMILIES[f].get("parent")
            if par:
                inherited[f] = {"delta": rec[par]["selected"]["delta"]}
            if "fixed" in FAMILIES[f]:
                inherited[f] = dict(FAMILIES[f]["fixed"])
            rec[f] = {"tuning": [], "scan": []}

        def evaluate(cfgs, passes, seeds):
            if RULE[0] == "target" and passes >= MARK:        # full-budget runs stopped at the target
                tasks = [(f, c, s, P.passes, "stop") for f, c in cfgs for s in seeds]
            else:
                tasks = [(f, c, s, passes) for f, c in cfgs for s in seeds]
            out = pool.map(task, tasks, chunksize=1)
            res = {}
            for t, r in zip(tasks, out):
                if len(t) > 4:                                # passes to the target; a miss is penalized (as N2)
                    fin = r["final"] if r["status"] == "complete" and np.isfinite(r["final"]) else float("inf")
                    val = r["hit"] if r["hit"] is not None else P.passes * (1 + max(0.0, np.log10(fin / TARGET)))
                else:
                    val = r["mark"] if passes >= MARK else r["final"]
                res.setdefault((t[0], json.dumps(t[1], sort_keys=True)), []).append(val)
            return res

        # scan
        cfgs = []
        for f in wave:
            base = 1.0 if FAMILIES[f]["step"] == "lin" else 0.02
            for v in second(f)[1]:
                cfgs += [(f, mk(f, base * 4.0 ** k, v, inherited)) for k in range(-4, 5)]
        res = evaluate(cfgs, 4.0, (0,))
        centre = {}
        for f, c in cfgs:
            val = res[(f, json.dumps(c, sort_keys=True))][0]
            val = val if np.isfinite(val) else float("inf")
            key = (f, c.get(second(f)[0]) if second(f)[0] else None)
            rec[f]["scan"].append([c, val])
            if key not in centre or val < centre[key][1]:
                centre[key] = (c["lr"], val)
        log(f"scan done: {len(cfgs)} runs")

        def full(cfgs):
            res = evaluate(cfgs, MARK, TUNE_SEEDS)
            for f, c in cfgs:
                vals = [v if v is not None and np.isfinite(v) else float("inf") for v in
                        res[(f, json.dumps(c, sort_keys=True))]]
                rec[f]["tuning"].append([c, max(float(np.median(vals)), P.floor if RULE[0] == "mark" else 0.0)])

        def best(f):
            return min(rec[f]["tuning"], key=lambda t: t[1])[0]

        def have(f, c):
            return any(all(abs(t[0][k] - c[k]) <= 1e-9 * abs(c[k]) for k in c) for t in rec[f]["tuning"])

        full([(f, mk(f, centre[(f, v if second(f)[0] else None)][0] * 2.0 ** k, v, inherited))
              for f in wave for v in second(f)[1] for k in range(-2, 3)])
        log("grid done")
        for _ in range(2):                                   # extensions at an edge (lr, then second parameter)
            cfgs = []
            for f in wave:
                name, vals = second(f)
                bc = best(f)
                same = sorted(t[0]["lr"] for t in rec[f]["tuning"] if not name or t[0][name] == bc[name])
                if bc["lr"] == same[0]:
                    cfgs += [(f, dict(bc, lr=bc["lr"] / 2 ** k)) for k in (1, 2)]
                elif bc["lr"] == same[-1]:
                    cfgs += [(f, dict(bc, lr=bc["lr"] * 2 ** k)) for k in (1, 2)]
                if name in ("delta", "gamma"):
                    allv = sorted({t[0][name] for t in rec[f]["tuning"]})
                    ratio = 10.0 if name == "delta" else 3.0
                    if bc[name] in (allv[0], allv[-1]):
                        nv = bc[name] / ratio if bc[name] == allv[0] else bc[name] * ratio
                        cfgs += [(f, dict(bc, lr=bc["lr"] * 2.0 ** k, **{name: nv})) for k in range(-2, 3)]
            cfgs = [(f, c) for f, c in cfgs if not have(f, c)]
            if not cfgs:
                break
            full(cfgs)
            log(f"extension done: {len(cfgs)} configurations")
        cfgs = []
        for f in wave:                                       # refinement
            name, _ = second(f)
            bc = best(f)
            cfgs += [(f, dict(bc, lr=bc["lr"] * s)) for s in (2 ** -0.5, 2 ** 0.5)]
            if name:
                cfgs += [(f, dict(bc, **{name: v})) for v in half_steps(name, bc[name])]
        full([(f, c) for f, c in cfgs if not have(f, c)])
        for f in wave:
            rec[f]["selected"] = best(f)
            rec[f]["n_configs"] = len(rec[f]["tuning"])
            rec[f]["score"] = min(t[1] for t in rec[f]["tuning"])
            log(f"{f}: selected {rec[f]['selected']} score {rec[f]['score']:.3g} ({rec[f]['n_configs']} configs)")
    # confirmation
    tasks = [(f, rec[f]["selected"], s, P.passes) for f in fams for s in SEEDS]
    out = pool.map(task, tasks, chunksize=1)
    for (f, c, s, _), r in zip(tasks, out):
        rec[f].setdefault("runs", []).append(r)
    for f in fams:
        runs = rec[f].pop("runs")
        hits = [r["hit"] for r in runs]
        ok = [h for h in hits if h is not None]
        L = min(len(r["pts"]) for r in runs)
        rec[f]["confirm"] = {
            "passes_to_target": hits, "reached": len(ok),
            "median_passes": float(np.median(ok)) if len(ok) >= 3 else None,
            "final_median": float(np.median([r["final"] for r in runs])),
            "status": [r["status"] for r in runs],
            "us_per_update": 1e6 * float(np.median([r["sec_upd"] for r in runs])),
            "setup_s": float(np.median([r["sec_setup"] for r in runs])),
            "refresh_s": float(np.median([r["sec_refresh"] for r in runs])),
            "trace": [[runs[0]["pts"][i][0], float(f"{np.median([r['pts'][i][1] for r in runs]):.4g}")]
                      for i in range(L)]}
        tr = rec[f]["confirm"]["trace"]
        rec[f]["confirm"]["trace"] = [p for p in tr if p[0] <= 8 or abs(p[0] - round(p[0])) < 0.01 or p is tr[-1]]
        rec[f]["scan"] = len(rec[f]["scan"])
        name = second(f)[0]
        rec[f]["tuning_columns"] = ["lr", name, "median value after 16 passes (tuning seeds)" if RULE[0] == "mark"
                                    else "median passes to the target, misses penalized (tuning seeds)"]
        rec[f]["tuning"] = [[float(f"{c['lr']:.5g}"), float(f"{c[name]:.5g}") if name else None,
                             float(f"{v:.3g}") if np.isfinite(v) else None] for c, v in rec[f]["tuning"]]
        log(f"{f}: passes to {TARGET:g}: {hits}")
    return rec


def job(args):
    t00 = time.time()
    RULE[0] = args.rule
    P = load(args.bench)
    G["P"] = P
    if args.b:
        P.b = args.b
    preset = {l: c for l, (_, c) in FIXED.items()} if args.group == "FIX" else None
    names = list(preset) if preset else [f"{f}/{o}" for f in GROUPS[args.group] for o in args.orders.split(",")]
    if P.loss != "softmax":
        names = [f for f in names if not f.startswith(("tab", "blk"))]
    kinds = {FAMILIES[f]["metric"] for f in names}
    if "cov" in kinds:
        t0 = time.perf_counter()
        h, V = np.linalg.eigh(P.X.T @ P.X / P.n)
        G["cov_eig"] = (np.maximum(h, 0.0), V)
        P.cost["cov_setup_s"] = time.perf_counter() - t0
    if "diagG" in kinds:
        G["X2"] = P.X * P.X

    def log(msg):
        print(f"[{args.bench}/{args.group} {time.time() - t00:6.0f}s] {msg}", flush=True)
    workers = args.workers or len(os.sched_getaffinity(0))
    log(f"{len(names)} families, {workers} workers, n={P.n} d={P.d} K={P.K} b={P.b} lam={P.lam:g}")
    with Pool(workers) as pool:
        rec = tune(names, pool, log, preset)
    tag = (f" [b={args.b}]" if args.b else "") + ("" if RULE[0] == "mark" else " [target rule]")
    part = RES / f"proto_matrix_part_{args.bench}_{args.group}_{RULE[0]}_{args.b}.json"
    with open(part, "w") as fh:
        json.dump({"bench": args.bench + tag, "group": args.group, "cost": P.cost, "families": rec,
                   "problem": {"n": P.n, "d": P.d, "K": P.K, "b": P.b, "lam": P.lam, "loss": P.loss,
                               "budget_passes": P.passes}, "seconds": time.time() - t00}, fh)
    log(f"wrote {part.name}")


def merge(_):
    data = json.load(open(OUT)) if OUT.exists() else {"benchmarks": {}}
    for path in sorted(glob.glob(str(RES / "proto_matrix_part_*.json"))):
        part = json.load(open(path))
        bb = data["benchmarks"].setdefault(part["bench"], {"families": {}, "cost": {}, "problem": part["problem"]})
        bb["cost"].update(part["cost"])
        for f, r in part["families"].items():
            r["group"] = part["group"]
            bb["families"][f] = r
        os.remove(path)
    for bench, bb in data["benchmarks"].items():            # size limit: full tuning tables and traces for MNIST only
        for f, r in bb["families"].items():
            if bench != "mnist":
                r["confirm"].pop("trace", None)
                r["tuning"] = sorted(r["tuning"], key=lambda t: (t[2] is None, t[2]))[:3]
                r["tuning_note"] = "the 3 best of n_configs configurations"
            elif "@" in f or f.startswith(("tab", "cov8", "cov128", "Muon-auto")):
                r["confirm"]["trace"] = [p for p in r["confirm"].get("trace", []) if abs(p[0] - round(p[0])) < 0.01]
    data["protocol"] = {"tuning_seeds": TUNE_SEEDS, "seeds": SEEDS, "mark_passes": MARK, "target": TARGET}
    with open(OUT, "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB)")


def report(_):
    data = json.load(open(OUT))
    for bench, bb in data["benchmarks"].items():
        pr = bb["problem"]
        print(f"\n== {bench}: n={pr['n']} d={pr['d']} K={pr['K']} b={pr['b']} lam={pr['lam']:g} "
              f"budget {pr['budget_passes']} passes; cost {json.dumps(bb['cost'])}")
        print(f"{'family':28s} {'configs':>7s} {'score@16':>9s} {'passes to 1e-6 (seeds 10-14)':>32s} {'median':>7s} "
              f"{'final':>9s} {'us/upd*':>7s} {'setup s':>8s} {'refresh s':>9s}  selected   (*: on a fully loaded node; "
              f"clean timings below)")
        for f, r in sorted(bb["families"].items(), key=lambda kv: (kv[0].split("/")[1][:4], kv[1]["confirm"]["median_passes"] or 1e9)):
            c = r["confirm"]
            hits = " ".join("-" if h is None else f"{h:g}" for h in c["passes_to_target"])
            med = "-" if c["median_passes"] is None else f"{c['median_passes']:g}"
            sc = "-" if r["score"] is None else f"{r['score']:.2e}"
            print(f"{f:28s} {r['n_configs']:7d} {sc:>9s} {hits:>32s} {med:>7s} {c['final_median']:9.1e} "
                  f"{c['us_per_update']:7.0f} {c['setup_s']:8.3f} {c['refresh_s']:9.3f}  "
                  + json.dumps({k: float(f"{v:.4g}") for k, v in r["selected"].items()}))
    checks(data)
    polar_bench()


def checks(data):
    """Derived numbers of the note (MNIST): time to the target on one thread, the ridge-direction rate, tuning width."""
    bb = data["benchmarks"].get("mnist")
    if not bb:
        return
    pr, fams, tm = bb["problem"], bb["families"], bb.get("timing")
    upd = int(np.ceil(pr["n"] / pr["b"]))
    if tm:
        print(f"\n== mnist, one process and one BLAS thread ({tm['node_note']}): X^T X / n {tm['sigma_s']:.3f} s, eigh "
              f"{tm['eigh_s']:.3f} s, one full gradient {tm['full_gradient_s']:.3f} s")
        print(f"{'family':24s} {'us/update':>9s} {'setup s':>8s} {'refresh s/pass':>14s} {'passes':>7s} {'seconds to 1e-6':>16s}")
        for f, t in tm["families"].items():
            med = fams[f]["confirm"]["median_passes"]
            dense = FAMILIES[f]["metric"] == "cov"
            setup = t["setup_s"] + (tm["sigma_s"] + tm["eigh_s"] if dense else 0.0)
            tot = (None if med is None else tm["full_gradient_s"] + setup + (med - 1) * upd * t["us_per_update"] * 1e-6
                   + (med - 1) * t["refresh_s"])
            print(f"{f:24s} {t['us_per_update']:9.0f} {setup:8.3f} {t['refresh_s']:14.3f} "
                  f"{'-' if med is None else format(med, '7.1f'):>7s} {'-' if tot is None else format(tot, '16.2f'):>16s}")
    for f in ("cov-SAGA/iid", "cov-SAGA/perm", "cov32-SAGA/perm"):
        if f in fams:
            c, tr = fams[f]["selected"], dict((round(p[0]), p[1]) for p in fams[f]["confirm"]["trace"])
            pred = np.exp(-2 * upd * c["lr"] * pr["lam"] / c["delta"])
            if 12 not in tr or 18 not in tr:
                continue                        # (traces of 'iid' runs were stored up to 8 passes only)
            meas = (tr[18] / tr[12]) ** (1 / 6)
            print(f"ridge-direction rate, {f}: predicted gap factor per pass exp(-2 (n/b) lr lam/delta) = {pred:.3f}; "
                  f"measured between passes 12 and 18 (median trace): {meas:.3f}")
    for f in ("cov-SAGA/perm", "cov-Muon/perm", "cov-auto/perm", "cov32-auto@1/perm", "cov32-Muon/perm", "cov8-auto/perm"):
        if f in fams:
            sc = [t[2] for t in fams[f]["tuning"] if t[2] is not None]
            print(f"tuning width, {f}: {sum(v <= 1e-6 for v in sc)} of {len(fams[f]['tuning'])} configurations below 1e-6 "
                  f"after 16 passes, {sum(v <= 1e-5 for v in sc)} below 1e-5; best {min(sc):.2e}")


def polar_bench(K=10, d=784, reps=1000):
    """Micro-benchmark quoted in the note: polar factor of a (K-1) x d matrix by SVD and from its Gram matrix."""
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(np.eye(K) - 1.0 / K)[0][:, :K - 1]
    A = rng.standard_normal((K, d)) * np.logspace(0, -3, d)

    def p_svd(M):
        U, _, Vt = np.linalg.svd(Q.T @ M, full_matrices=False)
        return Q @ (U @ Vt)

    def p_gram(M):
        Bm = Q.T @ M
        h, E = np.linalg.eigh(Bm @ Bm.T)
        return Q @ ((E / np.sqrt(h)) @ (E.T @ Bm))
    ts = []
    for fn in (p_svd, p_gram):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn(A)
        ts.append((time.perf_counter() - t0) / reps * 1e6)
    print(f"\npolar factor of a {K - 1} x {d} matrix on this machine: SVD {ts[0]:.0f} us, Gram form {ts[1]:.0f} us "
          f"(ratio {ts[0] / ts[1]:.1f}); largest entry difference {np.abs(p_svd(A) - p_gram(A)).max():.1e}")


def timing(args):
    """One process, one BLAS thread: 3 passes of every confirmed MNIST family at its selected configuration (seed 10);
    stores microseconds per update (loop only), set-up and refresh seconds under benchmarks.mnist.timing."""
    data = json.load(open(OUT))
    bb = data["benchmarks"][args.bench]
    P = load(args.bench)
    G["P"] = P
    t0 = time.perf_counter()
    S = P.X.T @ P.X / P.n
    t1 = time.perf_counter()
    h, V = np.linalg.eigh(S)
    t2 = time.perf_counter()
    R = P.resid(P.X @ np.zeros((P.d, P.K)))
    g = R.T @ P.X / P.n
    t3 = time.perf_counter()
    G["cov_eig"], G["X2"] = (np.maximum(h, 0.0), V), P.X * P.X
    out = {"node_note": "one process, one BLAS thread, 3 passes, seed 10", "sigma_s": t1 - t0, "eigh_s": t2 - t1,
           "full_gradient_s": t3 - t2, "families": {}}
    print(f"X^T X / n: {t1 - t0:.3f} s, eigh: {t2 - t1:.3f} s, one full gradient: {t3 - t2:.3f} s")
    keys = ["SAGA/iid", "SAGA-Muon/iid", "std-SAGA/iid", "diagG-SAGA-p0.5/iid", "cov-SAGA/iid", "cov-SAGA/perm",
            "cov-Muon/perm", "cov-auto/perm", "cov32-SAGA/perm", "cov32-Muon/perm", "cov32-auto@1/perm",
            "SAGA-Muon/perm", "tab-SAGA/perm", "tab32-SAGA/perm", "tab32-auto/perm"]
    for f in keys:
        if f not in bb["families"]:
            continue
        r = bb["families"][f]
        res = run(FAMILIES[f], r["selected"], 10, 4.0, early=False)
        out["families"][f] = {"us_per_update": 1e6 * res["sec_upd"], "setup_s": res["sec_setup"],
                              "refresh_s": res["sec_refresh"]}
        print(f"{f:26s} {1e6 * res['sec_upd']:7.0f} us/update  setup {res['sec_setup']:.3f} s  refresh "
              f"{res['sec_refresh']:.3f} s per pass")
    bb["timing"] = out
    with open(OUT, "w") as fh:
        json.dump(data, fh, separators=(",", ":"))


def ref(_):
    P = load("mnist")
    print("F_ref, gap certificate, iterations:", lbfgs_ref(P, 2500), "stored:", MNIST_FREF)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("job")
    j.add_argument("--bench", required=True)
    j.add_argument("--group", required=True)
    j.add_argument("--orders", default="iid,perm")
    j.add_argument("--workers", type=int, default=0)
    j.add_argument("--rule", default="mark", choices=("mark", "target"))
    j.add_argument("--b", type=int, default=0, help="override the batch size (stored as '<bench> [b=..]')")
    for name in ("merge", "report", "ref"):
        sub.add_parser(name)
    tm = sub.add_parser("timing")
    tm.add_argument("--bench", default="mnist")
    args = ap.parse_args()
    {"job": job, "merge": merge, "report": report, "ref": ref, "timing": timing}[args.cmd](args)


if __name__ == "__main__":
    main()
