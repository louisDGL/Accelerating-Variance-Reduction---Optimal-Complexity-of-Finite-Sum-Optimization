#!/usr/bin/env python3
"""N3 of the Adam study: table-fed coordinatewise steps against SAGA and SAGA-Muon on ridge softmax MNIST.

Objective, reference, loop, batches, counting of passes and checkpoints follow muon/experiments/exp_SVRG_mnist.py
(read only; not imported, it needs Python >= 3.11): ridge softmax regression on the 60,000 MNIST training images
(pixels / 255, no intercept, K = 10, lambda = 1e-4), W in R^{10 x 784}, W_0 = 0, a SAGA table of the n x K residuals
initialised at W_0 (this full gradient counts as the first pass), batches of b = 128 drawn without replacement with the
paper's random streams (SeedSequence(seed).spawn(2)[0], Generator.choice(n, b, replace=False, shuffle=False)), so that
a seed gives the paper's batches; gaps F - F_ref are recorded at the first update with at least 1.5, 2, ..., 8, 9, ...,
65 passes of component gradients (every half pass up to 8 passes, every pass after), as in the paper.

Every method uses the same table and the same SAGA estimator omega = mean + lam W + (R_new - R_old)^T X_B / b and differs
only in the step S (W <- W - S). Coordinatewise steps are projected on the gauge subspace 1^T S = 0 (softmax is invariant
to W + 1 v^T; the polar factor of SAGA-Muon and the 'sign' control of muon/lab are in that subspace by construction).
Cooldown: lr_t = lr_0 q^(t b / n) (t = number of updates already made), the paper's geometric schedule. Adam-type
ratios use the usual bias corrections 1/(1 - beta^t).

Selection protocol (the paper's): median gap over the tuning seeds (0, 1) after 16 passes, i.e. after the 7031 updates
that a 16-pass run makes; the selected configuration is run on the seeds 10..14 for 65 passes. Cooled methods are also
given the configuration that minimises the median over the tuning seeds of the passes to 1e-6 within 65 passes
("oracle-tuned at 65 passes"; tuning runs of cooled methods are 65-pass runs, stopped early once they have reached
1e-6 after the 16-pass mark, or when they stall: gap above 1e-6 and best gap of the last 10 passes not 1 % below the
best gap before). Grids: fixed for SAGA and SAGA-Muon (around the paper's selections); for the other methods a coarse
scan (lr ratio 4, 9 values, 4 passes, seed 0, q = 0.85 for cooled methods) centres a ratio-2 grid of 6 lr x 5 q
(cooled) or 8 lr per delta (constant step); the lr axis is extended by two ratio-2 values while the selected or the
oracle value sits at an edge (at most two rounds).

Usage (repository root, one BLAS thread; each `job` on one node of the cluster, a pool of all its cores):
  python3 adam/experiments/n3_mnist.py ref                     # L-BFGS reference (temporary cache, see REF)
  python3 adam/experiments/n3_mnist.py smoke --compare --passes 4   # checkpoints vs the paper's stored runs
  python3 adam/experiments/n3_mnist.py job --group A           # groups as run: A B C D E, then C2 D2 C3 G C4 H H2
  python3 adam/experiments/n3_mnist.py refine                  # group R (needs the files of A, B, C2, C4, H)
  python3 adam/experiments/n3_mnist.py merge [--clean]         # group files -> adam/results/n3_mnist.json
  python3 adam/experiments/n3_mnist.py report                  # print the table of adam/results/n3_mnist.json
As run on 22 Dec 2026 (28-core nodes): C and C3 were cancelled after their stage 1 (see GROUPS); the order of the
groups matters only through `merge` (later groups replace the records of their families) and `refine`.
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "_scratch" / "neurips_review" / "repro" / "data" / "mnist.npz"
RES = ROOT / "adam" / "results"
TINY = bool(os.environ.get("N3_TINY"))                       # test of the pipeline on a tiny protocol
if TINY:
    RES = Path("/tmp/adam-study/N3/tiny")
    RES.mkdir(parents=True, exist_ok=True)
REF = ROOT / "adam" / "results" / "n3_mnist_ref.npz"          # temporary cache, deleted by `merge --clean`
OUT = RES / "n3_mnist.json"
PAPER_JSON = ROOT / "muon" / "results" / "SVRG_mnist.json"
LAM, B, K = 1e-4, 128, 10
TUNE_PASSES, PASSES = 16, 65
TUNE_SEEDS, SEEDS = (0, 1), (10, 11, 12, 13, 14)
TARGETS = (1e-3, 1e-4, 1e-6)
PAPER_FREF = 0.2672176806699085
QS = (0.5, 0.65, 0.75, 0.85, 0.95)
if TINY:
    TUNE_PASSES, PASSES, TUNE_SEEDS, SEEDS, QS = 2, 3, (0,), (10, 11), (0.85, 0.95)

G = {}                                    # data shared with the workers (fork)


# ------------------------------------------------------------------ data, objective, reference
def load():
    with np.load(DATA) as d:
        y = d["y_train"].astype(np.int64)
        X = d["x_train"].reshape(len(y), -1).astype(np.float64)
    X /= 255.0
    assert X.shape == (60000, 784) and int(y.min()) == 0 and int(y.max()) == 9
    return X, y


def softmax_rows(Z):
    P = Z - Z.max(axis=1, keepdims=True)
    np.exp(P, out=P)
    P /= P.sum(axis=1, keepdims=True)
    return P


def residual_rows(Z, y):
    P = softmax_rows(Z)
    P[np.arange(len(y)), y] -= 1.0
    return P


def objective(W):
    X, y = G["X"], G["y"]
    Z = X @ W.T
    m = Z.max(axis=1)
    lse = np.log(np.exp(Z - m[:, None]).sum(axis=1)) + m
    return float((lse - Z[np.arange(len(y)), y]).mean() + 0.5 * LAM * np.vdot(W, W))


def value_and_grad(flat):
    X, y = G["X"], G["y"]
    W = flat.reshape(K, -1)
    Z = X @ W.T
    off = Z.max(axis=1)
    E = np.exp(Z - off[:, None])
    s = E.sum(axis=1)
    rows = np.arange(len(y))
    loss = (np.log(s) + off - Z[rows, y]).mean()
    E /= s[:, None]
    E[rows, y] -= 1.0
    g = (E.T @ X) / len(y) + LAM * W
    return float(loss + 0.5 * LAM * np.vdot(flat, flat)), g.ravel()


def reference(compute=True):
    """F_ref from L-BFGS-B with the paper's options (cached in REF); None if not cached and compute is False."""
    if REF.exists():
        with np.load(REF) as c:
            W, its, secs = c["W"], int(c["iterations"]), float(c["seconds"])
    elif compute:
        t0 = time.perf_counter()
        sol = minimize(value_and_grad, np.zeros(K * 784), method="L-BFGS-B", jac=True,
                       options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 2500, "maxcor": 12})
        W = sol.x.reshape(K, 784)
        W = W - W.mean(axis=0, keepdims=True)
        its, secs = int(sol.nit), time.perf_counter() - t0
        tmp = REF.with_name(REF.stem + f"_{os.getpid()}.npz")
        np.savez(tmp, W=W, iterations=its, seconds=secs)
        os.replace(tmp, REF)
    else:
        return None
    v, g = value_and_grad(W.ravel())
    gn = float(np.linalg.norm(g))
    return {"objective": v, "iterations": its, "seconds": secs, "gradient_frobenius": gn,
            "gap_upper_bound": gn ** 2 / (2 * LAM), "paper_objective": PAPER_FREF,
            "difference_to_paper": v - PAPER_FREF}


def lbfgs_trace(fref, evals=65):
    """Full-batch L-BFGS-B from W_0 = 0 (scipy, same options as the reference): F - F_ref at every evaluation of F and
    its gradient (one pass each; the first evaluation is at W_0) and the best value so far."""
    vals = []

    def f(flat):
        v, g = value_and_grad(flat)
        vals.append(v - fref)
        return v, g
    minimize(f, np.zeros(K * 784), method="L-BFGS-B", jac=True,
             options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": evals, "maxfun": evals, "maxcor": 12})
    vals = vals[:evals]
    best = np.minimum.accumulate(vals).tolist()
    hits = {str(t): next((i + 1 for i, v in enumerate(best) if v <= t), None) for t in TARGETS}
    return {"gap_per_evaluation": [float(f"{v:.6g}") for v in vals], "best_so_far": [float(f"{v:.6g}") for v in best],
            "evaluations_to_target": hits}


# ------------------------------------------------------------------ steps
def gauge(S):
    S -= S.mean(axis=0, keepdims=True)
    return S


def polar_gauge(M):
    """Polar factor on the gauge subspace, as maps.sharp(M, basis=gauge_basis) of muon/lab (rtol 1e-15)."""
    Q = G["Q"]
    U, s, Vt = np.linalg.svd(Q.T @ M, full_matrices=False)
    k = int(np.count_nonzero(s > 1e-15 * s[0]))
    return Q @ (U[:, :k] @ Vt[:k])


def adam_ratio(st, g, t1, b1, b2, eps, vsrc=None):
    """Bias-corrected m / (sqrt(v) + eps) after feeding g to m and g (or vsrc) to v; eps = 0 guards 0/0 as 0."""
    m, v = st["m"], st["v"]
    m *= b1
    m += (1 - b1) * g
    g2 = g if vsrc is None else vsrc
    v *= b2
    v += (1 - b2) * g2 * g2
    mh = m / (1 - b1 ** t1)
    vh = v / (1 - b2 ** t1)
    if eps > 0:
        return mh / (np.sqrt(vh) + eps)
    den = np.sqrt(vh)
    r = np.zeros_like(mh)
    np.divide(mh, den, out=r, where=den > 0)
    return r


# Families: kind -> how the step is built. cfg keys: lr, q (cooled), delta (metrics).
FAMILIES = {
    # paper's methods
    "SAGA":            dict(kind="saga", cooled=False),
    "SAGA-Muon":       dict(kind="polar", cooled=True),
    # (1) sign, (2) table-fed Adam (eps = 0) and the published AdamSAGA heuristic, (3) raw-v Adam
    "SAGA-sign":       dict(kind="sign", cooled=True),
    "Adam(0,0.9)":     dict(kind="adam", cooled=True, b1=0.0, b2=0.9, eps=0.0),
    "Adam(0.9,0.9)":   dict(kind="adam", cooled=True, b1=0.9, b2=0.9, eps=0.0),
    "Adam(0.9,0.99)":  dict(kind="adam", cooled=True, b1=0.9, b2=0.99, eps=0.0),
    "Adam(0.9,0.999)": dict(kind="adam", cooled=True, b1=0.9, b2=0.999, eps=0.0),
    "Adam(0.5,0.5)":   dict(kind="adam", cooled=True, b1=0.5, b2=0.5, eps=0.0),
    "AdamSAGA":        dict(kind="adam", cooled=False, b1=0.9, b2=0.999, eps=1e-8),
    # post hoc (group G, added after the five pairs above had run: (0.5,0.5) and (0.9,0.9) were the best): beta1 = beta2
    "Adam(0.3,0.3)":   dict(kind="adam", cooled=True, b1=0.3, b2=0.3, eps=0.0),
    "Adam(0.7,0.7)":   dict(kind="adam", cooled=True, b1=0.7, b2=0.7, eps=0.0),
    "Adam(0.8,0.8)":   dict(kind="adam", cooled=True, b1=0.8, b2=0.8, eps=0.0),
    "Adam(0.95,0.95)": dict(kind="adam", cooled=True, b1=0.95, b2=0.95, eps=0.0),
    "Adam-rawv-cool":  dict(kind="rawv", cooled=True, b1=0.9, b2=0.999, eps=1e-8),
    "Adam-rawv-const": dict(kind="rawv", cooled=False, b1=0.9, b2=0.999, eps=1e-8),
    # (3') the same with m_0 = full gradient at W_0 and v_0 = E[g_B^2] at W_0 from the initial table (no bias
    # corrections): without it v = 0 on the pixels absent from the first batches while m != 0 (rawv diverges)
    "Adam-rawv0-cool":  dict(kind="rawv0", cooled=True, b1=0.9, b2=0.999, eps=1e-8),
    "Adam-rawv0-const": dict(kind="rawv0", cooled=False, b1=0.9, b2=0.999, eps=1e-8),
    # (4) SAGA in a diagonal metric (constant step), (5) feature-covariance metric
    "diagH-SAGA-p0.5": dict(kind="diag", cooled=False, D="hess", p=0.5),
    "diagH-SAGA-p1":   dict(kind="diag", cooled=False, D="hess", p=1.0),
    "diagG-SAGA-p0.5": dict(kind="diag", cooled=False, D="sq", p=0.5),
    "diagG-SAGA-p1":   dict(kind="diag", cooled=False, D="sq", p=1.0),
    "cov-SAGA":        dict(kind="cov", cooled=False),
    # (6) fixed-length coordinatewise steps in scaled coordinates (delta from the stage-1 selection)
    "diagH-sign":      dict(kind="dsign", cooled=True, D="hess"),
    "diagH-Adam(0.9,0.99)": dict(kind="dadam", cooled=True, D="hess", b1=0.9, b2=0.99, eps=0.0),
    "cov-sign":        dict(kind="csign", cooled=True),
    "cov-Adam(0.9,0.99)": dict(kind="cadam", cooled=True, b1=0.9, b2=0.99, eps=0.0),
    # controls added after group C2 (cov-sign / cov-Adam beat SAGA-Muon): the polar step in the same whitened
    # coordinates (is the gain the whitening or the coordinatewise map?) and the sensitivity of cov-Adam to delta
    "cov-Muon":        dict(kind="cpolar", cooled=True),
    "cov-Adam(0.9,0.99) d=0.4": dict(kind="cadam", cooled=True, b1=0.9, b2=0.99, eps=0.0, delta=0.4),
    "cov-Adam(0.9,0.99) d=6.4": dict(kind="cadam", cooled=True, b1=0.9, b2=0.99, eps=0.0, delta=6.4),
}
DELTAS_DIAG = (1e-4, 1e-3, 1e-2)
DELTAS_COV = (2e-4, 1e-3, 5e-3, 2.5e-2)       # 2e-4: the paper's metric (Sigma/2 + lam I) up to the factor 2


def cov_factor(delta, power):
    h, V = G["cov_eig"]
    return (V * (h + delta) ** power) @ V.T


def run(name, cfg, seed, passes, early=False, u_mark=None):
    """One run; returns checkpoints [steps, passes_of_gradients, loop_seconds, gap] and the gap after u_mark updates."""
    fam = FAMILIES[name]
    kind = fam["kind"]
    X, y, fref = G["X"], G["y"], G["fref"]
    n, d = X.shape
    period = round(n / B)
    u16 = (TUNE_PASSES * n - n) // B if u_mark is None else u_mark
    draw = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    W = np.zeros((K, d))
    R = residual_rows(X @ W.T, y)
    mean = (R.T @ X) / n
    st = {}
    if kind in ("adam", "rawv", "dadam", "cadam"):
        st["m"], st["v"] = np.zeros((K, d)), np.zeros((K, d))
    if kind == "rawv0":                                # E[g_B^2] at W_0, sampling with replacement (n >> b)
        second = (R * R).T @ G["X2"] / n
        st["m"], st["v"] = mean.copy(), mean * mean + (second - mean * mean) / B
    needD = kind in ("diag", "dsign", "dadam")
    if needD:
        onehot = np.eye(K)
        X2 = G["X2"]
        if fam["D"] == "hess":
            P = R + onehot[y]
            Dsum = (P * (1 - P)).T @ X2
        else:
            Dsum = (R * R).T @ X2
        Dstep = Dsum / n + (LAM if fam["D"] == "hess" else 0.0)
    if kind == "cov":
        M = cov_factor(cfg["delta"], -1.0)
    if kind in ("csign", "cadam", "cpolar"):
        Mh = cov_factor(cfg["delta"], -0.5)
    lr0 = cfg["lr"]
    q = cfg.get("q", 1.0)
    b1, b2, eps = fam.get("b1"), fam.get("b2"), fam.get("eps")
    grads, steps = n, 0
    g0 = objective(W) - fref
    points = [[0, 1.0, 0.0, g0]]
    checkpoint = n + n // 2
    elapsed, gap_mark, status = 0.0, None, "complete"
    hit6 = None
    t0 = time.perf_counter()
    while grads + B <= passes * n:
        idx = draw.choice(n, B, replace=False, shuffle=False)
        Xb = X[idx]
        cur = residual_rows(Xb @ W.T, y[idx])
        old = R[idx]
        delta = (cur - old).T @ Xb
        omega = mean + LAM * W + delta / B
        lr = lr0 * q ** (steps * B / n) if q != 1.0 else lr0
        if kind == "saga":
            S = lr * omega
        elif kind == "polar":
            S = lr * polar_gauge(omega)
        elif kind == "sign":
            S = gauge(lr * np.sign(omega))
        elif kind == "adam":
            S = gauge(lr * adam_ratio(st, omega, steps + 1, b1, b2, eps))
        elif kind == "rawv":
            raw = cur.T @ Xb / B + LAM * W
            S = gauge(lr * adam_ratio(st, omega, steps + 1, b1, b2, eps, vsrc=raw))
        elif kind == "rawv0":
            raw = cur.T @ Xb / B + LAM * W
            st["m"] *= b1
            st["m"] += (1 - b1) * omega
            st["v"] *= b2
            st["v"] += (1 - b2) * raw * raw
            S = gauge(lr * st["m"] / (np.sqrt(st["v"]) + eps))
        elif kind == "diag":
            S = gauge(lr * omega / (Dstep + cfg["delta"]) ** fam["p"])
        elif kind == "dsign":
            S = gauge(lr * np.sign(omega) / np.sqrt(Dstep + cfg["delta"]))
        elif kind == "dadam":
            S = gauge(lr * adam_ratio(st, omega, steps + 1, b1, b2, eps) / np.sqrt(Dstep + cfg["delta"]))
        elif kind == "cov":
            S = lr * (omega @ M)
        elif kind == "csign":
            S = lr * (gauge(np.sign(omega @ Mh)) @ Mh)
        elif kind == "cadam":
            S = lr * (gauge(adam_ratio(st, omega @ Mh, steps + 1, b1, b2, eps)) @ Mh)
        elif kind == "cpolar":
            S = lr * (polar_gauge(omega @ Mh) @ Mh)
        else:
            raise ValueError(kind)
        if needD:
            Xb2 = X2[idx]
            if fam["D"] == "hess":
                Pc, Po = cur + onehot[y[idx]], old + onehot[y[idx]]
                Dsum += (Pc * (1 - Pc) - Po * (1 - Po)).T @ Xb2
            else:
                Dsum += (cur * cur - old * old).T @ Xb2
        mean += delta / n
        R[idx] = cur
        W -= S
        steps += 1
        grads += B
        if needD and steps % period == 0:              # metric refreshed once per pass from the table
            Dstep = Dsum / n + (LAM if fam["D"] == "hess" else 0.0)
        if steps == u16 or grads >= checkpoint:
            elapsed += time.perf_counter() - t0
            gap = objective(W) - fref
            if steps == u16:
                gap_mark = gap
            if grads >= checkpoint:
                points.append([steps, grads / n, elapsed, gap])
                while grads >= checkpoint:
                    checkpoint += n // 2 if checkpoint < 8 * n else n
                if not np.isfinite(gap) or gap > 10 * g0:
                    status = "diverged"
                    break
                if hit6 is None and gap <= 1e-6:
                    hit6 = grads / n
                if early and gap_mark is not None:
                    if hit6 is not None:
                        status = "stopped: reached 1e-6"
                        break
                    old_pts = [p[3] for p in points if p[1] <= grads / n - 10 + 1e-9]
                    if old_pts and gap > 1e-6 and min(p[3] for p in points) > 0.99 * min(old_pts):
                        status = "stopped: stalled"
                        break
            t0 = time.perf_counter()
    if status == "complete":
        elapsed += time.perf_counter() - t0
        if points[-1][0] != steps:
            points.append([steps, grads / n, elapsed, objective(W) - fref])
    if gap_mark is None and status == "diverged":
        gap_mark = float("inf")
    return {"name": name, "cfg": cfg, "seed": seed, "points": points, "gap_at_16": gap_mark, "status": status,
            "steps": steps, "seconds_per_update": elapsed / max(steps, 1)}


# ------------------------------------------------------------------ grids, selection
def pass_to(points, target):
    return next((p[1] for p in points if p[3] <= target), None)


def coarse_grid(name, delta=None):
    """Coarse scan (ratio 4, 9 values) used to centre the ratio-2 grids of the new methods."""
    kind = FAMILIES[name]["kind"]
    base = {"sign": 1e-3, "adam": 1e-3, "rawv": 1e-3, "rawv0": 1e-3, "dsign": 1e-4, "dadam": 1e-4, "csign": 1e-4, "cadam": 1e-4, "cpolar": 1e-2,
            "diag": 1e-2, "cov": 1e-2}[kind]
    if kind == "cov" and delta is not None and GROUP_COV_SCALED_BASE[0]:
        base *= max(1.0, 4 * delta)            # group C4: the best step grows like delta (cov-SAGA -> SAGA/delta)
    out = []
    for k in (range(-1, 2) if TINY else range(-4, 5)):
        c = {"lr": float(base * 4.0 ** k)}
        if FAMILIES[name]["cooled"]:
            c["q"] = 0.85
        if delta is not None:
            c["delta"] = delta
        out.append(c)
    return out


GROUP_COV_SCALED_BASE = [False]


def fine_grid(name, centre, delta=None, lo=-3, hi=2):
    out = []
    if TINY:
        lo, hi = -1, 0
    qs = QS if FAMILIES[name]["cooled"] else (1.0,)
    for k in range(lo, hi + 1):
        for q in qs:
            c = {"lr": float(centre * 2.0 ** k)}
            if FAMILIES[name]["cooled"]:
                c["q"] = q
            if delta is not None:
                c["delta"] = delta
            out.append(c)
    return out


def fixed_grids():
    out = {
        "SAGA": [{"lr": v} for v in (0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5, 1.75, 2.0, 2.4)],
        "SAGA-Muon": [{"lr": v, "q": q} for v in (0.005, 0.01, 0.02, 0.04, 0.08, 0.16) for q in QS],
    }
    if TINY:
        out = {k: v[:2] for k, v in out.items()}
    return out


VALIDATE = [("SAGA", {"lr": 1.25}), ("SAGA-Muon", {"lr": 0.04, "q": 0.85})]     # the paper's selected rules


def key(c):
    return json.dumps(c, sort_keys=True)


def _work(task):
    name, cfg, seed, passes, early = task
    np.seterr(all="ignore")
    try:
        return run(name, cfg, seed, passes, early=early)
    except Exception as e:                      # keep the pool alive; report the failure
        return {"name": name, "cfg": cfg, "seed": seed, "error": repr(e), "points": [], "gap_at_16": float("inf"),
                "status": "error", "steps": 0, "seconds_per_update": float("nan")}


def score16(runs):
    g = [r["gap_at_16"] if r["gap_at_16"] is not None and np.isfinite(r["gap_at_16"]) else np.inf for r in runs]
    return float(np.median(g))


def score_oracle(runs):
    p = [pass_to(r["points"], 1e-6) or np.inf for r in runs]
    return float(np.median(p))


class Tuner:
    def __init__(self, pool, log):
        self.pool, self.log, self.res = pool, log, {}

    def run_tasks(self, tasks):
        todo = [t for t in tasks if (t[0], key(t[1]), t[2]) not in self.res]
        todo.sort(key=lambda t: -t[3])                 # long runs first: shorter tail
        t0 = time.time()
        for r in self.pool.imap_unordered(_work, todo, chunksize=1):
            self.res[(r["name"], key(r["cfg"]), r["seed"])] = r
        self.log(f"  {len(todo)} tuning runs in {time.time() - t0:.0f} s")

    def runs(self, name, c):
        return [self.res[(name, key(c), s)] for s in TUNE_SEEDS]


def _choices(T, name, grid):
    sc = {key(c): score16(T.runs(name, c)) for c in grid}
    best = min(grid, key=lambda c: sc[key(c)])
    out = {"best": best, "sc": sc}
    if FAMILIES[name]["cooled"]:
        so = {key(c): score_oracle(T.runs(name, c)) for c in grid}
        out["oracle"] = min(grid, key=lambda c: (so[key(c)], sc[key(c)]))
        out["so"] = so
    return out


def _lr_axis(grid, delta):
    return sorted({c["lr"] for c in grid if c.get("delta") == delta})


def edge_extension(T, name, grid):
    ch = _choices(T, name, grid)
    add = []
    for c in [ch["best"]] + ([ch["oracle"]] if "oracle" in ch else []):
        same = _lr_axis(grid, c.get("delta"))
        if len(same) < 2:
            continue
        for edge, direction, ratio in ((same[0], -1, same[1] / same[0]), (same[-1], 1, same[-1] / same[-2])):
            if c["lr"] != edge:
                continue
            for k in (1, 2):
                for g in grid:
                    if g["lr"] == edge and g.get("delta") == c.get("delta"):
                        h = dict(g)
                        h["lr"] = float(edge * min(ratio, 2.0) ** (direction * k))
                        if all(key(h) != key(x) for x in grid + add):
                            add.append(h)
    return add


def analyze(T, name, grid, rounds):
    cooled = FAMILIES[name]["cooled"]
    ch = _choices(T, name, grid)
    best, sc = ch["best"], ch["sc"]
    out = {"grid_size": len(grid), "scores16": {key(c): sc[key(c)] for c in grid}, "selected": best,
           "extensions": rounds}
    axis = _lr_axis(grid, best.get("delta"))
    out["selected_at_lr_edge"] = best["lr"] in (axis[0], axis[-1])
    if cooled:
        orc, so = ch["oracle"], ch["so"]
        out["selected_at_q_edge"] = best["q"] in (QS[0], QS[-1])
        out["oracle"] = orc
        out["oracle_passes_1e-6"] = {key(c): so[key(c)] for c in grid}
        oaxis = _lr_axis(grid, orc.get("delta"))
        out["oracle_at_lr_edge"] = orc["lr"] in (oaxis[0], oaxis[-1])
        out["oracle_at_q_edge"] = orc["q"] in (QS[0], QS[-1])
    if "delta" in best:
        deltas = sorted({c["delta"] for c in grid})
        out["selected_at_delta_edge"] = len(deltas) > 1 and best["delta"] in (deltas[0], deltas[-1])
    out["tuning_runs"] = []
    for c in grid:
        for s in TUNE_SEEDS:
            r = T.res[(name, key(c), s)]
            out["tuning_runs"].append({
                "cfg": c, "seed": s, "gap_at_16": r["gap_at_16"], "status": r["status"],
                "passes_to": {str(t): pass_to(r["points"], t) for t in TARGETS},
                "last": r["points"][-1] if r["points"] else None, "error": r.get("error")})
    T.log(f"  {name}: selected {best} (16-pass median gap {sc[key(best)]:.3g})"
          + (f"; oracle {out['oracle']} ({out['oracle_passes_1e-6'][key(out['oracle'])]} passes to 1e-6)"
             if cooled else ""))
    return out


def tune_group(T, grids, log):
    """Run every grid on the tuning seeds in one pool pass; then extend the lr axis of the families whose selected or
    oracle value sits at an edge (two values per round, at most two rounds), all families together."""
    rounds = {nm: 0 for nm in grids}
    while True:
        tasks = []
        for nm, grid in grids.items():
            cooled = FAMILIES[nm]["cooled"]
            tasks += [(nm, c, s, PASSES if cooled else TUNE_PASSES, cooled) for c in grid for s in TUNE_SEEDS]
        T.run_tasks(tasks)
        more = False
        for nm, grid in grids.items():
            add = edge_extension(T, nm, grid)
            if add and rounds[nm] < 2:
                grid += add
                rounds[nm] += 1
                more = True
                log(f"  {nm}: extending the lr axis by {len(add)} configurations")
        if not more:
            break
    return {nm: analyze(T, nm, grid, rounds[nm]) for nm, grid in grids.items()}


def family_deltas(name, data, grp=None):
    kind = FAMILIES[name]["kind"]
    grp = grp or {}
    if name in grp.get("deltas", {}):
        return list(grp["deltas"][name])
    if "delta" in FAMILIES[name]:
        return [FAMILIES[name]["delta"]]
    if kind == "diag":
        return list(grp.get("deltas_diag", DELTAS_DIAG))
    if kind == "cov":
        return list(grp.get("deltas_cov", DELTAS_COV))
    if kind in ("dsign", "dadam"):
        return [data["families"].get("diagH-SAGA-p0.5", {}).get("selected", {}).get("delta", 1e-3)]
    if kind in ("csign", "cadam", "cpolar"):
        return [data["families"].get("cov-SAGA", {}).get("selected", {}).get("delta", 1.6)]
    return [None]


GROUPS = {
    "A": dict(stage1=["SAGA", "SAGA-Muon", "SAGA-sign", "Adam(0,0.9)"], stage2=[], validate=True),
    "B": dict(stage1=["Adam(0.9,0.9)", "Adam(0.9,0.99)", "Adam(0.9,0.999)", "Adam(0.5,0.5)"], stage2=[]),
    "C": dict(stage1=["cov-SAGA"], stage2=["cov-sign", "cov-Adam(0.9,0.99)"]),
    "D": dict(stage1=["diagH-SAGA-p0.5", "diagH-SAGA-p1", "diagG-SAGA-p0.5", "diagG-SAGA-p1"],
              stage2=["diagH-sign", "diagH-Adam(0.9,0.99)"]),
    "E": dict(stage1=["AdamSAGA", "Adam-rawv-cool", "Adam-rawv-const"], stage2=[]),
    # added while A-E ran: cov-SAGA selected the largest delta of DELTAS_COV in group C, so C2 reruns it with the delta
    # axis extended (C2 replaces C in `merge`); the initialised raw-v Adam (3') after E's coarse scan showed that rawv
    # diverges for every lr >= 2.5e-4
    "C2": dict(stage1=["cov-SAGA", "Adam-rawv0-cool", "Adam-rawv0-const"], stage2=["cov-sign", "cov-Adam(0.9,0.99)"],
               deltas_cov=(2e-4, 1e-3, 5e-3, 2.5e-2, 0.1, 0.4, 1.6)),
    # C2 selected delta = 1.6, again the largest: C3 reruns cov-SAGA and stage 2 with the delta axis extended further.
    # As run: C3 selected the same configuration as C2 (lr 10.24, delta 1.6, now inside the delta grid), so its stage 2
    # would have repeated C2's runs exactly; it was cancelled after stage 1 and `merge` keeps C2's confirmation runs.
    # C was cancelled during its stage 2 (superseded by C2).
    "C3": dict(stage1=["cov-SAGA"], stage2=["cov-sign", "cov-Adam(0.9,0.99)"],
               deltas_cov=(2e-4, 1e-3, 5e-3, 2.5e-2, 0.1, 0.4, 1.6, 6.4, 25.6, 102.4)),
    # C2/C3: for delta >= 6.4 the best cov-SAGA step lay beyond the lr axis (coarse scan capped at 2.56): C4 reruns
    # cov-SAGA on delta in {0.4, 1.6, 6.4, 25.6} with the coarse scan scaled by max(1, 4 delta) (replaces C2/C3)
    "C4": dict(stage1=["cov-SAGA"], stage2=[], deltas_cov=(0.4, 1.6, 6.4, 25.6), cov_scaled_base=True),
    # controls of the whitened steps (delta = 1.6, the cov-SAGA selection of C2 and C3; added after C2's stage 2)
    "H": dict(stage1=["cov-Muon"], stage2=[]),
    "H2": dict(stage1=["cov-Adam(0.9,0.99) d=0.4", "cov-Adam(0.9,0.99) d=6.4"], stage2=[]),
    # post hoc scan of beta1 = beta2 (exploratory: chosen after seeing groups A and B)
    "G": dict(stage1=["Adam(0.3,0.3)", "Adam(0.7,0.7)", "Adam(0.8,0.8)", "Adam(0.95,0.95)"], stage2=[]),
    # D selected delta = 1e-4 (lowest) for p = 1/2 and 1e-2 (highest) for p = 1: D2 reruns the four diagonal families
    # with the delta axis extended on the side of the edge (D2 replaces D in `merge`)
    "D2": dict(stage1=["diagH-SAGA-p0.5", "diagH-SAGA-p1", "diagG-SAGA-p0.5", "diagG-SAGA-p1"],
               stage2=["diagH-sign", "diagH-Adam(0.9,0.99)"],
               deltas={"diagH-SAGA-p0.5": (1e-6, 1e-5, 1e-4, 1e-3), "diagG-SAGA-p0.5": (1e-6, 1e-5, 1e-4, 1e-3),
                       "diagH-SAGA-p1": (1e-3, 1e-2, 3e-2, 0.1, 0.3), "diagG-SAGA-p1": (1e-3, 1e-2, 3e-2, 0.1, 0.3)}),
}


def compact_points(points):
    return [[int(p[0]), round(float(p[1]), 5), round(float(p[2]), 3), float(f"{p[3]:.6g}")] for p in points]


def job(args):
    from multiprocessing import Pool
    t_start = time.time()
    setup()
    out_path = RES / f"n3_mnist_{args.group}.json"
    logs = []

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        logs.append(line)

    data = {"group": args.group, "reference": G["ref"], "fref_used": G["fref"], "families": {}, "coarse": {},
            "confirm": {}, "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
            "workers": args.workers}
    log(f"group {args.group}: F_ref used {G['fref']!r} ({'own L-BFGS' if G['ref'] else 'paper value'})")

    def save():
        data["log"] = logs
        out_path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=True) + "\n")

    grp = GROUPS[args.group]
    GROUP_COV_SCALED_BASE[0] = bool(grp.get("cov_scaled_base"))
    fixed = fixed_grids()
    with Pool(args.workers) as pool:
        T = Tuner(pool, log)
        for stage in ("stage1", "stage2"):
            names = grp[stage]
            if not names:
                continue
            deltas = {nm: family_deltas(nm, data, grp) for nm in names}
            coarse_tasks = [(nm, c, 0, 4, False) for nm in names if nm not in fixed
                            for dl in deltas[nm] for c in coarse_grid(nm, dl)]
            cres = {}
            for r in pool.imap_unordered(_work, coarse_tasks, chunksize=1):
                cres[(r["name"], key(r["cfg"]))] = r
            grids = {}
            for nm in names:
                if nm in fixed:
                    grids[nm] = list(fixed[nm])
                    continue
                grids[nm] = []
                for dl in deltas[nm]:
                    cg = coarse_grid(nm, dl)
                    gaps = []
                    for c in cg:
                        r = cres[(nm, key(c))]
                        gaps.append(r["points"][-1][3] if r["status"] == "complete" and r["points"] else np.inf)
                    i = int(np.argmin(gaps))
                    data["coarse"][f"{nm}|{dl}"] = [{"cfg": c, "gap_at_4": g} for c, g in zip(cg, gaps)]
                    log(f"  coarse {nm} delta={dl}: " + ", ".join(f"{c['lr']:.2g}:{g:.2g}" for c, g in zip(cg, gaps)))
                    if FAMILIES[nm]["cooled"]:
                        grids[nm] += fine_grid(nm, cg[i]["lr"], dl, lo=-3, hi=2)
                    else:
                        grids[nm] += fine_grid(nm, cg[i]["lr"], dl, lo=-4, hi=3)
            data["families"].update(tune_group(T, grids, log))
            save()
        # confirmation: selected (and oracle) configurations, and the paper's rules, on the fresh seeds, 65 passes
        todo = []
        for name, fr in data["families"].items():
            todo.append((name, name, fr["selected"]))
            if "oracle" in fr and key(fr["oracle"]) != key(fr["selected"]):
                todo.append((name + " [oracle]", name, fr["oracle"]))
        if grp.get("validate"):
            for name, cfg in VALIDATE:
                todo.append((name + " [paper rule]", name, cfg))
        tasks = []
        for lab, nm, c in todo:
            if not any(nm == nm2 and key(c) == key(c2) for (_, nm2, c2, _) in tasks):
                tasks += [(lab, nm, c, s) for s in SEEDS]
        log(f"confirmation: {len(tasks)} runs")
        res = list(pool.imap_unordered(_work, [(nm, c, s, PASSES, False) for (_, nm, c, s) in tasks], chunksize=1))
        bykey = {}
        for (lab, nm, c, s) in tasks:
            bykey.setdefault(lab, {"family": nm, "cfg": c, "runs": []})
        for r in res:
            lab = next(lab for (lab, nm, c, s) in tasks if nm == r["name"] and key(c) == key(r["cfg"]))
            rr = dict(r)
            rr["points"] = compact_points(r["points"])
            bykey[lab]["runs"].append(rr)
        aliases = {lab: lab2 for lab, nm, c in todo for (lab2, nm2, c2, _) in tasks
                   if nm == nm2 and key(c) == key(c2) and lab != lab2}
        data["confirm"] = bykey
        data["confirm_aliases"] = aliases
        save()
    # timing on one process (the pool is closed): 3 passes of each confirmed configuration, seed 10
    log("timing")
    timing = {}
    for lab, v in data["confirm"].items():
        r = run(v["family"], v["cfg"], 10, 3)
        timing[lab] = r["seconds_per_update"]
    data["timing_one_process"] = timing
    data["wall_seconds"] = time.time() - t_start
    save()
    log("done")


# Refinement round (group R, added at 19:45 after C4 showed that a ratio-2 grid with another offset moved cov-SAGA from
# 22 to 19 passes): for the leading families, the selected and the oracle lr times 2^(-1/2) and 2^(1/2), at every q,
# are added to the existing grid (record read from the group file named here); the selection rules are re-applied
# to the union and every changed selection is confirmed again on the five seeds.
REFINE = {"SAGA-Muon": "A", "Adam(0.5,0.5)": "B", "Adam(0.9,0.9)": "B", "cov-SAGA": "C4", "cov-sign": "C2",
          "cov-Adam(0.9,0.99)": "C2", "cov-Muon": "H"}


def refine_job(args):
    from multiprocessing import Pool
    t_start = time.time()
    setup()
    logs = []

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        logs.append(line)

    out_path = RES / "n3_mnist_R.json"
    data = {"group": "R", "reference": G["ref"], "fref_used": G["fref"], "families": {}, "coarse": {},
            "confirm": {}, "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
            "workers": args.workers}
    recs = {}
    for nm, g in REFINE.items():
        f = RES / f"n3_mnist_{g}.json"
        if f.exists():
            fr = json.loads(f.read_text())["families"].get(nm)
            if fr is not None:
                recs[nm] = fr
    log("refining " + ", ".join(recs))
    tasks, new_cfgs = [], {}
    for nm, fr in recs.items():
        cooled = FAMILIES[nm]["cooled"]
        have = {key(r["cfg"]) for r in fr["tuning_runs"]}
        bases = [fr["selected"]] + ([fr["oracle"]] if cooled else [])
        new = []
        for b in bases:
            for fct in (2 ** -0.5, 2 ** 0.5):
                for q in (QS if cooled else (None,)):
                    c = dict(b)
                    c["lr"] = float(b["lr"] * fct)
                    if q is not None:
                        c["q"] = q
                    if key(c) not in have and all(key(c) != key(x) for x in new):
                        new.append(c)
        new_cfgs[nm] = new
        tasks += [(nm, c, s, PASSES if cooled else TUNE_PASSES, cooled) for c in new for s in TUNE_SEEDS]
    tasks.sort(key=lambda t: -t[3])
    res = {}
    with Pool(args.workers) as pool:
        t0 = time.time()
        for r in pool.imap_unordered(_work, tasks, chunksize=1):
            res[(r["name"], key(r["cfg"]), r["seed"])] = r
        log(f"  {len(tasks)} refinement runs in {time.time() - t0:.0f} s")
        todo = []
        for nm, fr in recs.items():
            cooled = FAMILIES[nm]["cooled"]
            runs = list(fr["tuning_runs"])
            for c in new_cfgs[nm]:
                for s in TUNE_SEEDS:
                    r = res[(nm, key(c), s)]
                    runs.append({"cfg": c, "seed": s, "gap_at_16": r["gap_at_16"], "status": r["status"],
                                 "passes_to": {str(t): pass_to(r["points"], t) for t in TARGETS},
                                 "last": r["points"][-1] if r["points"] else None, "error": r.get("error"),
                                 "refinement": True})
            by = {}
            for r in runs:
                by.setdefault(key(r["cfg"]), []).append(r)
            cfgs = {k: v[0]["cfg"] for k, v in by.items()}
            sc = {k: float(np.median([x["gap_at_16"] if x["gap_at_16"] is not None and np.isfinite(x["gap_at_16"])
                                      else np.inf for x in v])) for k, v in by.items()}
            best = cfgs[min(sc, key=sc.get)]
            nfr = dict(fr)
            nfr["tuning_runs"], nfr["grid_size"], nfr["selected"] = runs, len(by), best
            nfr["refined_configs"] = new_cfgs[nm]
            nfr["scores16"] = sc
            axis = sorted({c["lr"] for c in cfgs.values() if c.get("delta") == best.get("delta")})
            nfr["selected_at_lr_edge"] = best["lr"] in (axis[0], axis[-1])
            if cooled:
                so = {k: float(np.median([np.inf if x["passes_to"]["1e-06"] is None else x["passes_to"]["1e-06"]
                                          for x in v])) for k, v in by.items()}
                orc = cfgs[min(so, key=lambda k: (so[k], sc[k]))]
                nfr["oracle"], nfr["oracle_passes_1e-6"] = orc, so
                oaxis = sorted({c["lr"] for c in cfgs.values() if c.get("delta") == orc.get("delta")})
                nfr["oracle_at_lr_edge"] = orc["lr"] in (oaxis[0], oaxis[-1])
                nfr["selected_at_q_edge"] = best["q"] in (QS[0], QS[-1])
                nfr["oracle_at_q_edge"] = orc["q"] in (QS[0], QS[-1])
            changed = key(best) != key(fr["selected"]) or (cooled and key(nfr["oracle"]) != key(fr["oracle"]))
            nfr["refinement_changed_selection"] = changed
            data["families"][nm] = nfr
            log(f"  {nm}: selected {best} ({sc[key(best)]:.3g})" + (f", oracle {nfr['oracle']} "
                f"({nfr['oracle_passes_1e-6'][key(nfr['oracle'])]})" if cooled else "") + (" CHANGED" if changed else ""))
            if changed:
                todo.append((nm, nm, best))
                if cooled and key(nfr["oracle"]) != key(best):
                    todo.append((nm + " [oracle]", nm, nfr["oracle"]))
        tasks = [(lab, nm, c, s) for lab, nm, c in todo for s in SEEDS]
        log(f"confirmation: {len(tasks)} runs")
        out = list(pool.imap_unordered(_work, [(nm, c, s, PASSES, False) for (_, nm, c, s) in tasks], chunksize=1))
        for (lab, nm, c, s) in tasks:
            data["confirm"].setdefault(lab, {"family": nm, "cfg": c, "runs": []})
        for r in out:
            lab = next(lab for (lab, nm, c, s) in tasks if nm == r["name"] and key(c) == key(r["cfg"]))
            rr = dict(r)
            rr["points"] = compact_points(r["points"])
            data["confirm"][lab]["runs"].append(rr)
    data["timing_one_process"] = {}
    data["wall_seconds"] = time.time() - t_start
    data["log"] = logs
    out_path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=True) + "\n")
    log("done")


def setup(compute_ref=False):
    X, y = load()
    G["X"], G["y"] = X, y
    G["X2"] = X * X
    G["ref"] = reference(compute=compute_ref)
    G["fref"] = G["ref"]["objective"] if G["ref"] else PAPER_FREF
    C = np.eye(K) - np.full((K, K), 1.0 / K)
    G["Q"] = np.linalg.qr(C[:, :K - 1])[0]
    S = (X.T @ X) / X.shape[0]
    h, V = np.linalg.eigh(S)
    G["cov_eig"] = (np.maximum(h, 0.0), V)


# ------------------------------------------------------------------ summaries
def summarize(runs, shift=0.0):
    runs = sorted(runs, key=lambda r: r["seed"])
    pts = [[[p[0], p[1], p[2], p[3] + shift] for p in r["points"]] for r in runs]
    out = {"seeds": [r["seed"] for r in runs], "status": [r["status"] for r in runs]}
    for t in TARGETS:
        p = [pass_to(q, t) for q in pts]
        hit = [x for x in p if x is not None]
        out[f"passes_to_{t:g}"] = {"median": float(np.median(hit)) if hit else None, "reached": len(hit),
                                   "per_seed": p}
    fin = [q[-1][3] for q in pts if q]
    out["final_gap_median"] = float(np.median(fin)) if fin else None
    out["final_gap_range"] = [float(min(fin)), float(max(fin))] if fin else None
    out["seconds_per_update_in_pool"] = float(np.median([r["seconds_per_update"] for r in runs]))
    return out


def merge(args):
    parts = [RES / f"n3_mnist_{g}.json" for g in sorted(list(GROUPS) + ["R"])]       # later groups (C2) replace earlier ones
    datas = [json.loads(p.read_text()) for p in parts if p.exists()]
    G["X"], G["y"] = load()
    ref = reference(compute=True)
    fref = ref["objective"]
    t0 = time.perf_counter()
    fast = bool(os.environ.get("N3_FAST_MERGE"))           # test of the merge code only (no trace, no timing)
    ref["lbfgs"] = lbfgs_trace(fref, evals=3 if fast else 65)
    ref["lbfgs"]["seconds_65_evaluations"] = time.perf_counter() - t0
    X = G["X"]
    t0 = time.perf_counter()
    Sig = (X.T @ X) / X.shape[0]
    t1 = time.perf_counter()
    h, V = np.linalg.eigh(Sig)
    t2 = time.perf_counter()
    P = softmax_rows(X @ np.zeros((784, K)))
    t3 = time.perf_counter()
    _ = (P.T @ X) / X.shape[0]
    t4 = time.perf_counter()
    setup_cost = {"sigma_seconds": t1 - t0, "eigh_seconds": t2 - t1, "full_gradient_seconds": t4 - t2,
                  "note": "one process, one BLAS thread, on the node that ran `merge`",
                  "sigma_top_eigenvalues": [float(v) for v in h[::-1][:5]],
                  "sigma_eigenvalues_below_1e-10": int((h < 1e-10).sum()), "trace_sigma": float(h.sum()),
                  "sigma_eigenvalues_above": {str(t): int((h > t).sum()) for t in (0.016, 0.16, 1.6, 6.4)}}
    out = {"description": "N3, Adam study: table-fed coordinatewise steps vs SAGA and SAGA-Muon, ridge softmax MNIST",
           "command": "python3 adam/experiments/n3_mnist.py job --group G (G = A, B, C, C2, C3, C4, D, D2, E, G, H, H2; one node each), then merge",
           "protocol": {"batch": B, "lambda": LAM, "tuning_passes": TUNE_PASSES, "passes": PASSES,
                        "tuning_seeds": TUNE_SEEDS, "confirmation_seeds": SEEDS, "q_grid": QS,
                        "deltas_diag": DELTAS_DIAG, "deltas_cov": DELTAS_COV, "groups": GROUPS,
                        "checkpoint_columns": ["steps", "passes", "loop_seconds", "F_minus_F_ref"]},
           "reference": ref, "setup_cost": setup_cost, "groups": {}, "families": {}, "confirm": {}, "summary": {},
           "merge_notes": []}
    for d in datas:
        g = d["group"]
        shift = d["fref_used"] - fref
        out["groups"][g] = {k: d[k] for k in ("platform", "numpy", "scipy", "workers", "log", "wall_seconds",
                                              "timing_one_process", "coarse", "fref_used", "confirm_aliases")
                            if k in d}
        out["groups"][g]["gap_shift_applied_to_confirmation"] = shift
        out["groups"][g]["complete"] = "timing_one_process" in d          # C and C3 were cancelled (superseded)
        # a later group replaces the tuning record of its families, and their confirmation runs if it has its own
        confirmed = {v["family"] for v in d["confirm"].values()}
        for nm, fr in d["families"].items():
            old = out["families"].get(nm)
            if old is not None and nm not in confirmed:
                same = key(old["selected"]) == key(fr["selected"]) and \
                    key(old.get("oracle", {})) == key(fr.get("oracle", {}))
                out["merge_notes"].append(f"group {g} re-tuned {nm} without confirming it; selection "
                                          + ("unchanged (earlier confirmation kept)" if same else "CHANGED"))
        for book in (out["summary"], out["confirm"]):       # the paper-rule validation rows are always kept
            for lab in [lab for lab, v in book.items() if v.get("family") in confirmed
                        and not lab.endswith("[paper rule]")]:
                del book[lab]
        for nm, fr in d["families"].items():            # keep the replaced tuning records (evidence for the delta axes)
            if nm in out["families"]:
                prev = dict(out["families"][nm])
                earlier = prev.pop("earlier_records", [])
                prev["from_group"] = prev.get("from_group")
                fr["earlier_records"] = earlier + [prev]
            fr["from_group"] = g
        out["families"].update(d["families"])
        for lab, v in d["confirm"].items():
            out["confirm"][lab] = v
            s = summarize(v["runs"], shift)
            s["cfg"], s["family"], s["group"] = v["cfg"], v["family"], g
            s["seconds_per_update_one_process"] = d.get("timing_one_process", {}).get(lab)
            fr = d["families"].get(v["family"], {})
            if lab.endswith("[oracle]"):
                s["at_lr_edge"], s["at_q_edge"] = fr.get("oracle_at_lr_edge"), fr.get("oracle_at_q_edge")
            elif lab.endswith("[paper rule]"):
                pass
            else:
                s["at_lr_edge"] = fr.get("selected_at_lr_edge")
                s["at_q_edge"] = fr.get("selected_at_q_edge")
                s["at_delta_edge"] = fr.get("selected_at_delta_edge")
                s["grid_size"] = fr.get("grid_size")
            out["summary"][lab] = s
        for lab, lab2 in d.get("confirm_aliases", {}).items():
            out["summary"][lab] = dict(out["summary"].get(lab2, {}), alias_of=lab2)
    # edge flags and grid sizes from the final tuning record of each family (C3 widened the delta grid of cov-SAGA)
    for lab, sm in out["summary"].items():
        fr = out["families"].get(sm.get("family"), {})
        if lab.endswith("[oracle]"):
            sm["at_lr_edge"], sm["at_q_edge"] = fr.get("oracle_at_lr_edge"), fr.get("oracle_at_q_edge")
        elif not lab.endswith("[paper rule]") and "alias_of" not in sm:
            sm["at_lr_edge"], sm["at_q_edge"] = fr.get("selected_at_lr_edge"), fr.get("selected_at_q_edge")
            sm["at_delta_edge"], sm["grid_size"] = fr.get("selected_at_delta_edge"), fr.get("grid_size")
            if key(fr.get("selected", {})) != key(sm["cfg"]):
                out["merge_notes"].append(f"{lab}: confirmed configuration differs from the final selection")
    # timing of every confirmed configuration on ONE node (the group timings come from different nodes)
    C = np.eye(K) - np.full((K, K), 1.0 / K)
    G["Q"] = np.linalg.qr(C[:, :K - 1])[0]
    G["X2"] = G["X"] * G["X"]
    G["cov_eig"] = (np.maximum(h, 0.0), V)
    G["fref"] = fref
    np.seterr(all="ignore")
    for lab, sm in out["summary"].items():
        if "alias_of" in sm or "cfg" not in sm or fast:
            continue
        r = run(sm["family"], sm["cfg"], 10, 3)
        sm["seconds_per_update_merge_node"] = r["seconds_per_update"]
        p6 = sm["passes_to_1e-06"]["median"]
        sm["seconds_to_1e-6_merge_node"] = None if p6 is None else (p6 - 1) * (len(G["y"]) / B) * r["seconds_per_update"]
    for lab, sm in out["summary"].items():
        if "alias_of" in sm and sm["alias_of"] in out["summary"]:
            for k in ("seconds_per_update_merge_node", "seconds_to_1e-6_merge_node"):
                sm[k] = out["summary"][sm["alias_of"]].get(k)
    for line in out["merge_notes"]:
        print("merge:", line)
    OUT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=True) + "\n")
    print(f"wrote {OUT.name} ({OUT.stat().st_size / 1e6:.2f} MB)")
    if args.clean and not TINY:
        for p in parts:
            if p.exists():
                p.unlink()
        if REF.exists():
            REF.unlink()
        print("removed the group files and the reference cache")
    report(args)


def report(args):
    d = json.loads(OUT.read_text())
    ref = d["reference"]
    print(f"F_ref = {ref.get('objective')!r}, certificate {ref.get('gap_upper_bound'):.3g}, "
          f"difference to the paper's F_ref {ref.get('difference_to_paper'):.3g}")
    if "lbfgs" in ref:
        print("L-BFGS evaluations to targets:", ref["lbfgs"]["evaluations_to_target"],
              "best gap after 65:", f"{ref['lbfgs']['best_so_far'][-1]:.3g}")
    fmt = "{:<34} {:<46} {:>11} {:>11} {:>11} {:>9} {:>7} {:>8}"
    print(fmt.format("method", "configuration", "1e-3", "1e-4", "1e-6", "final", "us/upd", "edge"))
    for lab, s in d["summary"].items():
        if "cfg" not in s:
            continue
        cells = []
        for t in TARGETS:
            p = s[f"passes_to_{t:g}"]
            cells.append(f"{p['median']:.1f} ({p['reached']}/5)" if p["median"] is not None else "- (0/5)")
        us = s.get("seconds_per_update_merge_node") or s.get("seconds_per_update_one_process")
        edge = ",".join(k[3:-5] for k in ("at_lr_edge", "at_q_edge", "at_delta_edge") if s.get(k))
        print(fmt.format(lab, json.dumps(s["cfg"]), *cells, f"{s['final_gap_median']:.2g}",
                         f"{1e6 * us:.0f}" if us else "-", edge or "-"))


def smoke(args):
    setup()
    print(f"F_ref {G['fref']!r} ({'own' if G['ref'] else 'paper'})", flush=True)
    if args.compare:
        paper = json.loads(PAPER_JSON.read_text())
        for name, pname, cfg in (("SAGA", "SAGA", {"lr": 1.25}), ("SAGA-Muon", "SAGA\u2013Muon", {"lr": 0.04, "q": 0.85})):
            r = run(name, cfg, 10, args.passes)
            pr = next(x for x in paper["confirmed"][pname] if x["seed"] == 10)
            for a, b in zip(r["points"], pr["points"]):
                gp = b[3] + PAPER_FREF - G["fref"]
                print(f"{name:<10} step {a[0]:>5} vs {b[0]:>5}: gap {a[3]:.12e} paper {gp:.12e} rel {abs(a[3] / gp - 1):.1e}",
                      flush=True)
            print(f"{name}: {1e6 * r['seconds_per_update']:.0f} us/update", flush=True)
        return
    tests = [("Adam-rawv0-const", {"lr": 1e-3}), ("SAGA-sign", {"lr": 1e-3, "q": 0.85}), ("Adam(0.9,0.99)", {"lr": 1e-3, "q": 0.85}),
             ("AdamSAGA", {"lr": 1e-3}), ("Adam-rawv-cool", {"lr": 1e-3, "q": 0.85}),
             ("diagH-SAGA-p0.5", {"lr": 0.05, "delta": 1e-3}), ("diagG-SAGA-p1", {"lr": 0.01, "delta": 1e-3}),
             ("cov-SAGA", {"lr": 0.1, "delta": 1e-3}), ("diagH-sign", {"lr": 1e-4, "q": 0.85, "delta": 1e-3}),
             ("diagH-Adam(0.9,0.99)", {"lr": 1e-4, "q": 0.85, "delta": 1e-3}),
             ("cov-sign", {"lr": 1e-4, "q": 0.85, "delta": 1e-3}),
             ("cov-Adam(0.9,0.99)", {"lr": 1e-4, "q": 0.85, "delta": 1e-3})]
    for name, cfg in tests[: args.n]:
        r = run(name, cfg, 0, args.passes)
        print(f"{name:<22} {cfg}: gap {r['points'][-1][3]:.3e} after {r['points'][-1][1]:.2f} passes, "
              f"{1e6 * r['seconds_per_update']:.0f} us/update, {r['status']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("ref")
    s = sub.add_parser("smoke")
    s.add_argument("--passes", type=int, default=2)
    s.add_argument("-n", type=int, default=99)
    s.add_argument("--compare", action="store_true", help="compare SAGA and SAGA-Muon with the paper's checkpoints")
    j = sub.add_parser("job")
    j.add_argument("--group", choices=sorted(GROUPS), required=True)
    j.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    rj = sub.add_parser("refine")
    rj.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    m = sub.add_parser("merge")
    m.add_argument("--clean", action="store_true", help="delete the group files and the reference cache afterwards")
    sub.add_parser("report")
    a = ap.parse_args()
    np.seterr(all="ignore")
    if a.what == "ref":
        G["X"], G["y"] = load()
        r = reference(compute=True)
        print(json.dumps(r, indent=1))
    elif a.what == "smoke":
        smoke(a)
    elif a.what == "job":
        job(a)
    elif a.what == "refine":
        refine_job(a)
    elif a.what == "merge":
        merge(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
