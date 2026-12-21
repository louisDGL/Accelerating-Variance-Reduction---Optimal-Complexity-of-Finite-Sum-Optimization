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
Cooldown: lr_t = lr_0 q^(t b / n) (t = number of updates already made), the paper's geometric schedule.

Selection protocol (the paper's): median gap over the tuning seeds (0, 1) after 16 passes, i.e. after the 7031 updates
that a 16-pass run makes; the selected configuration is run on the seeds 10..14 for 65 passes. Cooled methods are also
given the configuration that minimises the median over the tuning seeds of the passes to 1e-6 within 65 passes
("oracle-tuned at 65 passes"; tuning runs of cooled methods are 65-pass runs, stopped early once they have reached
1e-6 after the 16-pass mark, or when they stall: gap above 1e-6 that fell by less than 1 % over the last 5 passes).

Usage (repository root, one BLAS thread):
  python3 adam/experiments/n3_mnist.py ref                     # L-BFGS reference (cache adam/results/n3_mnist_ref.npz)
  python3 adam/experiments/n3_mnist.py smoke                   # short runs of every family, timing
  python3 adam/experiments/n3_mnist.py job --group A --workers N
  python3 adam/experiments/n3_mnist.py merge                   # group files -> adam/results/n3_mnist.json
  python3 adam/experiments/n3_mnist.py report                  # print the table of adam/results/n3_mnist.json
"""
import argparse
import json
import os
import platform
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "_scratch" / "neurips_review" / "repro" / "data" / "mnist.npz"
REF = ROOT / "adam" / "results" / "n3_mnist_ref.npz"
OUT = ROOT / "adam" / "results" / "n3_mnist.json"
LAM, B, K = 1e-4, 128, 10
TUNE_PASSES, PASSES = 16, 65
TUNE_SEEDS, SEEDS = (0, 1), (10, 11, 12, 13, 14)
TARGETS = (1e-3, 1e-4, 1e-6)
PAPER_FREF = 0.2672176806699085
QS = (0.5, 0.65, 0.75, 0.85, 0.95)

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


def reference():
    if REF.exists():
        with np.load(REF) as c:
            W, its, secs = c["W"], int(c["iterations"]), float(c["seconds"])
    else:
        t0 = time.perf_counter()
        sol = minimize(value_and_grad, np.zeros(K * 784), method="L-BFGS-B", jac=True,
                       options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 2500, "maxcor": 12})
        W = sol.x.reshape(K, 784)
        W = W - W.mean(axis=0, keepdims=True)
        its, secs = int(sol.nit), time.perf_counter() - t0
        np.savez(REF, W=W, iterations=its, seconds=secs)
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
    return {"gap_per_evaluation": vals, "best_so_far": best, "evaluations_to_target": hits}


# ------------------------------------------------------------------ steps
def gauge(S):
    S -= S.mean(axis=0, keepdims=True)
    return S


def polar_gauge(M):
    Q = G["Q"]
    U, s, Vt = np.linalg.svd(Q.T @ M, full_matrices=False)
    k = int(np.count_nonzero(s > 1e-15 * s[0]))
    return Q @ (U[:, :k] @ Vt[:k])


def adam_ratio(st, omega, t1, b1, b2, eps, vsrc=None):
    m, v = st["m"], st["v"]
    m *= b1
    m += (1 - b1) * omega
    g2 = omega if vsrc is None else vsrc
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


# Families: kind -> how the step is built. cfg keys: lr (or eta), q (cooled), b1, b2, eps, p, delta, D ('hess'|'sq').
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
    "Adam-rawv-cool":  dict(kind="rawv", cooled=True, b1=0.9, b2=0.999, eps=1e-8),
    "Adam-rawv-const": dict(kind="rawv", cooled=False, b1=0.9, b2=0.999, eps=1e-8),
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
}
DELTAS_DIAG = (1e-4, 1e-3, 1e-2)
DELTAS_COV = (1e-4, 1e-3, 1e-2, 1e-1)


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
    if kind in ("adam", "rawv", "dadam"):
        st["m"], st["v"] = np.zeros((K, d)), np.zeros((K, d))
    needD = kind in ("diag", "dsign", "dadam")
    if needD:
        X2mean = None
        if fam["D"] == "hess":
            P = R + np.eye(K)[y]
            Dsum = ((P * (1 - P)).T @ (X * X))
        else:
            Dsum = ((R * R).T @ (X * X))
        Dstep = Dsum / n + (LAM if fam["D"] == "hess" else 0.0)
        onehot = np.eye(K)
    if kind == "cov":
        M = cov_factor(cfg["delta"], -1.0)
    if kind == "csign":
        Mh = cov_factor(cfg["delta"], -0.5)
    lr0 = cfg.get("lr", cfg.get("eta"))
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
        else:
            raise ValueError(kind)
        if needD:
            Xb2 = Xb * Xb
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
        if needD and steps % period == 0:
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
                    past = [p for p in points if p[1] <= grads / n - 5 + 1e-9]
                    if past and gap > 1e-6 and gap > 0.99 * past[-1][3]:
                        status = "stopped: stalled"
                        break
            t0 = time.perf_counter()
    elapsed += time.perf_counter() - t0 if status == "complete" else 0.0
    if status == "complete" and points[-1][0] != steps:
        points.append([steps, grads / n, elapsed, objective(W) - fref])
    if gap_mark is None and status == "diverged":
        gap_mark = float("inf")
    return {"name": name, "cfg": cfg, "seed": seed, "points": points, "gap_at_16": gap_mark, "status": status,
            "steps": steps, "seconds_per_update": elapsed / max(steps, 1)}


# ------------------------------------------------------------------ grids, selection
def pass_to(points, target):
    return next((p[1] for p in points if p[3] <= target), None)


def coarse_grid(name, delta=None):
    """Coarse scan (ratio 4) used to centre the ratio-2 grids of the new methods."""
    kind = FAMILIES[name]["kind"]
    base = {"sign": 1e-3, "adam": 1e-3, "rawv": 1e-3, "dsign": 1e-4, "dadam": 1e-4, "csign": 1e-3,
            "diag": 1e-2, "cov": 1e-3}[kind]
    out = []
    for k in range(-4, 5):
        c = {"lr": base * 4.0 ** k}
        if FAMILIES[name]["cooled"]:
            c["q"] = 0.85
        if delta is not None:
            c["delta"] = delta
        out.append(c)
    return out


def fine_grid(name, centre, delta=None, lo=-3, hi=2):
    out = []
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
    return {
        "SAGA": [{"lr": v} for v in (0.5, 0.6, 0.7, 0.85, 1.0, 1.25, 1.5, 1.75, 2.0, 2.4)],
        "SAGA-Muon": [{"lr": v, "q": q} for v in (0.005, 0.01, 0.02, 0.04, 0.08, 0.16) for q in QS],
    }


def key(c):
    return json.dumps(c, sort_keys=True)


def _work(task):
    name, cfg, seed, passes, early = task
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

    def ensure(self, name, cfgs, passes, early):
        todo = [(name, c, s, passes, early) for c in cfgs for s in TUNE_SEEDS
                if (name, key(c), s) not in self.res]
        for r in self.pool.imap_unordered(_work, todo):
            self.res[(r["name"], key(r["cfg"]), r["seed"])] = r
        self.log(f"  {name}: {len(todo)} runs")

    def runs(self, name, c):
        return [self.res[(name, key(c), s)] for s in TUNE_SEEDS]


def tune_family(T, name, cfgs, log, extend=True, coarse_seed_only=False):
    """Run the grid on the tuning seeds, extend the lr axis by two values (ratio 2) while the selection sits at an edge
    (at most twice), select by the 16-pass score and (cooled) by the oracle score."""
    fam = FAMILIES[name]
    cooled = fam["cooled"]
    passes = PASSES if cooled else TUNE_PASSES
    grid = list(cfgs)
    rounds = 0
    while True:
        T.ensure(name, grid, passes, early=cooled)
        sc = {key(c): score16(T.runs(name, c)) for c in grid}
        best = min(grid, key=lambda c: sc[key(c)])
        chosen = [best]
        if cooled:
            so = {key(c): (score_oracle(T.runs(name, c)), sc[key(c)]) for c in grid}
            chosen.append(min(grid, key=lambda c: so[key(c)]))
        lrs = sorted({c["lr"] for c in grid if c.get("delta") == best.get("delta")})
        ratio = lrs[1] / lrs[0] if len(lrs) > 1 else 2.0
        add = []
        for c in chosen:
            same = sorted({g["lr"] for g in grid if g.get("delta") == c.get("delta")})
            for edge, direction in ((same[0], -1), (same[-1], 1)):
                if c["lr"] == edge and extend:
                    for k in (1, 2):
                        for g in grid:
                            if g["lr"] == edge and g.get("delta") == c.get("delta"):
                                h = dict(g)
                                h["lr"] = float(edge * min(ratio, 2.0) ** (direction * k))
                                if all(key(h) != key(x) for x in grid + add):
                                    add.append(h)
        if not add or rounds >= 2:
            break
        grid += add
        rounds += 1
        log(f"  {name}: extending the lr axis by {len(add)} configurations")
    out = {"grid": grid, "scores16": {key(c): sc[key(c)] for c in grid}, "selected": best,
           "extensions": rounds}
    lr_axis = sorted({c["lr"] for c in grid if c.get("delta") == best.get("delta")})
    out["selected_at_lr_edge"] = best["lr"] in (lr_axis[0], lr_axis[-1])
    if cooled:
        out["selected_at_q_edge"] = best["q"] in (QS[0], QS[-1])
        so = {key(c): score_oracle(T.runs(name, c)) for c in grid}
        orc = min(grid, key=lambda c: (so[key(c)], sc[key(c)]))
        out["oracle"] = orc
        out["oracle_passes_1e-6"] = {key(c): so[key(c)] for c in grid}
        out["oracle_at_lr_edge"] = orc["lr"] in (lr_axis[0], lr_axis[-1]) if orc.get("delta") == best.get("delta") \
            else None
        out["oracle_at_q_edge"] = orc["q"] in (QS[0], QS[-1])
    if "delta" in best:
        deltas = sorted({c["delta"] for c in grid})
        out["selected_at_delta_edge"] = best["delta"] in (deltas[0], deltas[-1])
    out["tuning_runs"] = [{"cfg": c, "seed": s, "gap_at_16": T.res[(name, key(c), s)]["gap_at_16"],
                           "status": T.res[(name, key(c), s)]["status"],
                           "passes_to": {str(t): pass_to(T.res[(name, key(c), s)]["points"], t) for t in TARGETS},
                           "last": T.res[(name, key(c), s)]["points"][-1] if T.res[(name, key(c), s)]["points"]
                           else None}
                          for c in grid for s in TUNE_SEEDS]
    log(f"  {name}: selected {best} (16-pass median gap {sc[key(best)]:.3g})"
        + (f"; oracle {out['oracle']} ({out['oracle_passes_1e-6'][key(out['oracle'])]} passes)" if cooled else ""))
    return out


def centre_from_coarse(T, name, delta, log):
    cg = coarse_grid(name, delta)
    todo = [(name, c, 0, 4, False) for c in cg]
    res = list(T.pool.imap(_work, todo))
    gaps = [r["points"][-1][3] if r["status"] == "complete" and r["points"] else np.inf for r in res]
    i = int(np.argmin(gaps))
    log(f"  coarse {name} delta={delta}: " + ", ".join(f"{c['lr']:.2g}:{g:.2g}" for c, g in zip(cg, gaps)))
    return cg[i]["lr"], [{"cfg": c, "gap_at_4": g} for c, g in zip(cg, gaps)]


GROUPS = {
    "A": dict(stage1=["SAGA", "SAGA-Muon", "SAGA-sign", "Adam(0,0.9)", "Adam(0.9,0.9)", "Adam(0.9,0.99)",
                      "diagH-SAGA-p0.5", "diagH-SAGA-p1"],
              stage2=["diagH-sign", "diagH-Adam(0.9,0.99)"]),
    "B": dict(stage1=["Adam(0.9,0.999)", "Adam(0.5,0.5)", "AdamSAGA", "Adam-rawv-cool", "Adam-rawv-const",
                      "diagG-SAGA-p0.5", "diagG-SAGA-p1", "cov-SAGA"],
              stage2=["cov-sign"]),
}


def job(args):
    from multiprocessing import Pool
    t_start = time.time()
    setup()
    out_path = ROOT / "adam" / "results" / f"n3_mnist_{args.group}.json"
    logs = []

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        logs.append(line)

    data = {"group": args.group, "reference": G["ref"], "families": {}, "coarse": {}, "confirm": {},
            "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
            "workers": args.workers, "node": platform.node()}

    def save():
        data["log"] = logs
        out_path.write_text(json.dumps(data, indent=1, allow_nan=True) + "\n")

    deadline = t_start + 60 * args.minutes
    grp = GROUPS[args.group]
    with Pool(args.workers) as pool:
        T = Tuner(pool, log)
        fixed = fixed_grids()
        for stage in ("stage1", "stage2"):
            for name in grp[stage]:
                if time.time() > deadline - 360:
                    log(f"skip {name}: too close to the deadline")
                    continue
                fam = FAMILIES[name]
                deltas = [None]
                if fam["kind"] == "diag":
                    deltas = list(DELTAS_DIAG)
                elif fam["kind"] == "cov":
                    deltas = list(DELTAS_COV)
                elif fam["kind"] in ("dsign", "dadam"):
                    deltas = [data["families"].get("diagH-SAGA-p0.5", {}).get("selected", {}).get("delta", 1e-3)]
                elif fam["kind"] == "csign":
                    deltas = [data["families"].get("cov-SAGA", {}).get("selected", {}).get("delta", 1e-2)]
                if name in fixed:
                    grid = fixed[name]
                else:
                    grid = []
                    for dl in deltas:
                        centre, coarse = centre_from_coarse(T, name, dl, log)
                        data["coarse"][f"{name}|{dl}"] = coarse
                        if fam["cooled"]:
                            grid += fine_grid(name, centre, dl, lo=-3, hi=2)
                        else:
                            grid += fine_grid(name, centre, dl, lo=-4, hi=3)
                data["families"][name] = tune_family(T, name, grid, log)
                save()
        # confirmation: selected (and oracle) configurations on the fresh seeds, 65 passes
        todo = []
        for name, fr in data["families"].items():
            for label in ("selected", "oracle"):
                if label in fr and not (label == "oracle" and key(fr["oracle"]) == key(fr["selected"])):
                    todo += [(name + ("" if label == "selected" else " [oracle]"), name, fr[label], s)
                             for s in SEEDS]
        log(f"confirmation: {len(todo)} runs")
        res = list(pool.imap_unordered(_work, [(nm, c, s, PASSES, False) for (_, nm, c, s) in todo]))
        bykey = {}
        for (lab, nm, c, s) in todo:
            bykey.setdefault(lab, {"family": nm, "cfg": c, "runs": []})
        for r in res:
            for (lab, nm, c, s) in todo:
                if nm == r["name"] and key(c) == key(r["cfg"]) and s == r["seed"]:
                    bykey[lab]["runs"].append(r)
                    break
        data["confirm"] = bykey
        save()
    # timing on one process (the pool is closed): 2 passes of each confirmed configuration, seed 10
    log("timing")
    timing = {}
    for lab, v in data["confirm"].items():
        r = run(v["family"], v["cfg"], 10, 3)
        timing[lab] = r["seconds_per_update"]
    data["timing_one_process"] = timing
    data["wall_seconds"] = time.time() - t_start
    save()
    log("done")


def setup():
    X, y = load()
    G["X"], G["y"] = X, y
    G["ref"] = reference()
    G["fref"] = G["ref"]["objective"]
    C = np.eye(K) - np.full((K, K), 1.0 / K)
    G["Q"] = np.linalg.qr(C[:, :K - 1])[0]
    S = (X.T @ X) / X.shape[0]
    h, V = np.linalg.eigh(S)
    G["cov_eig"] = (np.maximum(h, 0.0), V)


# ------------------------------------------------------------------ summaries
def summarize(runs):
    out = {"seeds": [r["seed"] for r in runs], "status": [r["status"] for r in runs]}
    for t in TARGETS:
        p = [pass_to(r["points"], t) for r in runs]
        hit = [x for x in p if x is not None]
        out[f"passes_to_{t:g}"] = {"median": float(np.median(hit)) if hit else None, "reached": len(hit),
                                   "per_seed": p}
    fin = [r["points"][-1][3] for r in runs if r["points"]]
    out["final_gap_median"] = float(np.median(fin)) if fin else None
    out["final_gap_range"] = [float(min(fin)), float(max(fin))] if fin else None
    out["seconds_per_update_in_pool"] = float(np.median([r["seconds_per_update"] for r in runs]))
    return out


def merge(args):
    parts = [ROOT / "adam" / "results" / f"n3_mnist_{g}.json" for g in ("A", "B")]
    datas = [json.loads(p.read_text()) for p in parts if p.exists()]
    setup_data = {}
    if REF.exists():
        G["X"], G["y"] = load()
        setup_data = reference()
        G["fref"] = setup_data["objective"]
        setup_data["lbfgs"] = lbfgs_trace(G["fref"])
    out = {"description": "N3, Adam study: table-fed coordinatewise steps vs SAGA and SAGA-Muon, ridge softmax MNIST",
           "protocol": {"batch": B, "lambda": LAM, "tuning_passes": TUNE_PASSES, "passes": PASSES,
                        "tuning_seeds": TUNE_SEEDS, "confirmation_seeds": SEEDS, "q_grid": QS,
                        "deltas_diag": DELTAS_DIAG, "deltas_cov": DELTAS_COV,
                        "checkpoint_columns": ["steps", "passes", "loop_seconds", "F_minus_F_ref"]},
           "reference": setup_data, "groups": {}, "summary": {}}
    for d in datas:
        g = d["group"]
        out["groups"][g] = {k: d[k] for k in ("platform", "numpy", "scipy", "workers", "node", "log",
                                              "wall_seconds", "timing_one_process", "coarse") if k in d}
        for name, fr in d["families"].items():
            out.setdefault("families", {})[name] = fr
        for lab, v in d["confirm"].items():
            out.setdefault("confirm", {})[lab] = v
            s = summarize(v["runs"])
            s["cfg"] = v["cfg"]
            s["family"] = v["family"]
            s["seconds_per_update_one_process"] = d.get("timing_one_process", {}).get(lab)
            fr = d["families"][v["family"]]
            if lab.endswith("[oracle]"):
                s["at_lr_edge"], s["at_q_edge"] = fr.get("oracle_at_lr_edge"), fr.get("oracle_at_q_edge")
            else:
                s["at_lr_edge"] = fr.get("selected_at_lr_edge")
                s["at_q_edge"] = fr.get("selected_at_q_edge")
                s["at_delta_edge"] = fr.get("selected_at_delta_edge")
            out["summary"][lab] = s
    OUT.write_text(json.dumps(out, indent=1, allow_nan=True) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    report(args)


def report(args):
    d = json.loads(OUT.read_text())
    ref = d["reference"]
    print(f"F_ref = {ref.get('objective')!r}, certificate {ref.get('gap_upper_bound'):.3g}, "
          f"paper difference {ref.get('difference_to_paper'):.3g}")
    if "lbfgs" in ref:
        print("L-BFGS evaluations to targets:", ref["lbfgs"]["evaluations_to_target"],
              "best gap after 65:", f"{ref['lbfgs']['best_so_far'][-1]:.3g}")
    fmt = "{:<30} {:<44} {:>13} {:>13} {:>13} {:>10} {:>8} {:>6}"
    print(fmt.format("method", "configuration", "1e-3", "1e-4", "1e-6", "final", "us/upd", "edge"))
    for lab, s in d["summary"].items():
        cells = []
        for t in TARGETS:
            p = s[f"passes_to_{t:g}"]
            cells.append(f"{p['median']:.1f} ({p['reached']}/5)" if p["median"] is not None else f"- (0/5)")
        us = s.get("seconds_per_update_one_process")
        edge = ",".join(k[3:] for k in ("at_lr_edge", "at_q_edge", "at_delta_edge") if s.get(k))
        print(fmt.format(lab, json.dumps(s["cfg"]), *cells, f"{s['final_gap_median']:.2g}",
                         f"{1e6 * us:.0f}" if us else "-", edge or "-"))


def smoke(args):
    setup()
    print(f"F_ref {G['fref']!r} certificate {G['ref']['gap_upper_bound']:.3g}", flush=True)
    tests = [("SAGA", {"lr": 1.25}), ("SAGA-Muon", {"lr": 0.04, "q": 0.85}), ("SAGA-sign", {"lr": 1e-3, "q": 0.85}),
             ("Adam(0.9,0.99)", {"lr": 1e-3, "q": 0.85}), ("AdamSAGA", {"lr": 1e-3}),
             ("Adam-rawv-cool", {"lr": 1e-3, "q": 0.85}), ("diagH-SAGA-p0.5", {"lr": 0.05, "delta": 1e-3}),
             ("diagG-SAGA-p1", {"lr": 0.01, "delta": 1e-3}), ("cov-SAGA", {"lr": 1e-3, "delta": 1e-2}),
             ("diagH-sign", {"lr": 1e-4, "q": 0.85, "delta": 1e-3}), ("cov-sign", {"lr": 1e-3, "q": 0.85,
                                                                                  "delta": 1e-2})]
    for name, cfg in tests[: args.n]:
        r = run(name, cfg, 0, args.passes)
        print(f"{name:<18} {cfg}: gap {r['points'][-1][3]:.3e} after {r['points'][-1][1]:.2f} passes, "
              f"{1e6 * r['seconds_per_update']:.0f} us/update, {r['status']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("ref")
    s = sub.add_parser("smoke")
    s.add_argument("--passes", type=int, default=3)
    s.add_argument("-n", type=int, default=99)
    j = sub.add_parser("job")
    j.add_argument("--group", choices=sorted(GROUPS), required=True)
    j.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    j.add_argument("--minutes", type=float, default=50)
    sub.add_parser("merge")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.what == "ref":
        G["X"], G["y"] = load()
        r = reference()
        print(json.dumps(r, indent=1))
    elif a.what == "smoke":
        smoke(a)
    elif a.what == "job":
        job(a)
    elif a.what == "merge":
        merge(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
