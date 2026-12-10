"""Phase C of the two-batch study: Muon's recipe (fixed lengths on a geometric cooldown) on the deck's benchmark.

Instance "ls-cond" of muon/experiments/exp_M9_schedule.py (slide 11 of the talk): ridge least squares, n = 200,
W in R^{8 x 40}, kappa = 1e4. Step W <- W - lr_0 q^(passes) O_t with the exact polar factor (the lab's `orth`, method
'svd'), no momentum, 300 passes of the data (one pass = n per-sample gradients, so a method that uses 2b gradients
per step takes half as many steps as one that uses b). Precision = ||W - W_*||_F^2 / ||W_0 - W_*||_F^2 at the end.

Methods: muon_b, muon_2b, R1, R2 (see tb_lib; batches drawn with replacement), saga_muon (polar factor of the SAGA
estimator, b distinct indices, table filled at W_0 = 0 and charged one pass: a table method takes the steps of 299
passes and its cooldown starts at q^1), saga_euclid (Euclidean SAGA, constant step c / R^2 with c on a grid of factors
of 2, R^2 the per-sample smoothness constant of the lab).
Every cooldown method is run on the same grid of (q, lr_0). "final" is the value at the last iterate. The grid, the
seeds and the rule (cell selected on ten seeds, reported on ten other seeds) of the report are in tb_slurm.py and
tb_merge.py; the standalone main below is the first, smaller version of 2026-12-09.

Usage: python3 phaseC_cooldown.py [--workers 4] [--passes 300]
Output: results/bias_law/two_batch/phaseC_cooldown.json
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in (ROOT, os.path.join(ROOT, "muon"), os.path.join(ROOT, "muon", "experiments")):
    sys.path.insert(0, p)
import common as C  # noqa: E402
from lab import polar as LP  # noqa: E402

OUT = os.path.join(ROOT, "results", "bias_law", "two_batch")
SQ2 = float(np.sqrt(2.0))
SPEC = C.spec("ls", 200, 40, 8, 1e4, 2.0)                    # "ls-cond"
QS = (0.8, 0.9, 0.95)                                        # M9 selected q = 0.8 for the polar map with the table
LR0S = (0.03, 0.1, 0.3, 1.0, 3.0)                            # half-decades, as M9 (its selections: 0.3 at b = 1, 1.0 at b = 16)
CS = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0)                    # Euclidean SAGA: gamma = c / R^2 (textbook: c = 1/4)
SEEDS = (10, 11, 12, 13, 14)
BATCHES = (8, 16)                                            # b >= K = 8: a smaller batch has a rank-deficient gradient
COOL = ("muon_b", "muon_2b", "R1", "R2", "saga_muon")
MID = {m: i for i, m in enumerate(COOL + ("saga_euclid",))}


def polar(M):
    """Exact polar factor, reduced on the singular values above 1e-15 times the largest (as the lab's `polar_svd`;
    inlined for speed and checked against `LP.orth(M, method='svd')` in `process/smoke_C.py`)."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if s[0] == 0.0:
        return np.zeros_like(M)
    keep = s > 1e-15 * s[0]
    return (U[:, keep]) @ Vt[keep]


def run(task):
    method, b, q, lr0, seed, passes = task
    prob = C.problem(SPEC)
    X, n, lam, Ws = prob.X, prob.n, prob.lam, prob.W_star
    Yt = prob._targets(None)                                      # least squares: residual rows are W x_i - y_i

    def grad(W, idx):                                            # = prob.grad_batch(W, idx), inlined (checked in smoke_C)
        Xb = X[idx]
        return (Xb @ W.T - Yt[idx]).T @ Xb / len(idx) + lam * W
    W = np.zeros((prob.K, prob.d))
    D0 = float(np.sum((W - Ws) ** 2))
    rng = np.random.default_rng(np.random.SeedSequence([seed, MID[method], b]))
    g = b if method in ("muon_b", "saga_muon", "saga_euclid") else 2 * b      # per-sample gradients per step
    table = method.startswith("saga")
    p0 = 1.0 if table else 0.0                                   # passes already spent: the full gradient of the table
    steps = int(round((passes - p0) * n / g))
    if table:
        rtab = prob.loss_residuals(W)                           # table at W_0: one full gradient
        zbar = rtab.T @ X / n
        gamma = None if method == "saga_muon" else lr0 / prob.R2  # for saga_euclid `lr0` carries the constant c
    trace, marks = [], []
    t0 = time.time()
    for t in range(steps):
        if table:
            idx = rng.choice(n, b, replace=False) if b > 1 else rng.integers(0, n, 1)
            Xb = X[idx]
            Rnew = Xb @ W.T - Yt[idx]
            diff = (Rnew - rtab[idx]).T @ Xb
            omega = diff / b + zbar + lam * W
            if method == "saga_muon":
                W = W - lr0 * q ** (p0 + t * g / n) * polar(omega)
            else:
                W = W - gamma * omega
            zbar = zbar + diff / n
            rtab[idx] = Rnew
        else:
            idx = rng.integers(0, n, g)
            G1 = grad(W, idx[:b])
            if method == "muon_b":
                O = polar(G1)
            else:
                G2 = grad(W, idx[b:])
                Pm = polar(0.5 * (G1 + G2))
                if method == "muon_2b":
                    O = Pm
                elif method == "R1":
                    O = SQ2 * Pm - polar(G1)
                else:
                    O = SQ2 * Pm - 0.5 * (polar(G1) + polar(G2))
            W = W - lr0 * q ** (t * g / n) * O
        if ((t + 1) * g) // n > (t * g) // n or t == steps - 1:   # a pass boundary is crossed, or the last step
            trace.append(float(np.sum((W - Ws) ** 2)) / D0)
            marks.append(p0 + (t + 1) * g / n)
            if not np.isfinite(trace[-1]) or trace[-1] > 1e12:
                break
    tr = np.array(trace); mk = np.array(marks)
    at = {str(p): float(tr[np.searchsorted(mk, p - 1e-9)]) for p in (10, 30, 100, 200, 300) if p <= mk[-1] + 1e-9}
    return {"method": method, "b": b, "q": q, "lr0": lr0, "seed": seed, "passes": passes, "final": float(tr[-1]),
            "passes_done": float(mk[-1]), "steps": steps, "min": float(np.nanmin(tr)), "at_pass": at,
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--passes", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tasks = [(m, b, q, lr0, s, a.passes) for b in BATCHES for m in COOL for q in QS for lr0 in LR0S for s in SEEDS]
    tasks += [("saga_euclid", b, 1.0, c, s, a.passes) for b in BATCHES for c in CS for s in SEEDS]
    tasks.sort(key=lambda x: x[1])                                # the smaller batch (longer runs) first
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, tasks, chunksize=1)):
            rows.append(r)
            if (i + 1) % 40 == 0:
                print(f"  {i + 1}/{len(tasks)} runs, {time.time() - t0:.0f} s", flush=True)
    summ = []
    for b in BATCHES:
        for m in COOL + ("saga_euclid",):
            cells = []
            keys = sorted({(r["q"], r["lr0"]) for r in rows if r["method"] == m and r["b"] == b})
            for (q, lr0) in keys:
                v = np.array([r["final"] for r in rows if (r["method"], r["b"], r["q"], r["lr0"]) == (m, b, q, lr0)])
                v = np.where(np.isfinite(v), v, np.inf)
                cells.append({"q": q, "lr0": lr0, "median": float(np.median(v)), "min": float(v.min()),
                              "max": float(v.max()), "seeds": int(len(v))})
            best = min(cells, key=lambda c: c["median"])
            summ.append({"method": m, "b": b, "best": best, "grid": cells})
            print(f"b={b:2d} {m:12s} best median final rel. dist^2 = {best['median']:.3e} [{best['min']:.1e}, {best['max']:.1e}] "
                  f"at q={best['q']}, lr0 (or c)={best['lr0']}")
    prob = C.problem(SPEC)
    res = {"instance": "ls-cond: " + C.spec_tag(SPEC), "passes": a.passes, "seeds": list(SEEDS), "q_grid": list(QS),
           "lr0_grid": list(LR0S), "saga_c_grid": list(CS), "R2": prob.R2, "map": "exact polar factor (lab orth 'svd')",
           "momentum": "none", "sampling": "with replacement without a table; b distinct indices with a table",
           "summary": summ, "runs": rows, "seconds": time.time() - t0}
    with open(os.path.join(OUT, "phaseC_cooldown.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"written phaseC_cooldown.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
