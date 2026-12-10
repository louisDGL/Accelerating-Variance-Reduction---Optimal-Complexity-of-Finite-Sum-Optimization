"""Phase B of the two-batch study: where the iterations go, on the finite sum of the paper's Figure 3(b)-(c).

Problem (muon/theory_checks/make_paper_figures.py, `ls_problem`): unregularized least squares with an intercept and
skewed residuals, n = 2000, W in R^{2 x 3}; minimizer W_LS; grad F(W) = (W - W_LS) Sigma.

Two computations.
(1) `zeros`: the zero of each mean field on this instance, W -> E[direction(W)], with S fixed nested pairs of
    half-batches drawn with replacement (common random numbers) and a root finder started at W_LS; the bias of a
    method is the nuclear norm of grad F at its zero. Fields: muon_b, muon_2b, corrected (R1 and R2 have the same
    mean field), naive.
(2) `runs`: the stochastic iterations with the decaying fixed lengths of the paper, eta_t = 0.3 (1 + t/200)^(-3/4),
    `chains` independent runs in parallel, tail average over (t/2, t] at each checkpoint t.
      without a table (batches with replacement, as the paper's `run_minibatch`): muon_b, muon_2b, R1, R2, naive;
      with a SAGA table (batches of b distinct indices, as the paper's `run_saga`; table filled at W = 0):
        saga_muon_fixed  polar factor of the SAGA estimator, same decaying lengths,
        saga_muon_nuc    nuclear-scaled length gamma ||estimator||_*, gamma = 1/(3 max_i |x_i|^2) (paper's choice),
        saga_euclid      Euclidean SAGA, constant step 1/(4 max_i |x_i|^2) (the textbook step).
    Stored per method, batch size and checkpoint: the tail average and the last iterate of every chain.

Usage: python3 phaseB_dynamics.py zeros [--S 1000000] [--reps 4] [--workers 8]
       python3 phaseB_dynamics.py runs  [--T 100000] [--chains 256] [--chains_saga 64] [--workers 8]
Output: results/bias_law/two_batch/phaseB_zeros.json, phaseB_runs.npz (+ phaseB_runs_meta.json)
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import root

from tb_lib import (ROOT, SQ2, NOTABLE, COST, ls_problem, weighted_lad, length, polar2, direction, distinct_batches)

OUT = os.path.join(ROOT, "results", "bias_law", "two_batch")
BATCHES = (1, 2, 4, 8, 16, 32)
MID = {m: i for i, m in enumerate(NOTABLE + ("saga_muon_fixed", "saga_muon_nuc", "saga_euclid"))}
X, Y, W_LS, SIG = ls_problem()
N, D = X.shape
K = Y.shape[1]


def set_instance(seed=4, n=2000):
    """Replaces the instance (module globals): ls_problem(n, seed); seed 4 is the paper's Figure 3."""
    global X, Y, W_LS, SIG, N, D, K
    X, Y, W_LS, SIG = ls_problem(n=n, seed=seed)
    N, D = X.shape
    K = Y.shape[1]


def gnorm(W):
    """Nuclear norm of grad F(W) = (W - W_LS) Sigma."""
    return float(np.linalg.svd((W - W_LS) @ SIG, compute_uv=False).sum())


# ----------------------------------------------------------------------------------------------------------------------
# (1) zeros of the mean fields on the instance
# ----------------------------------------------------------------------------------------------------------------------
def zero_task(args):
    b, rep, S, seed = args
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1, b, rep]))
    A1 = np.empty((S, D, D)); A2 = np.empty((S, D, D)); C1 = np.empty((S, K, D)); C2 = np.empty((S, K, D))
    chunk = 100000
    for s0 in range(0, S, chunk):
        m = min(chunk, S - s0)
        B = rng.integers(0, N, (m, 2 * b))
        XB, YB = X[B], Y[B]
        A1[s0:s0 + m] = np.einsum('sbi,sbj->sij', XB[:, :b], XB[:, :b]) / b
        A2[s0:s0 + m] = np.einsum('sbi,sbj->sij', XB[:, b:], XB[:, b:]) / b
        C1[s0:s0 + m] = np.einsum('sbk,sbj->skj', YB[:, :b], XB[:, :b]) / b
        C2[s0:s0 + m] = np.einsum('sbk,sbj->skj', YB[:, b:], XB[:, b:]) / b
    one = (b == 1)

    cache = {}

    def fields(w):
        key = w.tobytes()
        if key not in cache:
            cache.clear()
            Wm = w.reshape(K, D)[None]
            G1, G2 = Wm @ A1 - C1, Wm @ A2 - C2
            P1 = polar2(G1, one).mean(0); P2 = polar2(G2, one).mean(0); Pm = polar2(0.5 * (G1 + G2)).mean(0)
            cache[key] = (0.5 * (P1 + P2), Pm)                      # Phi_b (2 S samples), Phi_2b (S samples)
        return cache[key]

    kinds = {"muon_b": lambda w: fields(w)[0], "muon_2b": lambda w: fields(w)[1],
             "corrected": lambda w: SQ2 * fields(w)[1] - fields(w)[0],
             "naive": lambda w: 2.0 * fields(w)[1] - fields(w)[0]}
    out = {"b": b, "rep": rep}
    for name, fld in kinds.items():
        sol = root(lambda w: fld(w).reshape(-1), W_LS.reshape(-1), method='hybr', tol=1e-10, options={'maxfev': 400})
        Wz = sol.x.reshape(K, D)
        out[name] = {"gnorm": gnorm(Wz), "dist": float(np.linalg.norm(Wz - W_LS)), "W": Wz.tolist(),
                     "residual": float(np.linalg.norm(fld(sol.x))), "success": bool(sol.success)}
    return out


def do_zeros(a):
    t0 = time.time()
    W_lad = weighted_lad(X, Y, W_LS)
    tasks = [(b, rep, a.S, a.seed) for b in BATCHES + (64,) for rep in range(a.reps)]
    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(zero_task, tasks, chunksize=1):
            rows.append(r)
            print(f"  b={r['b']:2d} rep={r['rep']}: " + "  ".join(f"{k} b|g|*={r['b'] * r[k]['gnorm']:.4f}"
                  for k in ("muon_b", "muon_2b", "corrected", "naive")) + f"  ({time.time() - t0:.0f} s)", flush=True)
    summ = []
    for b in sorted({r["b"] for r in rows}):
        rb = [r for r in rows if r["b"] == b]
        row = {"b": b, "reps": len(rb)}
        for k in ("muon_b", "muon_2b", "corrected", "naive"):
            g = np.array([r[k]["gnorm"] for r in rb])
            Wmean = np.mean([r[k]["W"] for r in rb], axis=0)
            row[k] = {"gnorm_mean": float(g.mean()), "gnorm_se": float(g.std(ddof=1) / np.sqrt(len(g))),
                      "gnorm_of_mean_root": gnorm(Wmean), "all_success": bool(all(r[k]["success"] for r in rb)),
                      "max_residual": float(max(r[k]["residual"] for r in rb))}
        summ.append(row)
    res = {"instance": "ls_problem(n=2000, seed=4) of muon/theory_checks/make_paper_figures.py", "S_pairs": a.S,
           "reps": a.reps, "seed": a.seed, "sampling": "with replacement",
           "exact_b1": {"gnorm_W_lad": gnorm(W_lad), "dist_lad_ls": float(np.linalg.norm(W_lad - W_LS))},
           "summary": summ, "replications": rows, "seconds": time.time() - t0}
    with open(os.path.join(OUT, "phaseB_zeros.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"exact batch-one zero (weighted LAD): |grad F|_* = {gnorm(W_lad):.5f}")
    for row in summ:
        print(f"b={row['b']:2d}: " + "  ".join(f"{k} {row[k]['gnorm_mean']:.5f}+-{row[k]['gnorm_se']:.5f}"
              for k in ("muon_b", "muon_2b", "corrected", "naive")))
    print(f"written phaseB_zeros.json ({time.time() - t0:.0f} s)")


# ----------------------------------------------------------------------------------------------------------------------
# (2) stochastic runs
# ----------------------------------------------------------------------------------------------------------------------
def run_task(args):
    method, b, T, C, seed, checkpoints = args
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2, MID[method], b]))
    cps = sorted(checkpoints)
    halves = {c // 2 for c in cps}
    W = np.zeros((C, K, D)); acc = np.zeros((C, K, D)); saved = {}; tail = {}; last = {}
    t0 = time.time()
    table = method.startswith("saga")
    if table:
        Rtab = np.broadcast_to(-Y, (C, N, K)).copy()               # stored residuals at W = 0
        Zbar = np.einsum('cnk,nd->ckd', Rtab, X) / N
        ar = np.arange(C)[:, None]
        xmax = float(np.max(np.sum(X * X, axis=1)))
        gamma_nuc, gamma_euc = 1.0 / (3.0 * xmax), 1.0 / (4.0 * xmax)
    for t in range(1, T + 1):
        if table:
            B = distinct_batches(rng, N, (C, b))
            XB = X[B]
            Rnew = np.einsum('ckd,cbd->cbk', W, XB) - Y[B]
            diff = np.einsum('cbk,cbd->ckd', Rnew - Rtab[ar, B], XB)
            G = diff / b + Zbar
            if method == "saga_muon_fixed":
                W = W - length(t) * polar2(G)
            elif method == "saga_muon_nuc":
                U, s, Vt = np.linalg.svd(G, full_matrices=False)
                W = W - gamma_nuc * s.sum(-1)[:, None, None] * (U @ Vt)
            else:
                W = W - gamma_euc * G
            Zbar = Zbar + diff / N
            Rtab[ar, B] = Rnew
        else:
            m = b if method == "muon_b" else 2 * b
            B = rng.integers(0, N, (C, m))
            XB = X[B]
            R = np.einsum('ckd,cmd->cmk', W, XB) - Y[B]
            G1 = np.einsum('cmk,cmd->ckd', R[:, :b], XB[:, :b]) / b
            G2 = None if method == "muon_b" else np.einsum('cmk,cmd->ckd', R[:, b:], XB[:, b:]) / b
            W = W - length(t) * direction(method, G1, G2, b)
        acc += W
        if t in halves:
            saved[t] = acc.copy()
        if t in cps:
            tail[t] = (acc - saved[t // 2]) / (t - t // 2)
            last[t] = W.copy()
    return {"method": method, "b": b, "T": T, "chains": C, "checkpoints": cps, "seconds": time.time() - t0,
            "tail": np.stack([tail[c] for c in cps]), "last": np.stack([last[c] for c in cps])}


def do_runs(a):
    t0 = time.time()
    cps = [a.T // 8, a.T // 4, a.T // 2, a.T]
    tasks = [(m, b, a.T, a.chains, a.seed, cps) for b in BATCHES for m in NOTABLE]
    tasks += [(m, b, a.T, a.chains_saga, a.seed, cps) for b in BATCHES
              for m in ("saga_muon_fixed", "saga_muon_nuc", "saga_euclid")]
    tasks.sort(key=lambda x: -x[1])                                  # the longest first
    arrays, meta = {}, []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(run_task, tasks, chunksize=1):
            key = f"{r['method']}__b{r['b']}"
            arrays[key + "__tail"] = r["tail"]; arrays[key + "__last"] = r["last"]
            meta.append({k: r[k] for k in ("method", "b", "T", "chains", "checkpoints", "seconds")})
            end = r["tail"][-1].mean(0)
            print(f"  {r['method']:16s} b={r['b']:2d}: |grad F(pooled tail average)|_* = {gnorm(end):.3e}, "
                  f"b x = {r['b'] * gnorm(end):.4f}  ({r['seconds']:.0f} s; total {time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(os.path.join(OUT, "phaseB_runs.npz"), W_LS=W_LS, SIG=SIG, **arrays)
    with open(os.path.join(OUT, "phaseB_runs_meta.json"), "w") as fh:
        json.dump({"T": a.T, "checkpoints": cps, "chains": a.chains, "chains_saga": a.chains_saga, "seed": a.seed,
                   "lengths": "eta_t = 0.3 (1 + t/200)^(-3/4)", "length_at_checkpoints": [float(length(c)) for c in cps],
                   "cost": COST, "runs": meta, "seconds": time.time() - t0}, fh, indent=1)
    print(f"written phaseB_runs.npz ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("zeros", "runs"))
    ap.add_argument("--S", type=int, default=1_000_000)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--T", type=int, default=100_000)
    ap.add_argument("--chains", type=int, default=256)
    ap.add_argument("--chains_saga", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261209)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    (do_zeros if a.mode == "zeros" else do_runs)(a)
