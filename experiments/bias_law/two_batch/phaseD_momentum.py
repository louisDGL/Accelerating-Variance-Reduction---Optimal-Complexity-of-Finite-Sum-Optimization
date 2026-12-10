"""Phase D of the two-batch study (optional): the same comparison with momentum, on the finite sum of Figure 3.

Exponential moving averages M <- beta M + (1 - beta) G of the half-batch gradients (M1 of G1, M2 of G2; the average of
the full batch is their mean, the filter being linear). Directions, with the decaying lengths of phase B:
    mom_muon_b    polar(M1)
    mom_muon_2b   polar((M1 + M2)/2)
    mom_R1        sqrt(2) polar((M1 + M2)/2) - polar(M1)
    mom_R2        sqrt(2) polar((M1 + M2)/2) - (polar(M1) + polar(M2))/2
The bias law gives Muon with momentum a limit gradient g_*/b_eff, b_eff = b (1 + beta + beta^2)/(1 - beta^2); the
weight sqrt(2) is the same as without momentum if both the slope and the offset of the mean field scale with b at
fixed beta as they do without momentum (formal; this phase only measures).

Usage: python3 phaseD_momentum.py [--T 60000] [--chains 128] [--beta 0.9] [--workers 4]
Output: results/bias_law/two_batch/phaseD_momentum.json
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from tb_lib import ROOT, SQ2, ls_problem, length, polar2

OUT = os.path.join(ROOT, "results", "bias_law", "two_batch")
METHODS = ("mom_muon_b", "mom_muon_2b", "mom_R1", "mom_R2")
BATCHES = (1, 2, 4, 8)
X, Y, W_LS, SIG = ls_problem()
N, D = X.shape
K = Y.shape[1]


def nuc(M):
    return float(np.linalg.svd(M, compute_uv=False).sum())


def pooled_bias(tail):
    C = tail.shape[0]
    tot = tail.sum(0)
    est = nuc((tot / C - W_LS) @ SIG)
    loo = np.array([nuc(((tot - tail[i]) / (C - 1) - W_LS) @ SIG) for i in range(C)])
    return est, float(np.sqrt((C - 1) / C * ((loo - loo.mean()) ** 2).sum()))


def run_task(args):
    method, b, T, C, beta, seed = args
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4, METHODS.index(method), b]))
    W = np.zeros((C, K, D)); M1 = np.zeros((C, K, D)); M2 = np.zeros((C, K, D))
    acc = np.zeros((C, K, D)); half = None
    t0 = time.time()
    for t in range(1, T + 1):
        m = b if method == "mom_muon_b" else 2 * b
        B = rng.integers(0, N, (C, m))
        XB = X[B]
        R = np.einsum('ckd,cmd->cmk', W, XB) - Y[B]
        M1 = beta * M1 + (1 - beta) * np.einsum('cmk,cmd->ckd', R[:, :b], XB[:, :b]) / b
        if method == "mom_muon_b":
            O = polar2(M1)
        else:
            M2 = beta * M2 + (1 - beta) * np.einsum('cmk,cmd->ckd', R[:, b:], XB[:, b:]) / b
            Pm = polar2(0.5 * (M1 + M2))
            if method == "mom_muon_2b":
                O = Pm
            elif method == "mom_R1":
                O = SQ2 * Pm - polar2(M1)
            else:
                O = SQ2 * Pm - 0.5 * (polar2(M1) + polar2(M2))
        W = W - length(t) * O
        acc += W
        if t == T // 2:
            half = acc.copy()
    tail = (acc - half) / (T - T // 2)
    est, se = pooled_bias(tail)
    dl = np.linalg.norm(W - W_LS, axis=(1, 2))
    return {"method": method, "b": b, "T": T, "chains": C, "beta": beta, "bias": est, "bias_se": se,
            "last_dist_median": float(np.median(dl)), "tail_dist_mean": float(np.linalg.norm(tail - W_LS, axis=(1, 2)).mean()),
            "seconds": time.time() - t0, "tail": tail, "last": W}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=60000)
    ap.add_argument("--chains", type=int, default=128)
    ap.add_argument("--beta", type=float, default=0.9)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261209)
    a = ap.parse_args()
    tasks = [(m, b, a.T, a.chains, a.beta, a.seed) for b in BATCHES for m in METHODS]
    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(run_task, tasks, chunksize=1):
            r.pop("tail"); r.pop("last")
            rows.append(r)
            print(f"  {r['method']:12s} b={r['b']}: bias {r['bias']:.3e} +- {r['bias_se']:.1e}  last-iterate distance "
                  f"{r['last_dist_median']:.3e}  ({r['seconds']:.0f} s)", flush=True)
    beff = lambda b: b * (1 + a.beta + a.beta ** 2) / (1 - a.beta ** 2)
    with open(os.path.join(OUT, "phaseD_momentum.json"), "w") as fh:
        json.dump({"T": a.T, "chains": a.chains, "beta": a.beta, "seed": a.seed, "b_eff": {str(b): beff(b) for b in BATCHES},
                   "rows": sorted(rows, key=lambda r: (r["b"], r["method"])), "seconds": time.time() - t0}, fh, indent=1)
    print(f"written phaseD_momentum.json ({time.time() - t0:.0f} s)")
