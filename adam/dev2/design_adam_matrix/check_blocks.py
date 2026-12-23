"""Check of the class-block path of _amat.py (the path of table_adam_fisher for K > 2) against an independent,
direct implementation of the recurrences written from the description of the note (Section 3.1): one linear solve
per class and per update, no carried whitened moment, no Cholesky inverse.
  bash adam/tools/calc.sh -t 5 python3 work/check_blocks.py DATASET PASSES [rho lr]
Prints the number of updates, how many are made after the table is complete, and the largest entrywise difference
of the final iterates."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "adam", "bench"), os.path.join(ROOT, "adam", "bench", "methods")):
    sys.path.insert(0, p)
import core  # noqa: E402
import _amat  # noqa: E402
import table_adam_fisher as M  # noqa: E402


def reference(prob, rho, lr, seed, updates):
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    b1, b2s, tau = 0.9, 0.9, 1.0
    nmat = K if K > 2 else 1
    rv = min(10.0 * d, 0.1 * n / nmat)
    b2 = max(0.5, 1.0 - b / rv)
    cap = max(1, min(int(round(0.5 * n / b)), int(round(n / rv))))
    W, m = np.zeros((K, d)), np.zeros((K, d))
    R, Gbar = np.zeros((n, K)), np.zeros((K, d))
    s0 = int(min(n, 10 * d))
    r0 = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    rows0 = None if s0 >= n else np.sort(r0.choice(n, s0, replace=False))
    G0 = prob.weighted_gram(rows0) / s0
    if K == 2:
        A = [0.5 * G0]                                  # 2 p (1 - p) at p = 1/2
    else:
        A = [2.0 * (1.0 / K) * (1.0 - 1.0 / K) * G0 for _ in range(K)]
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[2])
    stream = core.batches(prob, seed, b, "rr")
    pos, seen, filled, due, sg, after = 0, 0, False, 0, 0.0, 0
    I = np.eye(d)
    for t in range(1, updates + 1):
        idx = next(stream)
        nb = len(idx)
        cur = prob.residuals(W, idx)
        if filled:
            after += 1
            lr_t = lr / (1.0 + 5.0 * (pos / b) * b / n)
            dl = prob.backproject(cur - R[idx], idx)
            g = Gbar + lam * W + (1.0 - pos / n) * dl / nb
            pos = pos + nb if pos + nb < n else 0
        else:
            lr_t = 1.0 / (1.0 + (t - 1) / 8.0)
            dl = prob.backproject(cur, idx)
            g = dl / nb + lam * W
            seen += nb
        Gbar += dl / n
        R[idx] = cur
        if nb < b:
            lr_t *= nb / b
        m = b1 * m + (1 - b1) * g
        if t - 1 >= due:
            if filled:
                Pall = prob.probabilities(R)
                if K == 2:
                    wall = [np.maximum(1.0 - np.einsum("ij,ij->i", Pall, Pall), 0.0)]
                else:
                    wall = [2.0 * Pall[:, k] * (1.0 - Pall[:, k]) for k in range(K)]
                for k in range(len(A)):
                    cum = np.cumsum(wall[k])
                    draws = np.minimum(np.searchsorted(cum, rng.random(nb) * cum[-1], side="right"), n - 1)
                    A[k] = b2 * A[k] + (1 - b2) * (cum[-1] / n) * prob.weighted_gram(draws) / nb
            else:
                Pm = prob.probabilities(cur, idx)
                if K == 2:
                    wb = [np.maximum(1.0 - np.einsum("ij,ij->i", Pm, Pm), 0.0)]
                else:
                    wb = [2.0 * Pm[:, k] * (1.0 - Pm[:, k]) for k in range(K)]
                for k in range(len(A)):
                    A[k] = b2 * A[k] + (1 - b2) * prob.weighted_gram(idx, wb[k]) / nb
            due = min(max(t, int(math.ceil(1.2 * t))), t - 1 + cap)
            H = [A[k] + (lam + rho * np.trace(A[k]) / d) * I for k in range(len(A))]
        mh = m / (1 - b1 ** t)
        Gp = np.stack([np.linalg.solve(H[k if K > 2 else 0], g[k]) for k in range(K)])
        D = np.stack([np.linalg.solve(H[k if K > 2 else 0], mh[k]) for k in range(K)])
        sg = b2s * sg + (1 - b2s) * float(np.vdot(g, Gp))
        sh = sg / (1 - b2s ** t)
        if sh > 0.0:
            D = D * min(1.0, max(float(np.vdot(mh, D)), 0.0) / sh)
        D = D / math.sqrt(1.0 + max(sh, 0.0) / tau ** 2)
        S = lr_t * D
        S = S - S.mean(axis=0, keepdims=True)
        W = W - S
        if not filled and seen >= n:
            filled = True
    return W, after


ds, passes = sys.argv[1], float(sys.argv[2])
rho, lr = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.124, 0.7)
prob = core.load_problem(ds)
for seed in (0, 1):
    rec = core.Recorder(prob, budget=passes, stop_gap=0.0)
    We = _amat.run_amat(prob, {"rho": rho, "lr": lr}, seed, rec, M.FIXED).copy()
    rec.finish()
    upd = _amat.LAST["updates"]
    Wr, after = reference(prob, rho, lr, seed, upd)
    print(f"{ds} K={prob.K} d={prob.d} rho={rho:g} lr={lr:g} seed={seed}: {upd} updates ({after} after the table is "
          f"complete), {_amat.LAST['refreshes']} updates of V, final gap of the engine {rec.points[-1][2]:.3e}, "
          f"largest |W_engine - W_reference| = {np.abs(We - Wr).max():.3e} (largest |W| = {np.abs(We).max():.3e})", flush=True)
