#!/usr/bin/env python3
"""Review of note T8, Table 2 and the rank correlations (agent vf_curvature; written without the author's code).
Spectral quantities at the stored reference minimizer (adam/results/bench/ref/*.npz), in the class basis (side K d) instead of a gauge basis:
sqrt(kappa) (gauge eigenvalues), deff, l = max_i lambda_max(M_i) from the K x K matrices S^(1/2) G_i S^(1/2), and L_B over ALL the complete
blocks of b = 128 of one permutation (the note looks at 60 blocks), next to l/b, a lower bound of the largest L_B of every partition.
Then the rank correlations of the note recomputed with its measured costs, with L_B itself added, and exact-order permutation p-values
(200000 random orders, two-sided).
Usage: python3 adam/checks/t8_verify_data.py [corr | dataset ...]   (default: codrna ijcnn1 mushrooms phishing shuttle, then corr)
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core  # noqa: E402

B = 128


def one(ds):
    pr = core.load_problem(ds)
    X, y = np.asarray(pr._X), np.asarray(pr._y)
    n, d, K, lam = pr.n, pr.d, pr.K, pr.lam
    W = np.load(os.path.join(ROOT, "adam", "results", "bench", "ref", f"{ds}__scaled__main.npz"))["W"]
    Z = X @ W.T
    P = np.exp(Z - Z.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    G = P.copy()
    G[np.arange(n), y] -= 1
    gn = np.linalg.norm(G.T @ X / n + lam * W)

    def hess(rows, w):
        Xr, Pr = X[rows], P[rows]
        H = np.zeros((K, d, K, d))
        for a in range(K):
            for c in range(a, K):
                s = -Pr[:, a] * Pr[:, c] + (Pr[:, a] if a == c else 0)
                H[a, :, c, :] = Xr.T @ (Xr * (s * w)[:, None])
                H[c, :, a, :] = H[a, :, c, :].T
        return H.reshape(K * d, K * d)
    H = hess(np.arange(n), np.full(n, 1 / n))
    h, E = np.linalg.eigh(H)
    # gauge directions 1 (x) v: exact null space of H; remove them by projection to get the gauge spectrum
    J = np.kron(np.full((K, K), 1 / K), np.eye(d))
    hg = np.linalg.eigvalsh(H + 1e6 * J)[:(K - 1) * d]
    hl = np.maximum(h, 0) + lam
    half = E * hl ** -0.5
    deff = float((np.maximum(h, 0) / hl).sum())
    Pi = ((E / hl) @ E.T).reshape(K, d, K, d)
    lm = np.zeros(n)
    for s0 in range(0, n, 4096):
        r = slice(s0, s0 + 4096)
        T = np.einsum("ij,ajck,ik->iac", X[r], Pi, X[r], optimize=True)
        q = np.sqrt(P[r])
        F = q[:, None, :] * (np.eye(K)[None] - P[r][:, :, None])   # F F^T = diag p - p p^T
        lm[r] = np.linalg.eigvalsh(np.einsum("iak,iac,icl->ikl", F, T, F, optimize=True))[:, -1]
    perm = np.random.default_rng(2024).permutation(n)
    LB = [np.linalg.eigvalsh(half.T @ (hess(perm[k * B:(k + 1) * B], np.full(B, 1 / B)) + lam * np.eye(K * d)) @ half)[-1] for k in range(n // B)]
    return (f"{ds:11s} |grad| {gn:.0e} sqrt(kappa) {np.sqrt((hg[-1] + lam) / (hg[0] + lam)):.1f} deff {deff:.2f} l {lm.max():.1f} l/n {lm.max() / n:.3f} l/b {lm.max() / B:.1f} | L_B over all {len(LB)} blocks: "
            f"median {np.median(LB):.2f} max {max(LB):.2f}; n/b {n / B:.0f} | rows with 0.0263 l_i/b >= 0.67: {(0.02633 * lm / B >= 0.67).sum()}")


# order: codrna phishing w8a protein connect4 ijcnn1 mushrooms seismic shuttle sensorless (values printed by t8_blocks.py; "all blocks": by this script)
COLS = {"L_B (max of 60 blocks)": [2.84, 17.84, 375.24, 47.59, 38.63, 5.13, 51.16, 27.97, 183.55, 455.06],
        "L_B b/n": [0.00612, 0.207, 0.965, 0.343, 0.0732, 0.0131, 0.806, 0.0454, 0.54, 0.996],
        "L_B (max, all blocks)": [3.34, 21.62, 375.24, 47.48, 59.45, 5.79, 51.16, 91.61, 331.35, 456.56],
        "L_B all blocks, b/n": [0.00718, 0.250, 0.965, 0.342, 0.1126, 0.0148, 0.806, 0.1488, 0.975, 0.999],
        "l": [242.6, 1825.5, 48027.5, 5999.5, 6313.0, 583.0, 6524.2, 11663.2, 42411.1, 58439.9],
        "l/n": [0.00407, 0.165, 0.965, 0.338, 0.0934, 0.0117, 0.803, 0.148, 0.975, 0.999],
        "deff": [7.90, 38.75, 251.61, 691.84, 165.97, 21.99, 54.78, 97.39, 34.88, 267.76],
        "D": [8, 68, 300, 712, 252, 22, 112, 100, 54, 480],
        "c_-": [0.822, 0.599, 0.129, 0.612, 0.489, 0.778, 0.583, 0.273, 0.0961, 0.0211],
        "psi": [0.0201, 0.102, 0.951, 0.121, 0.588, 0.258, 0.707, 0.653, 0.94, 0.995],
        "certificate k(1/2)/k(1)": [23.3, 15.7, 28.5, 17.5, 157, 4.77, 2.46, 30.7, 50.2, 54.2]}
T1 = [2.72, 7.369, 34.83, 13.23, 4.576, 3.282, 8.889, 5.592, 12.66, 207.2]
TH = [3.238, 9.126, 18.66, 48.63, 4.577, 3.022, 9.74, 5.103, 11.63, 97.05]
GATE = [2.205, 6.484, 17.04, 10.84, 5.253, 2.763, 7.324, 5.305, 5.992, 14.39]


def corr():
    rng = np.random.default_rng(0)
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    per = np.argsort(rng.random((200000, 10)), 1).astype(float) - 4.5
    ts = {"T(1)": T1, "T(1/2)": TH, "acc_ms_gate": GATE, "T(1/2)/T(1)": np.array(TH) / np.array(T1)}
    for k, c in COLS.items():
        line = []
        for nm, t in ts.items():
            a, b = rk(t) - 4.5, rk(c) - 4.5
            r = a @ b / (b @ b)
            line.append(f"{nm} {r:+.2f} (p {(abs(per @ b / (b @ b)) >= abs(r) - 1e-9).mean():.4f})")
        print(f"rank correlation with {k:24s}: " + ", ".join(line))


if __name__ == "__main__":
    a = sys.argv[1:]
    names = [x for x in a if x != "corr"] or ([] if a else ["codrna", "ijcnn1", "mushrooms", "phishing", "shuttle"])
    if names:
        with Pool(min(len(names), len(os.sched_getaffinity(0)))) as pool:
            for r in pool.imap(one, names):
                print(r, flush=True)
    if not a or "corr" in a:
        corr()
