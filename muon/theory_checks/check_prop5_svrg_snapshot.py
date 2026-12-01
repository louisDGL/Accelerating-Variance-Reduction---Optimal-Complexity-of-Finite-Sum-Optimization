"""Proposition 5(b) of the paper (theory notes F13 (a)-(c)) for an SVRG snapshot in place of the SAGA table.

The proof of the certified geometric schedule uses only the staleness bound, which also holds for a reference point
(F12, remark (iii)), and a bound A on the ages of the stored points. An estimator anchored at the start of every epoch
under random reshuffling (the estimator of Li, Tang and Zou, arXiv:2602.11557, Algorithm 1 with nu = 1, mu = 0, in the
spectral norm) has ages at most n/b, so the same statement should hold with A = n/b:

    eta_t = eta_0 rho^(t/2),  rho = 1 - mu_op / L_eff,  L_eff = L_op + 10 A L_max,  eta_0 = (2 mu_op D_0)^(1/2) / L_eff
    =>  D_t = F(W_t) - F_* <= D_0 rho^t  at every iteration,  and  max(||E_t||_op, ||E_{t+1}||_op) >= eta_t / 2  (F2).

This corollary is not a statement of the paper or of the notes. Checked here on the tiny instance of the archived test
`test_F13_certified_schedule` (ridge least squares, n = 12, d = 4, K = 3, kappa = 20), batch sizes 1, 2, 4, three
seeds each, exact polar factor, ridge term exact and outside the memory as everywhere in the lab. The SAGA table under
reshuffling (A = 2n/b - 1) is run first with the same loop, as a control of the harness (the notes report 0.991-0.999
for their own runs). Output of 2026-12-01: largest D_t / (D_0 rho^t) 0.9946-0.9988 (table), 0.9910-0.9977 (snapshot),
reached at the first step in every run, where the memory is fresh and the estimator is the exact gradient; after
the first pass the largest ratio is 0.978-0.985 (table) and 0.964-0.971 (snapshot), and the median over a run is
2e-6 to 1e-5: the bound holds and is loose, as the notes report for the table.
One instance only. It says nothing on the fast cooldowns of experiment M9, on which no SVRG-type estimator was run.
Run: python muon/theory_checks/check_prop5_svrg_snapshot.py     (about 10 s)
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                       # muon/  (package `lab`)
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))      # project root (package `vrlab`)
from lab import problems, optimum  # noqa: E402


def polar(M):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if s[0] == 0.0:
        return np.zeros_like(M)
    keep = s > 1e-13 * s[0]
    return U[:, keep] @ Vt[keep]


def op(M):
    return float(np.linalg.svd(M, compute_uv=False)[0])


def run(prob, estimator, b, target, seed):
    n, X, lam = prob.n, prob.X, prob.lam
    Lmax = float((prob.c_loss * prob.sqnorms).max())
    mu = float(lam + prob.cov_eigs[0])                 # exact for least squares
    Lop = prob.L_op
    assert mu <= Lmax
    # ages: the epoch snapshot is at most n/b - 1 steps old; a table refreshed under reshuffling at most 2n/b - 1
    A = n // b if estimator == "svrg" else 2 * n // b - 1
    Leff = Lop + 10 * A * Lmax
    rho = 1 - mu / Leff
    W = np.zeros((prob.K, prob.d))
    D0 = prob.Fgap(W)
    eta0 = np.sqrt(2 * mu * D0) / Leff
    T = int(np.log(target) / np.log(rho))
    rng = np.random.default_rng(seed)
    rtab = prob.loss_residuals(W)                      # SAGA table at W_0 (one full gradient)
    worst, low, t, e_prev, age_max = 0.0, np.inf, 0, op(W - prob.W_star), 0
    t_worst, later, ratios = 0, 0.0, []
    last = np.zeros(n, dtype=int)
    while t < T:
        perm = rng.permutation(n)
        if estimator == "svrg":
            Rsnap = prob.loss_residuals(W)             # snapshot = iterate at the start of the epoch
            gbar = Rsnap.T @ X / n                     # its full gradient (loss part)
            t_snap = t
        for j in range(n // b):
            if t >= T:
                break
            B = perm[j * b:(j + 1) * b]
            R = prob.loss_residuals(W)
            if estimator == "svrg":
                omega = (R[B] - Rsnap[B]).T @ X[B] / b + gbar + lam * W
                age_max = max(age_max, t - t_snap)
            else:
                age_max = max(age_max, int((t - last).max()))
                omega = (R[B] - rtab[B]).T @ X[B] / b + rtab.T @ X / n + lam * W
                rtab[B] = R[B]
                last[B] = t
            eta = eta0 * rho ** (t / 2)
            W = W - eta * polar(omega)
            t += 1
            ratio = prob.Fgap(W) / (D0 * rho ** t)
            ratios.append(ratio)
            if ratio > worst:
                worst, t_worst = ratio, t
            if t > n // b:                              # after the first pass: the memory is stale
                later = max(later, ratio)
            e = op(W - prob.W_star)
            low, e_prev = min(low, max(e_prev, e) / (0.5 * eta)), e
    return dict(A=A, kappa_eff=Leff / mu, T=T, worst=worst, t_worst=t_worst, later=later,
                median=float(np.median(ratios)), low=low, age=age_max, final=prob.Fgap(W) / D0)


prob = problems.make_matrix_ls(12, 4, 3, kappa=20.0, alpha=0.0, seed=0)
optimum.solve_optimum(prob)
ok = True
for estimator in ("saga", "svrg"):
    for b, target in ((1, 1e-4), (2, 1e-6), (4, 1e-6)):
        for seed in (10, 11, 12):
            r = run(prob, estimator, b, target, seed)
            good = r["worst"] <= 1 + 1e-9 and r["low"] >= 1 - 1e-9 and r["age"] <= r["A"]
            ok &= good
            print(f"{estimator:5s} b={b} seed={seed}: A={r['A']:2d} kappa_eff={r['kappa_eff']:.0f} T={r['T']:6d} "
                  f"max D_t/(D_0 rho^t)={r['worst']:.4f} (at t={r['t_worst']}), after the first pass {r['later']:.4f}, "
                  f"median {r['median']:.1e}; largest age={r['age']:2d}; "
                  f"min max(|E_t|,|E_t+1|)/(eta_t/2)={r['low']:.2f}; final D/D_0={r['final']:.1e}  {'ok' if good else 'FAIL'}")
print("ALL OK" if ok else "SOME CHECK FAILED")
sys.exit(0 if ok else 1)
