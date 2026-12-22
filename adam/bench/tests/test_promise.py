#!/usr/bin/env python3
"""Tests of the PROMISE baselines (adam/bench/methods/sketchysaga_ssn.py and sketchysaga_nys.py).

  python3 adam/bench/tests/test_promise.py unit
        light (a few seconds): the preconditioners against dense linear algebra on Hessians rebuilt from
        Hessian-vector products (an independent primitive), on pendigits (K = 10) and phishing (K = 2):
        P^{-1} of SSN in its two forms (b_H >= d and b_H < d), lambda_P, the Nystrom factorization, its
        inverse, its exactness when the rank is not truncated, and the cheap ARPACK setting of sketchysaga_nys.
  python3 adam/bench/tests/test_promise.py runs --datasets a9a,mnist [--methods ..] [--scales 1,2,3] [--rhos 1e-3]
        [--seeds 10,11,12] [--passes 100] [--b 128] [--lam main|ill] [--track scaled|raw] [--abs 1e-6] [--workers N]
        runs with a pool (through adam/tools/cluster.py for mnist): passes and loop seconds to the relative gaps
        1e-3 and 1e-6 and to an absolute gap (default 1e-6, the SAGA-to-Muon paper's), lambda_P and the automatic
        step. Comparison with Table 10 of the PROMISE paper (rcv1, 49 epochs to the absolute gap 1e-4):
        runs --datasets rcv1 --methods sketchysaga_nys --lam ill --b 256 --abs 1e-4 --passes 200
        Nothing is written: the numbers are printed.
Run from the repository root."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                      # noqa: E402
import multiprocessing as mp         # noqa: E402
import sys                           # noqa: E402

import numpy as np                   # noqa: E402

BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BENCH)
import core                          # noqa: E402
import run as harness                # noqa: E402

SSN = harness.load_method("sketchysaga_ssn")
NYS = harness.load_method("sketchysaga_nys")


def dense_hessian(prob, W, S):
    """Mean Hessian of the data term over the rows S as a (K d, K d) array, from K d Hessian-vector products."""
    K, d = prob.K, prob.d
    H = np.empty((K * d, K * d))
    for j in range(K * d):
        E = np.zeros(K * d)
        E[j] = 1.0
        H[:, j] = (prob.backproject(prob.hess_vec_residuals(W, E.reshape(K, d), S), S) / len(S)).ravel()
    return 0.5 * (H + H.T)


def unit():
    ok = True
    for name in ("pendigits", "phishing"):
        prob = core.load_problem(name)
        K, d, n, p = prob.K, prob.d, prob.n, prob.K * prob.d
        rng = np.random.default_rng(1)
        W = 0.3 * rng.standard_normal((K, d))
        G = rng.standard_normal((K, d))
        rho = 1e-3
        print(f"{name}: n = {n}, d = {d}, K = {K}")
        for m in (int(np.sqrt(n)), max(2, d // 3)):          # b_H >= d (direct form) and b_H < d (row-space form)
            S1, S2 = rng.choice(n, m, replace=False), rng.choice(n, m, replace=False)
            H1, H2 = dense_hessian(prob, W, S1), dense_hessian(prob, W, S2)
            pre = SSN.SubsampledNewton(prob, rho, np.random.default_rng(2))
            pre.update(W, S1)
            ref = np.linalg.solve(H1 + rho * np.eye(p), G.ravel()).reshape(K, d)
            e1 = np.linalg.norm(pre.direction(G) - ref) / np.linalg.norm(ref)
            lam_p = pre.smoothness(W, S2)
            Lc = np.linalg.cholesky(H1 + rho * np.eye(p))
            M = np.linalg.solve(Lc, np.linalg.solve(Lc, H2 + prob.lam * np.eye(p)).T)
            lam_ref = float(np.linalg.eigvalsh(0.5 * (M + M.T))[-1])
            e2 = abs(lam_p - lam_ref) / lam_ref
            form = "direct" if pre.V is None else f"row space, rank {pre.V.shape[1]}"
            print(f"  SSN b_H = {m} ({form}): P^-1 G against the dense solve, relative error {e1:.1e}; "
                  f"lambda_P {lam_p:.6g} against dense {lam_ref:.6g} (relative error {e2:.1e})")
            ok &= e1 < 1e-7 and e2 < 1e-3
        # Nystrom, published rank 10 on b_H = floor(sqrt(n)) rows
        m = int(np.sqrt(n))
        S1, S2 = rng.choice(n, m, replace=False), rng.choice(n, m, replace=False)
        H1, H2 = dense_hessian(prob, W, S1), dense_hessian(prob, W, S2)
        nys = NYS.NystromSSN(prob, rho, np.random.default_rng(3))
        nys.update(W, S1)
        U, lamhat = nys.U, nys.S
        Hn = (U * lamhat) @ U.T
        e_orth = np.abs(U.T @ U - np.eye(U.shape[1])).max()
        back = (Hn @ nys.direction(G).ravel() + rho * nys.direction(G).ravel()).reshape(K, d)
        e_inv = np.linalg.norm(back - G) / np.linalg.norm(G)
        top = np.linalg.eigvalsh(H1)[::-1]
        over = float(np.linalg.eigvalsh(Hn - H1)[-1])        # Nystrom approximations are below the matrix
        print(f"  Nystrom r = {U.shape[1]}: |U^T U - I| {e_orth:.1e}; P P^-1 G = G to {e_inv:.1e}; "
              f"largest eigenvalue of (H_nys - H) {over:.1e}; eigenvalues kept {lamhat[0]:.4g} .. {lamhat[-1]:.3g}, "
              f"of H: top {top[0]:.4g}, 10th {top[min(9, p - 1)]:.3g}, 11th {top[min(10, p - 1)]:.3g}")
        Pinv = (U * nys.smod) @ U.T + np.eye(p) / rho
        Mn = (H2 + prob.lam * np.eye(p)) @ Pinv
        lam_ref = float(np.max(np.linalg.eigvals(Mn).real))
        lam_cheap = nys.smoothness(W, S2)
        prods = nys.products
        full = NYS.NystromSSN(prob, rho, np.random.default_rng(3), ncv=min(20, p - 1), tol=0)
        full.U, full.S, full.smod = nys.U, nys.S, nys.smod
        lam_full = full.smoothness(W, S2)
        print(f"  lambda_P of Nystrom: dense {lam_ref:.6g}; ARPACK as in the public code (ncv 20, tol 0) "
              f"{lam_full:.6g} in {full.products} products; setting of the benchmark (ncv "
              f"{NYS.FIXED['eig_ncv']}, tol {NYS.FIXED['eig_tol']:g}) {lam_cheap:.6g} in {prods} products "
              f"(relative error {abs(lam_cheap - lam_ref) / lam_ref:.1e})")
        ok &= e_orth < 1e-10 and e_inv < 1e-8 and over < 1e-8 * top[0] and abs(lam_cheap - lam_ref) < 0.05 * lam_ref
        # exactness without truncation: few rows, rank above the rank of H
        Ssm = rng.choice(n, 2, replace=False)
        Hs = dense_hessian(prob, W, Ssm)
        big = NYS.NystromSSN(prob, rho, np.random.default_rng(4), rank=min(p, 2 * K + 4))
        big.update(W, Ssm)
        e_ex = np.linalg.norm((big.U * big.S) @ big.U.T - Hs) / np.linalg.norm(Hs)
        print(f"  Nystrom with rank {big.U.shape[1]} above rank(H) <= {2 * (K - 1)} (2 rows): relative error {e_ex:.1e}")
        ok &= e_ex < 1e-6
    print("unit tests:", "PASSED" if ok else "FAILED")
    return ok


# ------------------------------------------------------------------ runs
G = {}


def _one(task):
    method, scale, rho, seed, passes, stop = task
    prob, mod = G["prob"], (SSN if method == "sketchysaga_ssn" else NYS)
    make = SSN.SubsampledNewton if method == "sketchysaga_ssn" else NYS.NystromSSN
    rec = core.Recorder(prob, budget=passes, stop_gap=stop)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        try:
            _, log = SSN.sketchy_saga(prob, {"step_scale": scale, "rho": rho}, seed, rec, make,
                                      order=mod.FIXED["order"])
        except (FloatingPointError, np.linalg.LinAlgError, ValueError) as e:
            log, rec.status = [], f"diverged ({type(e).__name__})"
    rec.finish()
    return task, rec.points, rec.status, rec.updates, prob.matrix, log


def runs(args):
    for name in args.datasets.split(","):
        prob = core.load_problem(name, lam=args.lam, track=args.track)
        prob.b = args.b
        G["prob"] = prob
        absolute = args.abs / (prob.f0 - prob.fref)           # an absolute gap (default: the SAGA-to-Muon paper's
        stop = min(1e-6, absolute) if args.abs == 1e-6 else absolute   # 1e-6) written as a relative gap
        tasks = [(m, s, r, seed, args.passes, stop) for m in args.methods.split(",")
                 if not (prob.sparse and m == "sketchysaga_ssn")
                 for s in map(float, args.scales.split(",")) for r in map(float, args.rhos.split(","))
                 for seed in map(int, args.seeds.split(","))]
        workers = args.workers or min(len(tasks), len(os.sched_getaffinity(0)))
        rows = prob.feature_stats()[0]
        print(f"{name} ({args.track}, lam {args.lam}): row squared norms mean {rows.mean():.4g}, max {rows.max():.4g}")
        print(f"{name}: n = {prob.n}, d = {prob.d}, K = {prob.K}, lam = {prob.lam:.4g}, b = {prob.b}, "
              f"b_H = {int(np.sqrt(prob.n))}; absolute gap {args.abs:g} = relative {absolute:.3g}; {workers} workers")
        print(f"  {'method':16s} {'scale':>6s} {'rho':>8s} seed  p(1e-3)  p(1e-6)       p(abs)  epochs(abs)  s(1e-6)  "
              f"final gap  matrix   lambda_P first..last   eta first..last   status")
        pool = mp.Pool(workers)
        # lines are printed as the runs finish (a requeued job then keeps what was done), not in task order
        for (m, s, r, seed, _, _), pts, status, updates, matrix, log in pool.imap_unordered(_one, tasks):
            f = lambda v, w=7: (" " * (w - 1) + "-") if v is None else f"{v:{w}.1f}"     # noqa: E731
            lp = f"{log[0][1]:.3g}..{log[-1][1]:.3g}" if log else "-"
            et = f"{log[0][2]:.3g}..{log[-1][2]:.3g}" if log else "-"
            up = core.passes_to(pts, absolute, args.passes, col=4)       # updates at the absolute target
            ep = None if up is None else up * prob.b / prob.n            # epochs of stochastic gradients only
            print(f"  {m:16s} {s:6.3g} {r:8.2g} {seed:4d}  {f(core.passes_to(pts, 1e-3, args.passes))}  "
                  f"{f(core.passes_to(pts, 1e-6, args.passes))}  {f(core.passes_to(pts, absolute, args.passes), 11)}"
                  f"  {f(ep, 11)}"
                  f"  {f(core.passes_to(pts, 1e-6, args.passes, col=1))}  {pts[-1][2]:9.2e}  {matrix:6.2f}   "
                  f"{lp:>20s}   {et:>15s}   {status}", flush=True)
        pool.close()
        pool.join()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("unit")
    p = sub.add_parser("runs")
    p.add_argument("--datasets", default="phishing,pendigits")
    p.add_argument("--methods", default="sketchysaga_ssn,sketchysaga_nys")
    p.add_argument("--scales", default="1")
    p.add_argument("--rhos", default="1e-3")
    p.add_argument("--seeds", default="10,11,12")
    p.add_argument("--passes", type=float, default=core.BUDGET)
    p.add_argument("--b", type=int, default=128)
    p.add_argument("--lam", default="main", choices=core.LAMS)
    p.add_argument("--track", default="scaled", choices=core.TRACKS)
    p.add_argument("--abs", type=float, default=1e-6, help="absolute gap reported in the columns (abs)")
    p.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    sys.exit(0 if (unit() if a.cmd == "unit" else runs(a) is None) else 1)
