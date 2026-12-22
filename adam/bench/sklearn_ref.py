#!/usr/bin/env python3
"""scikit-learn's LogisticRegression on the benchmark objective (protocol, Section 6, item 11): what practitioners run,
in seconds and in scikit-learn's own iteration counts (compiled code: the time comparison is indicative only).
Outside the method interface of adam/bench (it reads the data of the problem directly, like the reference value).

Objective. scikit-learn (1.6) minimizes C sum_i loss_i(W) + (1/2) ||W||_F^2 (l2 penalty, no intercept here); with
C = 1/(n lam) this is F(W)/lam, i.e. n F(W) at the main lam = 1/n: same minimizer as the benchmark's F. Classes:
- K >= 3: the multinomial loss (scikit-learn's default for K >= 3); coef_ is the K x d matrix W.
- K = 2, loss "multinomial": multi_class="multinomial" (deprecated in 1.5, still honoured in 1.6: the 2-class softmax
  is fitted with a 2 x d matrix whose row of class 1 is returned as coef_); the iterates started at 0 stay on the
  gauge subspace w_0 = -w_1, so W = [-coef_; coef_]. C = 1/(n lam).
- K = 2, loss "binary": scikit-learn's default binary logistic loss on v = w_1 - w_0, which is the same objective with
  C = 2/(n lam) (the K = 2 multinomial with ridge lam equals the binary loss with ridge lam/2 on v), W = [-v/2; v/2].
`check` verifies on two small problems that the minimizers coincide with the benchmark's (F at scikit-learn's solution
minus F at a Newton-polished minimizer, and the distance between the two).

Sweeps (each fit from W = 0, one process, one BLAS thread, seconds of fit() only):
- max_iter in MAX_ITERS with tol = 0 (the iteration cap binds): gap (F(W) - F_ref)/(F(0) - F_ref) from the harness
  objective at coef_, n_iter_, seconds;
- tol in TOLS with max_iter = 10000: the same quantities (tol = 1e-4 is scikit-learn's default).
n_iter_ is the number of epochs for sag and saga (one epoch = n component gradients, i.e. one pass, plus the table
fill), the number of L-BFGS iterations for lbfgs (function evaluations are not reported by scikit-learn) and of Newton
iterations for newton-cg (CG products not reported): only sag/saga iterations are comparable with passes.
Solvers sag and saga use random_state = 10.

Usage, from the repository root:
  python3 adam/bench/sklearn_ref.py check
  python3 adam/bench/sklearn_ref.py run --datasets phishing,pendigits [--lam main] [--track scaled]
Results: adam/results/bench/<track>/<lam>/<dataset>/_sklearn_ref.json (the leading underscore keeps it out of
`run.py report`)."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse      # noqa: E402
import json          # noqa: E402
import sys           # noqa: E402
import time          # noqa: E402
import warnings      # noqa: E402

import numpy as np   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core          # noqa: E402

SOLVERS = ("saga", "sag", "lbfgs", "newton-cg")
MAX_ITERS = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200)
TOLS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10)


def fit(prob, solver, loss, max_iter, tol):
    """One fit from 0; returns (W as K x d, n_iter_, seconds)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    n, lam = prob.n, prob.lam
    C = (2.0 if loss == "binary" else 1.0) / (n * lam)
    kw = {"multi_class": "multinomial"} if (prob.K == 2 and loss == "multinomial") else {}
    clf = LogisticRegression(penalty="l2", C=C, fit_intercept=False, solver=solver, max_iter=max_iter, tol=tol,
                             random_state=10, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)          # the deprecation of multi_class
        t0 = time.perf_counter()
        clf.fit(prob._X, prob._y)
        secs = time.perf_counter() - t0
    c = clf.coef_
    if prob.K == 2:
        v = c[0]
        W = np.vstack([-v, v]) if loss == "multinomial" else np.vstack([-v / 2, v / 2])
    else:
        W = c
    return W, int(np.max(clf.n_iter_)), secs


def gap(prob, W):
    return (prob.objective(W) - prob.fref) / (prob.f0 - prob.fref)


def losses_for(prob):
    return ("multinomial", "binary") if prob.K == 2 else ("multinomial",)


def polished_minimizer(prob):
    """Benchmark minimizer for a small problem: scipy L-BFGS-B then exact Newton steps (dense Hessian)."""
    from scipy.optimize import minimize
    K, d = prob.K, prob.d
    sol = minimize(lambda w: tuple(a.ravel() if i else a for i, a in enumerate(prob.value_and_grad(w.reshape(K, d)))),
                   np.zeros(K * d), jac=True, method="L-BFGS-B", options={"ftol": 0, "gtol": 1e-12, "maxiter": 20000})
    W = sol.x.reshape(K, d)
    W -= W.mean(axis=0, keepdims=True)
    X, n = prob._X, prob.n
    for _ in range(5):                                     # Newton on the full K d system (small problems only)
        F, g = prob.value_and_grad(W)
        P = core.softmax_rows(X @ W.T)
        H = np.zeros((K * d, K * d))
        for a in range(K):
            for b in range(K):
                w = P[:, a] * ((a == b) - P[:, b])
                H[a * d:(a + 1) * d, b * d:(b + 1) * d] = (X * w[:, None]).T @ X / n
        H += prob.lam * np.eye(K * d)
        W = W - np.linalg.solve(H, g.ravel()).reshape(K, d)
    return W


def cmd_check(args):
    """Same minimizer as the benchmark's F on two small problems (a binary and a 10-class one)."""
    from sklearn.datasets import load_digits
    Xd, yd = load_digits(return_X_y=True)
    rms = np.sqrt((Xd * Xd).mean(axis=0))
    Xd = Xd[:, rms > 0] / rms[rms > 0]
    rng = np.random.default_rng(0)
    sel = rng.choice(len(yd), 400, replace=False)
    cases = [("digits400 (K = 10)", Xd[sel], yd[sel]), ("digits400 0-4 vs 5-9 (K = 2)", Xd[sel], (yd[sel] >= 5) * 1)]
    out = []
    for name, X, y in cases:
        prob = core.Problem(name, np.ascontiguousarray(X), y, 1.0 / len(y))
        Wstar = polished_minimizer(prob)
        Fstar, g = prob.value_and_grad(Wstar)
        prob.set_reference(Fstar, float(np.vdot(g, g)) / (2 * prob.lam))
        for loss in losses_for(prob):
            for solver in ("lbfgs", "newton-cg"):
                W, it, secs = fit(prob, solver, loss, 100000, 1e-12)
                # scikit-learn's documented objective at its solution, against n F (main lam = 1/n)
                C = (2.0 if loss == "binary" else 1.0) / (prob.n * prob.lam)
                Z = X @ W.T
                lse = np.log(np.exp(Z - Z.max(1, keepdims=True)).sum(1)) + Z.max(1)
                data = float((lse - Z[np.arange(len(y)), y]).sum())
                coefnorm = float(np.vdot(W, W)) if loss == "multinomial" else float(np.vdot(W[1] - W[0], W[1] - W[0]))
                sk_obj = C * data + 0.5 * coefnorm
                r = {"problem": name, "loss": loss, "solver": solver, "n_iter": it,
                     "F_sklearn_minus_F_star": prob.objective(W) - Fstar,
                     "dist_to_minimizer_rel": float(np.linalg.norm(W - Wstar) / np.linalg.norm(Wstar)),
                     "sklearn_objective_over_nF": sk_obj / (prob.n * prob.objective(W))}
                out.append(r)
                print(f"{name:30s} {loss:11s} {solver:9s} it {it:5d}  F_sk - F* = {r['F_sklearn_minus_F_star']:.2e}  "
                      f"|W_sk - W*|/|W*| = {r['dist_to_minimizer_rel']:.2e}  sk objective / (n F) = "
                      f"{r['sklearn_objective_over_nF']:.15f}")
    return out


def cmd_run(args):
    for ds in args.datasets.split(","):
        prob = core.load_problem(ds, args.lam, args.track)
        print(f"{ds} (track {args.track}, lam {args.lam} = {prob.lam:.4g}): n = {prob.n}, d = {prob.d}, K = {prob.K}",
              flush=True)
        rows = []
        for loss in losses_for(prob):
            for solver in SOLVERS:
                for sweep, values in (("max_iter", MAX_ITERS), ("tol", TOLS)):
                    for v in values:
                        mi, tol = (v, 0.0) if sweep == "max_iter" else (10000, v)
                        W, it, secs = fit(prob, solver, loss, mi, tol)
                        g = gap(prob, W)
                        rows.append({"loss": loss, "solver": solver, "sweep": sweep, "max_iter": mi, "tol": tol,
                                     "n_iter": it, "seconds": float(f"{secs:.4g}"), "gap": float(f"{g:.4g}")})
                        print(f"  {loss:11s} {solver:9s} max_iter {mi:6d} tol {tol:7.0e}: n_iter {it:6d}  "
                              f"{secs:8.3f} s  gap {g:.3e}", flush=True)
        # first sweep entry reaching each target, per (loss, solver)
        summary = {}
        for loss in losses_for(prob):
            for solver in SOLVERS:
                key = f"{loss}/{solver}"
                summary[key] = {}
                for t in prob.targets:
                    hit = [r for r in rows if r["loss"] == loss and r["solver"] == solver and r["sweep"] == "max_iter"
                           and r["gap"] <= t]
                    summary[key][f"{t:g}"] = (None if not hit else
                                              {"max_iter": hit[0]["max_iter"], "n_iter": hit[0]["n_iter"],
                                               "seconds": hit[0]["seconds"]})
        import sklearn
        out = {"dataset": ds, "track": args.track, "lam_name": args.lam, "lam": prob.lam, "n": prob.n, "d": prob.d,
               "K": prob.K, "fref": prob.fref, "f0": prob.f0, "targets": list(prob.targets),
               "sklearn": sklearn.__version__, "solvers": list(SOLVERS), "max_iters": list(MAX_ITERS),
               "tols": list(TOLS), "C": "1/(n lam) (multinomial), 2/(n lam) (binary loss, K = 2)",
               "random_state": 10, "rows": rows, "first_max_iter_reaching": summary,
               "note": "n_iter = epochs for sag/saga, L-BFGS iterations for lbfgs, Newton iterations for newton-cg; "
                       "seconds of fit() in one process with one BLAS thread (indicative)",
               "command": f"python3 adam/bench/sklearn_ref.py run --datasets {ds} --lam {args.lam} "
                          f"--track {args.track}"}
        f = core.RES / args.track / args.lam / ds / "_sklearn_ref.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out, separators=(",", ":")) + "\n")
        print(f"  wrote {f.relative_to(core.ROOT)}")
        for key, v in summary.items():
            print(f"  {key:22s} " + "; ".join(f"{t}: " + ("not reached" if h is None else
                                                          f"max_iter {h['max_iter']} ({h['seconds']} s)")
                                               for t, h in v.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("--datasets", default="phishing,pendigits")
    r.add_argument("--lam", default="main", choices=core.LAMS)
    r.add_argument("--track", default="scaled", choices=core.TRACKS)
    args = p.parse_args()
    cmd_check(args) if args.cmd == "check" else cmd_run(args)


if __name__ == "__main__":
    main()
