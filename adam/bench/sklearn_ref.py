#!/usr/bin/env python3
"""scikit-learn's LogisticRegression on the benchmark objective (protocol, Section 6, item 11): what practitioners run.
Outside the method interface of adam/bench (it reads the data of the problem directly, like the reference value).
Two uses. (1) Solvers sag and saga, in epochs: one epoch is one pass over the data, so they are counted as methods
to beat in the denominators "(i+sk)" and "(ii+sk)" of adam/bench/headline.py (command `epochs`, ten seeds).
(2) All four solvers, in seconds and in scikit-learn's own iteration counts, on one seed (command `run`): indicative
only (compiled code against Python), never in a denominator.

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

What an iteration is (read in the code of scikit-learn 1.6.1: linear_model/_sag.py, linear_model/_sag_fast.pyx.tp,
utils/_seq_dataset.pyx.tp, linear_model/_logistic.py, utils/optimize.py).
- sag and saga take ONE sample per update, drawn uniformly with replacement by a generator seeded from random_state.
  n_iter_ counts epochs; one epoch is exactly n updates, that is n component gradients: ONE PASS. There is NO
  table-fill pass: the gradient memory, its sum and the "seen" flags start at zero, and the sum of the stored
  gradients is divided by the number of samples seen so far. (Until 23 Dec 2026 this docstring said "one pass, plus
  the table fill", which was wrong and made scikit-learn look more expensive than it is: finding F5 of
  paper/adam/notes/bench_check_citations.md.) The step is set by scikit-learn from the largest squared row norm
  (1/L for sag, 1/(2L + min(2 n a, L)) for saga, with L = max_i ||x_i||^2/4 + a and a = lam, or lam/2 in the
  binary parametrization): no tuned hyperparameter.
- lbfgs: n_iter_ counts L-BFGS iterations; the function evaluations of its line searches are not reported.
  newton-cg: n_iter_ counts Newton iterations; the conjugate-gradient products are not reported. These two counts are
  NOT passes and are never compared with passes.

Stopping rules (finding F7 of the same record).
- sag, saga: at the end of each epoch, stop when (largest change of a coefficient over the epoch)/(largest
  coefficient) <= tol. With tol = 0 this happens only if no coefficient changed at all, so the cap max_iter binds
  (every fit records n_iter_).
- lbfgs: tol is a bound on the largest component of the gradient (scipy's gtol). With tol = 0 the cap binds unless
  scipy's test on the relative decrease of the function (ftol = 64 machine epsilons) or a failed line search stops
  the run first.
- newton-cg: tol is a bound on the largest component of the gradient. With tol = 0 the cap does NOT always bind:
  the solver also stops when its line search fails (stored pendigits file: n_iter_ 14 at max_iter 20). The rows of
  `run` keep both max_iter and n_iter_.

Command `run` (one seed, random_state = 10; coarse grid; indicative). Each fit starts from W = 0, one process, one
BLAS thread, seconds of fit() only:
- max_iter in MAX_ITERS with tol = 0: gap (F(W) - F_ref)/(F(0) - F_ref) from the harness objective at coef_, n_iter_,
  seconds;
- tol in TOLS with max_iter = 10000: the same quantities (tol = 1e-4 is scikit-learn's default).
In its output, "first_max_iter_reaching" a target is the first value of the coarse grid MAX_ITERS = 1, 2, 3, 5, 10,
20, 30, 50, 100, 200 whose final gap is at or below the target. It is an UPPER BOUND of the iterations to the
target (a target crossed at 11 iterations is stored as 20), and its seconds are those of the whole fit at that grid
value, the iterations after the crossing included.

Command `epochs` (sag and saga, ten seeds: random_state 10 to 19, the reporting seeds of the protocol, A1.5).
For each solver, loss and seed, "epochs to a target" (relative gap 1e-3, 1e-6, 1e-9, with the reference value of
the cell and the harness's definition of the gap, rounded to 4 significant digits as the harness stores it) is the
first value m in 1..100 of max_iter whose final iterate is at or below the target, each fit starting from zero with
tol = 0. Budget: 100 epochs = 100 passes (protocol, Section 4); null when not reached. No search and no monotonicity
assumption: ONE call of LogisticRegression.fit gives the iterate at the end of EVERY epoch. scikit-learn's compiled
loop is called through a thin wrapper that asks it for one epoch at a time, with the same sampler object (whose
random state goes on from one call to the next) and the same coefficient, gradient-memory, gradient-sum and "seen"
arrays, which the loop updates in place; at the end of each epoch the compiled loop itself resets its internal
scaling, so nothing else is carried over. The run stops at the first epoch at or below the smallest reportable target,
or at epoch 100. Every gap is stored ("gaps").
`prefix` checks this: for several m, an ordinary unwrapped fit with max_iter = m must return the same coefficients,
bit for bit, as epoch m of the wrapped fit. The jobs of `epochs` repeat the check on the first seed, at the first
epoch that reaches the largest target, or at the last epoch run when none is reached ("bitwise_check").
scikit-learn is looked at after every epoch, the harness's methods at the checkpoints of core.checkpoint_grid.
On two-class datasets both parametrizations above are run and stored; headline.py (note N11) says how they count.
No seconds are reported by `epochs`: they would include the wrapper and the other workers of the node.

Usage, from the repository root:
  python3 adam/bench/sklearn_ref.py check
  python3 adam/bench/sklearn_ref.py run --datasets phishing,pendigits [--lam main] [--track scaled]
  python3 adam/bench/sklearn_ref.py epochs --datasets a,b,c --lam main|ill [--track scaled] [--workers W]
         [--out FOLDER]
  python3 adam/bench/sklearn_ref.py prefix --datasets a,b [--lam main] [--track scaled] [--cap 12] [--seed 10]
Results: adam/results/bench/<track>/<lam>/<dataset>/_sklearn_ref.json (`run`; the leading underscore keeps it out of
`run.py report` and of the method tables) and adam/results/bench/sklearn/<dataset>__<track>__<lam>.json (`epochs`). ADAM_BENCH_OUT redirects both.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse      # noqa: E402
import json          # noqa: E402
import sys           # noqa: E402
import time          # noqa: E402
import warnings      # noqa: E402

from pathlib import Path   # noqa: E402

import numpy as np   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core          # noqa: E402

SOLVERS = ("saga", "sag", "lbfgs", "newton-cg")
MAX_ITERS = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200)
TOLS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10)

# command `epochs`
EPOCH_SOLVERS = ("sag", "saga")           # one sample per update: one epoch is one pass
EPOCH_SEEDS = tuple(range(10, 20))        # protocol, A1.5: the reporting seeds 10 to 19
EPOCH_BUDGET = int(core.BUDGET)           # protocol, Section 4: 100 passes


def shown(path):
    """A path for printing: relative to the repository root when it is inside it, as given otherwise."""
    try:
        return str(path.relative_to(core.ROOT))
    except ValueError:
        return str(path)


def fit(prob, solver, loss, max_iter, tol, random_state=10, verbose=0):
    """One fit from 0; returns (W as K x d, n_iter_, seconds)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    n, lam = prob.n, prob.lam
    C = (2.0 if loss == "binary" else 1.0) / (n * lam)
    kw = {"multi_class": "multinomial"} if (prob.K == 2 and loss == "multinomial") else {}
    clf = LogisticRegression(penalty="l2", C=C, fit_intercept=False, solver=solver, max_iter=max_iter, tol=tol,
                             random_state=random_state, verbose=verbose, **kw)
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
        # first value of the coarse grid reaching each target, per (loss, solver): an upper bound (see the docstring)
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
               "note": "n_iter = epochs for sag/saga (one epoch = one pass, no table-fill pass), L-BFGS iterations "
                       "for lbfgs, Newton iterations for newton-cg (not passes); first_max_iter_reaching: first value "
                       "of the coarse grid max_iters, an upper bound; seconds of the whole fit() in one process with "
                       "one BLAS thread (indicative)",
               "command": f"python3 adam/bench/sklearn_ref.py run --datasets {ds} --lam {args.lam} "
                          f"--track {args.track}"}
        f = core.RES / args.track / args.lam / ds / "_sklearn_ref.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out, separators=(",", ":")) + "\n")
        print(f"  wrote {shown(f)}")
        for key, v in summary.items():
            print(f"  {key:22s} " + "; ".join(f"{t}: " + ("not reached" if h is None else
                                                          f"max_iter {h['max_iter']} ({h['seconds']} s)")
                                               for t, h in v.items()))


# ------------------------------------------------------------------ epochs to the targets (sag, saga; ten seeds)
def sig4(x):
    """The harness stores gaps rounded to 4 significant digits and decides "at or below the target" on the stored
    value (run.py, `sig`; headline.py reads the stored checkpoints): the same rounding here."""
    return float(f"{x:.4g}")


def as_harness(prob, c):
    """The K x d matrix of the harness from scikit-learn's coefficients (n_features x n_classes array of the loop)."""
    if c.shape[1] == 1:                       # binary loss: v = w_1 - w_0
        return np.vstack([-c[:, 0] / 2, c[:, 0] / 2])
    if prob.K == 2:                           # as in `fit`: coef_ is the row of class 1
        return np.vstack([-c[:, 1], c[:, 1]])
    return c.T


def fit_by_epoch(prob, solver, loss, max_iter, random_state, after_epoch):
    """The fit of `fit` with tol = 0, calling after_epoch(m, W) at the end of every epoch; stops when it returns
    True. See the docstring. Returns (final W, epochs done)."""
    import sklearn.linear_model._sag as S
    original = S.sag64
    done = []

    def by_epoch(*a):
        a = list(a)
        assert len(a) == 21 and a[6] == 0.0 and a[7] == max_iter          # tol, max_iter; a[1] coefficients
        for m in range(1, max_iter + 1):
            a[7] = 1
            a[15], _ = original(*a)                                       # a[15]: number of samples seen so far
            done.append(m)
            if after_epoch(m, as_harness(prob, np.asarray(a[1]))):
                break
        return a[15], len(done)

    S.sag64 = by_epoch
    try:
        W, it, _ = fit(prob, solver, loss, max_iter, 0.0, random_state=random_state)
    finally:
        S.sag64 = original
    if not done:
        raise RuntimeError("the wrapper was not called: this scikit-learn has another internal structure")
    return W, len(done)


_PROB = None        # the problem of the dataset in progress, inherited by the forked workers of `epochs`


def epochs_task(job):
    """One (loss, solver, seed): the gap after every epoch and the epochs to each reportable target."""
    loss, solver, seed = job
    prob = _PROB
    t0 = time.perf_counter()
    gaps, first = [], {t: None for t in prob.targets}
    kept = {}

    def after(m, W):
        g = sig4(gap(prob, W))
        gaps.append(g)
        for t in first:
            if first[t] is None and g <= t:
                first[t] = m
        if seed == EPOCH_SEEDS[0] and "W" not in kept and (first[max(first)] is not None or m == EPOCH_BUDGET):
            kept["m"], kept["W"] = m, np.array(W)
        return all(v is not None for v in first.values())

    _, last = fit_by_epoch(prob, solver, loss, EPOCH_BUDGET, seed, after)
    out = {"loss": loss, "solver": solver, "seed": seed, "epochs_to": {f"{t:g}": m for t, m in first.items()},
           "epochs_run": last, "gap_at_end": gaps[-1], "gaps": gaps}
    if kept:
        W, it, _ = fit(prob, solver, loss, kept["m"], 0.0, random_state=seed)
        out["bitwise_check"] = {"max_iter": kept["m"], "n_iter": it, "identical": bool(np.array_equal(W, kept["W"]))}
    out["task_seconds"] = round(time.perf_counter() - t0, 2)
    return out


def epochs_summary(runs, losses, targets):
    """Per loss/solver and target: seeds reaching, and the median over the seeds with a failure counted as infinite
    (null when not finite), as A1.5 of the protocol counts every method."""
    out = {}
    for loss in losses:
        for solver in EPOCH_SOLVERS:
            rs = [r for r in runs if r["loss"] == loss and r["solver"] == solver]
            e = {}
            for t in targets:
                key = f"{t:g}"
                ms = [r["epochs_to"].get(key) for r in rs]
                hit = sorted(m for m in ms if m is not None)
                med = float(np.median(hit + [float("inf")] * (len(ms) - len(hit)))) if ms else float("inf")
                e[key] = {"reached": len(hit), "seeds": len(ms), "epochs_median": med if np.isfinite(med) else None,
                          "epochs_range": [hit[0], hit[-1]] if hit else None}
            out[f"{loss}/{solver}"] = e
    return out


def cmd_epochs(args):
    global _PROB
    import multiprocessing as mp
    import sklearn
    workers = args.workers or len(os.sched_getaffinity(0))
    for ds in args.datasets.split(","):
        t_start = time.time()
        prob = core.load_problem(ds, args.lam, args.track)
        _PROB = prob
        losses = losses_for(prob)
        jobs = [(loss, solver, seed) for loss in losses for solver in EPOCH_SOLVERS for seed in EPOCH_SEEDS]
        print(f"{ds} (track {args.track}, lam {args.lam} = {prob.lam:.4g}): n = {prob.n}, d = {prob.d}, K = {prob.K}; "
              f"{len(jobs)} searches (loss x solver x seed), {min(workers, len(jobs))} at a time", flush=True)
        runs = []
        with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
            for r in pool.imap_unordered(epochs_task, jobs):
                runs.append(r)
                print(f"  {r['loss']:11s} {r['solver']:5s} seed {r['seed']}: epochs to "
                      + ", ".join(f"{k}: {v if v is not None else 'not reached'}" for k, v in r["epochs_to"].items())
                      + f"; gap after {r['epochs_run']} epochs {r['gap_at_end']:.3e}; {r['task_seconds']} s"
                      + (f"; bitwise check {r['bitwise_check']}" if "bitwise_check" in r else ""), flush=True)
        order = {j: i for i, j in enumerate(jobs)}
        runs.sort(key=lambda r: order[(r["loss"], r["solver"], r["seed"])])
        summary = epochs_summary(runs, losses, prob.targets)
        out = {"dataset": ds, "track": args.track, "lam_name": args.lam, "lam": prob.lam, "n": prob.n, "d": prob.d,
               "K": prob.K, "fref": prob.fref, "f0": prob.f0, "cert": prob.cert,
               "reportable_targets": list(prob.targets), "budget_epochs": EPOCH_BUDGET,
               "solvers": list(EPOCH_SOLVERS), "losses": list(losses), "seeds": list(EPOCH_SEEDS),
               "sklearn": sklearn.__version__, "numpy": np.__version__,
               "C": "1/(n lam) (multinomial), 2/(n lam) (binary loss, K = 2)", "tol": 0.0,
               "pass_rule": "one epoch of sag/saga = n updates of one sample each = n component gradients = one pass; "
                            "no table-fill pass",
               "gap_rule": "(F(W) - fref)/(f0 - fref) with the harness objective at coef_, rounded to 4 significant "
                           "digits as the harness stores its checkpoints; a target is reached when this value is at "
                           "or below it",
               "search": f"epochs_to = first max_iter in 1..{EPOCH_BUDGET} whose final iterate reaches the target "
                         f"(null = not reached), read on the gap after every epoch of one run from zero with tol = 0 "
                         f"(gaps[m - 1] is the gap at max_iter = m); the run stops once every target is reached",
               "runs": runs, "summary": summary, "workers": min(workers, len(jobs)),
               "wall_seconds": round(time.time() - t_start, 1),
               "command": f"python3 adam/bench/sklearn_ref.py epochs --datasets {ds} --lam {args.lam} "
                          f"--track {args.track}"}
        f = Path(args.out or core.RES / "sklearn") / f"{ds}__{args.track}__{args.lam}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(out, separators=(",", ":")) + "\n")
        os.replace(tmp, f)                        # the analysis tool never sees a half-written file
        print(f"  wrote {shown(f)} ({out['wall_seconds']} s)")
        for key, e in summary.items():
            print(f"  {key:18s} " + "; ".join(
                f"{k}: " + (f"median {v['epochs_median']:g} {v['epochs_range']}" if v["epochs_median"] is not None
                            else "not reached") + f" {v['reached']}/{v['seeds']}" for k, v in e.items()), flush=True)
        bad = [(r["loss"], r["solver"]) for r in runs if not r.get("bitwise_check", {"identical": True})["identical"]]
        if bad:
            print(f"  WARNING: bitwise check FAILED for {bad}: do not use this file", flush=True)


# ------------------------------------------------------------------ is epoch m of one run the fit with max_iter = m?
def cmd_prefix(args):
    """Ordinary fits with max_iter = 1..cap against the epochs of one wrapped fit: identical coefficients expected."""
    ok_all = True
    for ds in args.datasets.split(","):
        prob = core.load_problem(ds, args.lam, args.track)
        for loss in losses_for(prob):
            for solver in EPOCH_SOLVERS:
                kept = []
                W_end, _ = fit_by_epoch(prob, solver, loss, args.cap, args.seed,
                                        lambda m, W: kept.append(np.array(W)))
                same = []
                for m in range(1, args.cap + 1):
                    W, it, _ = fit(prob, solver, loss, m, 0.0, random_state=args.seed)
                    same.append(it == m and np.array_equal(W, kept[m - 1]))
                ok = all(same) and np.array_equal(W_end, kept[-1])
                ok_all &= ok
                print(f"{ds:12s} {loss:11s} {solver:5s} seed {args.seed}: max_iter 1 to {args.cap}, "
                      f"{sum(same)} of {args.cap} identical bit for bit, gap at the end {gap(prob, W_end):.3e}"
                      + ("" if ok else "  -> FAILED"), flush=True)
    print("prefix check: " + ("passed" if ok_all else "FAILED"))
    if not ok_all:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("--datasets", default="phishing,pendigits")
    r.add_argument("--lam", default="main", choices=core.LAMS)
    r.add_argument("--track", default="scaled", choices=core.TRACKS)
    e = sub.add_parser("epochs")
    e.add_argument("--datasets", required=True)
    e.add_argument("--lam", required=True, choices=core.LAMS)
    e.add_argument("--track", default="scaled", choices=core.TRACKS)
    e.add_argument("--workers", type=int, default=0, help="default: the cores given to the process")
    e.add_argument("--out", default=None, help="folder of the result files (default: adam/results/bench/sklearn)")
    q = sub.add_parser("prefix")
    q.add_argument("--datasets", required=True)
    q.add_argument("--lam", default="main", choices=core.LAMS)
    q.add_argument("--track", default="scaled", choices=core.TRACKS)
    q.add_argument("--cap", type=int, default=12)
    q.add_argument("--seed", type=int, default=10)
    args = p.parse_args()
    {"check": cmd_check, "run": cmd_run, "epochs": cmd_epochs, "prefix": cmd_prefix}[args.cmd](args)


if __name__ == "__main__":
    main()
