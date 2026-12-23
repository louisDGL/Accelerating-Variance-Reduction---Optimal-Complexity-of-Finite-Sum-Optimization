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
  (every fit records n_iter_; `epochs` lists the fits that stopped before their cap).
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
first value m in 1..100 of max_iter whose final iterate is at or below the target; each fit starts from zero with
tol = 0. Budget: 100 epochs = 100 passes (protocol, Section 4); null when not reached. Search: doubling (1, 2, 4,
..., 64, 100) up to the first value that reaches, bisection between the last failing value and it, then a scan
downwards from the value found until three consecutive smaller values fail (the gap need not decrease from one
epoch to the next). Every fit made is stored ("evaluated": max_iter -> gap), so the reader can see what was not
looked at. Direction of a possible error: a smaller value that reaches the target, hidden under more than three
failing values or between two points of the doubling sequence, would be missed; the stored number is then LARGER
than the true first crossing (and a target touched only between two doubling points and lost again is stored as
not reached). The error can only make scikit-learn look slower, which favours the other methods and the candidate.
`prefix` checks numerically that a fit with max_iter = m is the beginning of the fit with a larger cap for the same
random_state, so that "first max_iter reaching" is "first epoch of one run at or below the target", the rule
applied to every method (first checkpoint at or below the target; scikit-learn is looked at after every epoch, the
harness's methods at the checkpoints of core.checkpoint_grid, every pass from 9 on).
On two-class datasets both parametrizations above are run and stored; headline.py (note N11) says how they count.
Seconds: those of the fit with max_iter = 100, and of the fit that first reaches each target, measured while the
other workers of the pool run on the same node: indicative only, outside every denominator in seconds.

Usage, from the repository root:
  python3 adam/bench/sklearn_ref.py check
  python3 adam/bench/sklearn_ref.py run --datasets phishing,pendigits [--lam main] [--track scaled]
  python3 adam/bench/sklearn_ref.py epochs --datasets a,b,c --lam main|ill [--track scaled] [--workers W]
  python3 adam/bench/sklearn_ref.py prefix --datasets a,b [--lam main] [--track scaled] [--cap 12] [--seed 10]
Results: adam/results/bench/<track>/<lam>/<dataset>/_sklearn_ref.json (`run`) and _sklearn_epochs.json (`epochs`);
the leading underscore keeps them out of `run.py report` and of the method tables. ADAM_BENCH_OUT redirects both.
(Until 23 Dec 2026 `run` raised ValueError after writing its file when ADAM_BENCH_OUT pointed outside the
repository: finding F6, corrected.)"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse      # noqa: E402
import json          # noqa: E402
import re            # noqa: E402
import subprocess    # noqa: E402
import sys           # noqa: E402
import time          # noqa: E402
import warnings      # noqa: E402

import numpy as np   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core          # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import hostlabel     # noqa: E402  (pseudonym of the machine: real machine names are never written)

SOLVERS = ("saga", "sag", "lbfgs", "newton-cg")
MAX_ITERS = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200)
TOLS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10)

# command `epochs`
EPOCH_SOLVERS = ("sag", "saga")           # one sample per update: one epoch is one pass
EPOCH_SEEDS = tuple(range(10, 20))        # protocol, A1.5: the reporting seeds 10 to 19
EPOCH_BUDGET = int(core.BUDGET)           # protocol, Section 4: 100 passes
SCAN_FAILS = 3                            # the downward scan ends after this many consecutive failing values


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


def first_reaching(reaches, cap=EPOCH_BUDGET, fails=SCAN_FAILS):
    """First value m in 1..cap for which reaches(m) is true, by the search of the docstring: doubling (1, 2, 4, ...,
    then cap), bisection between the last failing value and the first reaching one, then a scan downwards until
    `fails` consecutive smaller values fail. None when no value of the doubling sequence reaches. `reaches` is
    expected to remember what it has computed."""
    lo, m = 0, 1
    while not reaches(m):
        if m >= cap:
            return None
        lo, m = m, min(2 * m, cap)
    hi = m
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if reaches(mid):
            hi = mid
        else:
            lo = mid
    best, bad, m = hi, 0, hi - 1
    while m >= 1 and bad < fails:
        if reaches(m):
            best, bad = m, 0
        else:
            bad += 1
        m -= 1
    return best


_PROB = None        # the problem of the dataset in progress, inherited by the forked workers of `epochs`


def epochs_task(job):
    """One (loss, solver, seed): the epochs to each reportable target, the gap and the seconds at the cap."""
    loss, solver, seed = job
    prob = _PROB
    memo = {}

    def run(m):
        if m not in memo:
            W, it, secs = fit(prob, solver, loss, m, 0.0, random_state=seed)
            memo[m] = (sig4(gap(prob, W)), it, secs)
        return memo[m]

    t0 = time.perf_counter()
    g_cap, it_cap, s_cap = run(EPOCH_BUDGET)
    epochs_to, seconds_to = {}, {}
    for t in core.TARGETS:
        if t not in prob.targets:                 # not reportable on this dataset (protocol, Section 3)
            continue
        m = first_reaching(lambda m, t=t: run(m)[0] <= t)
        epochs_to[f"{t:g}"] = m
        seconds_to[f"{t:g}"] = None if m is None else float(f"{memo[m][2]:.4g}")
    return {"loss": loss, "solver": solver, "seed": seed, "epochs_to": epochs_to,
            "seconds_of_fit_to": seconds_to, "gap_at_cap": g_cap, "n_iter_at_cap": it_cap,
            "seconds_at_cap": float(f"{s_cap:.4g}"),
            "evaluated": {str(m): memo[m][0] for m in sorted(memo)},
            "stopped_before_cap": sorted(m for m in memo if memo[m][1] != m),
            "fits": len(memo), "epochs_run": int(sum(memo)), "task_seconds": round(time.perf_counter() - t0, 2)}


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
                      + f"; gap after {EPOCH_BUDGET} epochs {r['gap_at_cap']:.3e}; {r['fits']} fits, "
                        f"{r['epochs_run']} epochs, {r['task_seconds']} s", flush=True)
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
               "search": f"epochs_to = first max_iter in 1..{EPOCH_BUDGET} whose final iterate reaches the target, "
                         f"each fit from zero with tol = 0: doubling (1, 2, 4, ..., then {EPOCH_BUDGET}), bisection, "
                         f"then a scan downwards until {SCAN_FAILS} consecutive smaller values fail; null = not "
                         f"reached. A missed earlier crossing would make the stored value too large (scikit-learn "
                         f"slower than it is). 'evaluated' lists every fit made (max_iter -> gap).",
               "seconds_rule": "seconds of fit() alone, compiled code, measured while the other workers of the pool "
                               "run on the same node: indicative, outside every denominator in seconds",
               "runs": runs, "summary": summary, "workers": min(workers, len(jobs)),
               "node": hostlabel.label(), "processor": hostlabel.cpu(),
               "wall_seconds": round(time.time() - t_start, 1),
               "command": f"python3 adam/bench/sklearn_ref.py epochs --datasets {ds} --lam {args.lam} "
                          f"--track {args.track}"}
        f = core.RES / args.track / args.lam / ds / "_sklearn_epochs.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(out, separators=(",", ":")) + "\n")
        os.replace(tmp, f)                        # the analysis tool never sees a half-written file
        print(f"  wrote {shown(f)} ({out['wall_seconds']} s)")
        for key, e in summary.items():
            print(f"  {key:18s} " + "; ".join(
                f"{k}: " + (f"median {v['epochs_median']:g} {v['epochs_range']}" if v["epochs_median"] is not None
                            else "not reached") + f" {v['reached']}/{v['seeds']}" for k, v in e.items()), flush=True)
        stopped = [(r["loss"], r["solver"], r["seed"], r["stopped_before_cap"]) for r in runs
                   if r["stopped_before_cap"]]
        if stopped:
            print(f"  WARNING: fits that stopped before their cap (n_iter_ != max_iter): {stopped}", flush=True)


# ------------------------------------------------------------------ is a capped fit the beginning of a longer one?
def cmd_trace(args):
    """Internal (called by `prefix` in a child process, whose C-level output is captured): one verbose fit."""
    prob = core.load_problem(args.dataset, args.lam, args.track)
    fit(prob, args.solver, args.loss, args.cap, 0.0, random_state=args.seed, verbose=1)
    sys.stdout.flush()


def cmd_prefix(args):
    """With verbose output the compiled loop prints, at the end of each epoch k of ONE fit, the quantity
    c_k = max |w_k - w_(k-1)| / max |w_k| over the coefficients (w_k: coefficients at the end of epoch k). For each
    m in 2..cap this command makes two separate fits, capped at m - 1 and at m, and compares
    max |W_m - W_(m-1)| / max |W_m|, computed from their final coefficients, with the c_m printed by the fit capped
    at `cap`. Agreement for every m means that the capped fits end on the trajectory of the longer fit."""
    worst_all, ok_all = 0.0, True
    for ds in args.datasets.split(","):
        prob = core.load_problem(ds, args.lam, args.track)
        for loss in losses_for(prob):
            for solver in EPOCH_SOLVERS:
                r = subprocess.run([sys.executable, os.path.abspath(__file__), "_trace", "--dataset", ds, "--lam",
                                    args.lam, "--track", args.track, "--solver", solver, "--loss", loss, "--cap",
                                    str(args.cap), "--seed", str(args.seed)], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
                printed = {int(k): float(v) for k, v in re.findall(r"Epoch (\d+), change: ([0-9.eE+-]+)", r.stdout)}
                if sorted(printed) != list(range(1, args.cap + 1)):
                    print(f"{ds} {loss} {solver}: the verbose fit printed {len(printed)} epoch lines instead of "
                          f"{args.cap}: NOT CHECKED")
                    ok_all = False
                    continue
                prev, worst, early = None, 0.0, []
                for m in range(1, args.cap + 1):
                    W, it, _ = fit(prob, solver, loss, m, 0.0, random_state=args.seed)
                    if it != m:
                        early.append(m)
                    c = float(np.abs(W - (0.0 if prev is None else prev)).max() / np.abs(W).max())
                    if m > 1:                             # for m = 1 both sides are 1 by construction
                        worst = max(worst, abs(c - printed[m]) / abs(printed[m]))
                    prev = W
                ok = worst <= 1e-6 and not early          # the printed values carry 8 significant digits
                ok_all &= ok
                worst_all = max(worst_all, worst)
                print(f"{ds:12s} {loss:11s} {solver:5s} seed {args.seed}, caps 1 to {args.cap}: largest relative "
                      f"difference between the change computed from two capped fits and the change printed by the "
                      f"long fit: {worst:.2e}" + (f"; fits stopped before their cap: {early}" if early else "")
                      + ("  -> PREFIX" if ok else "  -> NOT A PREFIX"), flush=True)
    print(f"prefix check: {'passed' if ok_all else 'FAILED'} (largest relative difference {worst_all:.2e}; the "
          f"printed values carry 8 significant digits)")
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
    q = sub.add_parser("prefix")
    q.add_argument("--datasets", required=True)
    q.add_argument("--lam", default="main", choices=core.LAMS)
    q.add_argument("--track", default="scaled", choices=core.TRACKS)
    q.add_argument("--cap", type=int, default=12)
    q.add_argument("--seed", type=int, default=10)
    t = sub.add_parser("_trace")
    for name in ("--dataset", "--lam", "--track", "--solver", "--loss"):
        t.add_argument(name, required=True)
    t.add_argument("--cap", type=int, required=True)
    t.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    {"check": cmd_check, "run": cmd_run, "epochs": cmd_epochs, "prefix": cmd_prefix,
     "_trace": cmd_trace}[args.cmd](args)


if __name__ == "__main__":
    main()
