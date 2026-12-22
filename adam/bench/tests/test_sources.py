#!/usr/bin/env python3
"""Checks of the baselines against their sources, written by the independent checker "sources" (who wrote none of
the methods). Notes: paper/adam/notes/bench_check_sources.md. Everything is printed; nothing is written to disk.

    python3 adam/bench/tests/test_sources.py unit
        light, local (a few seconds): invariants of the estimators on tiny synthetic problems
          U1  mean over ALL batches of one update = the update made with the full batch (unbiased estimator),
              for saga, cov_saga, lsvrg, svrg_bb, lkatyusha, sgd, sketchysaga_ssn, sketchysaga_nys;
          U2  identical samples: lsvrg and svrg_bb follow gradient descent exactly;
          U3  K = 2: sketchysaga_ssn equals a direct implementation of the paper's binary Algorithm 4 with
              nu = lam/2 and rho/2 (the factor 2 of the change of variables w = w_1 - w_0).
    python3 adam/tools/cluster.py submit -c 16 -t 30 -n NAME -- python3 adam/bench/tests/test_sources.py scan --dataset phishing
        wider scan of the tuned hyperparameters than the declared box (tuning seeds, tuning stop rules): is the
        best value inside the box, inside its one-sided extension, or outside?
    python3 adam/tools/cluster.py submit -c 16 -t 30 -n NAME -- python3 adam/bench/tests/test_sources.py promise
        SketchySAGA against the numbers of its paper (arXiv:2309.02014v3, Table 10, page 39) in the paper's own
        setting, and the default damping rho on the benchmark's scaled track (literal 1e-3 against 1e-3 times the
        mean squared row norm).
    python3 adam/tools/cluster.py run -c 16 -t 8 -- python3 adam/bench/tests/test_sources.py extra
        lkatyusha with mu scanned as well; cov_saga on a9a around the best point of the wide scan.
"""
import argparse
import importlib.util
import itertools
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
import core  # noqa: E402


def load_run():
    """run.py loaded by path (registered in sys.modules so that a pool can pickle what it defines)."""
    if "bench_run" not in sys.modules:
        spec = importlib.util.spec_from_file_location("bench_run", BENCH / "run.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["bench_run"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["bench_run"]


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


# ====================================================================== unit tests
def synthetic(n=12, d=4, K=3, lam=0.05, seed=0, b=3, identical=False):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    y = rng.integers(0, K, n)
    y[:K] = np.arange(K)                               # every class present
    if identical:
        X = np.tile(X[:1], (n, 1))
        y = np.full(n, K - 1)
    prob = core.Problem("synthetic", X, y, lam)
    prob.b = b
    return prob


class Tape:
    """Minimal recorder: keeps a copy of the iterate after every update and stops after `stop_after` updates."""

    def __init__(self, stop_after):
        self.W, self.stop, self.n, self.updates, self.memory = [], False, stop_after, 0, 0

    def room(self, c):
        return True

    def note_memory(self, f):
        pass

    def passes(self):
        return 0.0

    def after_update(self, W):
        self.W.append(np.array(W, copy=True))
        self.updates += 1
        self.stop = self.updates >= self.n


def run_with_batches(mod, prob, cfg, seed, fixed, last):
    """Run the method for len(fixed) + 1 updates on a prescribed stream of batches: `fixed`, then `last`."""
    def fake(prob_, seed_, b_, order="iid"):
        for idx in fixed:
            yield idx
        while True:
            yield last
    true = core.batches
    core.batches = fake
    try:
        tape = Tape(len(fixed) + 1)
        mod.run(prob, cfg, seed, tape)
    finally:
        core.batches = true
    return tape.W[len(fixed)]


def unit_unbiased(run):
    """U1. After two updates on fixed batches, the third update is an affine function of the gradient estimator
    for all the methods below (their step and preconditioner do not depend on the third batch). So the mean of
    the third iterate over ALL batches of b distinct indices must equal the third iterate obtained with the batch
    {all n samples}, for which every estimator is the exact gradient."""
    prob = synthetic()
    n, b = prob.n, prob.b
    fixed = [np.array([0, 5, 7]), np.array([2, 5, 11])]
    cfgs = {"saga": {"lr": 0.3}, "cov_saga": {"lr": 0.5, "delta": 0.4}, "lsvrg": {"lr": 0.3, "p": 0.5},
            "svrg_bb": {"lr0": 0.3, "m": 10}, "lkatyusha": {"L": 2.0}, "sgd": {"lr": 0.3},
            "sketchysaga_ssn": {"step_scale": 1.0, "rho": 0.1}, "sketchysaga_nys": {"step_scale": 1.0, "rho": 0.1}}
    worst = 0.0
    for name, cfg in cfgs.items():
        mod = run.load_method(name)
        acc, count = 0.0, 0
        for comb in itertools.combinations(range(n), b):
            acc = acc + run_with_batches(mod, prob, cfg, 3, fixed, np.array(comb))
            count += 1
        full = run_with_batches(mod, prob, cfg, 3, fixed, np.arange(n))
        err = float(np.abs(acc / count - full).max() / max(1e-300, np.abs(full).max()))
        # for SAGA itself, also against the exact gradient step from the second iterate
        extra = ""
        if name == "saga":
            W2 = run_with_batches(mod, prob, cfg, 3, fixed[:1], fixed[1])
            g = prob.value_and_grad(W2)[1]
            e2 = float(np.abs(full - (W2 - cfg["lr"] * g)).max())
            extra = f"; full-batch update against W - lr grad F(W): {e2:.1e}"
            worst = max(worst, e2)
        log(f"U1 {name:16s} mean over {count} batches against the full batch: relative difference {err:.1e}{extra}")
        worst = max(worst, err)
    assert worst < 1e-10, worst
    return worst


def unit_identical(run):
    """U2. With n identical samples every batch gradient is the full gradient, so L-SVRG and the first epoch of
    SVRG-BB are gradient descent with their step, whatever the batches and the reference updates."""
    prob = synthetic(identical=True)
    T, lr = 8, 0.2
    W = np.zeros((prob.K, prob.d))
    for _ in range(T):
        W = W - lr * prob.value_and_grad(W)[1]
    worst = 0.0
    # (not SAGA: its table holds gradients taken at different iterates, so its estimator differs from the full
    # gradient even when the samples are identical; measured 1.7e-3 after 8 updates)
    for name, cfg in {"lsvrg": {"lr": lr, "p": 0.3}, "svrg_bb": {"lr0": lr, "m": 50}}.items():
        mod = run.load_method(name)
        tape = Tape(T)
        mod.run(prob, cfg, 5, tape)
        err = float(np.abs(tape.W[T - 1] - W).max())
        log(f"U2 {name:16s} identical samples, {T} updates against gradient descent: {err:.1e}")
        worst = max(worst, err)
    assert worst < 1e-12, worst
    return worst


def unit_binary_sketchysaga(run):
    """U3. Direct implementation of Algorithm 4 of arXiv:2309.02014v3 (page 17) for binary logistic regression
    f_i(w) = log(1 + exp(a_i^T w)) - y_i a_i^T w, objective mean f_i + (nu/2)|w|^2, with the SSN preconditioner of
    eq. (2) (page 8): P = (1/b_H) sum_S phi''(a_i^T w) a_i a_i^T + rho_bin I, table at zero, update
    w <- w - eta P^{-1} (g + nu w). The harness method on the same data seen as K = 2 softmax with lam = 2 nu and
    rho = 2 rho_bin must give w_1 - w_0 = w at every update (same batches, same Hessian batch, the harness's own
    eta), and its lambda_P must be lambda_max((H_S2 + nu I) P^{-1}) of the binary problem."""
    ssn = run.load_method("sketchysaga_ssn")
    worst = 0.0
    for d, tag in ((5, "b_H >= d (Cholesky form)"), (9, "b_H < d (row-space / Woodbury form)")):
        n, b, lam, rho, seed, T = 40, 4, 0.05, 0.2, 7, 9      # rho >= lam: the method clips rho at lam
        prob = synthetic(n=n, d=d, K=2, lam=lam, seed=1, b=b)
        A, y = prob._X, prob._y.astype(float)           # test code only: the direct implementation needs the rows
        tape = Tape(T)
        _, slog = ssn.sketchy_saga(prob, {"step_scale": 1.0, "rho": rho}, seed, tape, ssn.SubsampledNewton)
        eta, lam_p = slog[0][2], slog[0][1]
        # the Hessian batches of the harness run (same generator, same order of draws)
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
        bh = int(math.sqrt(n))
        S1 = rng.choice(n, bh, replace=False)
        S2 = rng.choice(n, bh, replace=False)
        nu, rho_bin = lam / 2.0, rho / 2.0

        def hess(S, w):
            s = 1.0 / (1.0 + np.exp(-A[S] @ w))
            return (A[S] * (s * (1.0 - s))[:, None]).T @ A[S] / len(S)

        w = np.zeros(d)
        P = hess(S1, w) + rho_bin * np.eye(d)
        lam_p_direct = float(np.max(np.real(np.linalg.eigvals((hess(S2, w) + nu * np.eye(d)) @ np.linalg.inv(P)))))
        assert abs(eta - max(0.5 / (lam * n + lam_p), 1.0 / (3.0 * lam_p))) < 1e-15
        table, avg = np.zeros(n), np.zeros(d)
        stream = core.batches(prob, seed, b, "rr")
        err = 0.0
        for t in range(T):
            idx = next(stream)
            new = 1.0 / (1.0 + np.exp(-A[idx] @ w)) - y[idx]
            aux = A[idx].T @ (new - table[idx])
            g = avg + aux / len(idx)
            avg += aux / n
            table[idx] = new
            w = w - eta * np.linalg.solve(P, g + nu * w)
            Wh = tape.W[t]
            err = max(err, float(np.abs((Wh[1] - Wh[0]) - w).max()), float(np.abs(Wh[1] + Wh[0]).max()))
        rel = abs(lam_p - lam_p_direct) / lam_p_direct
        log(f"U3 sketchysaga_ssn K = 2, {tag}: iterates against the direct binary Algorithm 4 over {T} updates "
            f"{err:.1e} (|w| = {np.linalg.norm(w):.3f}); lambda_P {lam_p:.6f} against dense binary "
            f"{lam_p_direct:.6f} (relative {rel:.1e})")
        worst = max(worst, err)
        assert err < 1e-9 and rel < 1e-3, (err, rel)
    return worst


def cmd_unit(args):
    run = load_run()
    unit_unbiased(run)
    unit_identical(run)
    unit_binary_sketchysaga(run)
    log("unit: all checks passed")


# ====================================================================== pool worker
G = {}


def _one(task):
    method, cfg, seed, kind, budget, stop = task
    run = load_run()
    prob, mod = G["prob"], run.load_method(method)
    if kind == "tune":
        r = run.execute(prob, mod, cfg, seed, stop_gap=run.selection_target(mod.SPEC), stall=True)
    else:
        r = run.execute(prob, mod, cfg, seed, budget=budget, stop_gap=stop)
    r.pop("_rec")
    return r


# ====================================================================== wider scan of the boxes
SCAN_METHODS = ["saga", "sag_ls", "lsvrg", "svrg_bb", "lkatyusha", "saga_muon", "cov_saga", "adamsaga", "table_adam",
                "scaled_lsvrg", "adam", "sgd", "sketchysaga_ssn", "sketchysaga_nys", "newton_cg_sub"]


def cmd_scan(args):
    """For every method: the declared box is the coarse grid of run.py (one hyperparameter: centre * ratio^e,
    |e| <= 3.5, extended once to |e| <= 7.5 on one side; two: |e1| <= 1.5 and |e2| <= 1, extended once to 3.5 and
    2). The wide scan covers |e| <= 9.5 (one) and |e1| <= 4.5, |e2| <= 3 (two) with the tuner's own seeds, stop
    rules and score. Printed: the best point of the wide scan, where it sits, and the best score inside the box."""
    run = load_run()
    prob = core.load_problem(args.dataset, "main", "scaled")
    prob.b = 128
    G["prob"] = prob
    methods = args.methods.split(",") if args.methods else SCAN_METHODS
    workers = len(os.sched_getaffinity(0))
    log(f"scan on {prob.name} (scaled, main, b = 128): n = {prob.n}, d = {prob.d}, K = {prob.K}, {workers} workers")
    with Pool(workers) as pool:
        for name in methods:
            mod = run.load_method(name)
            if mod.SPEC.get("needs_dense") and prob.sparse:
                continue
            axes = [run.Axis(k, h, prob) for k, h in mod.SPEC["hypers"].items()]
            target = run.selection_target(mod.SPEC)
            if len(axes) == 1:
                pts = [(k - 9.5,) for k in range(20)]
                box, ext = (3.5,), (7.5,)
            else:
                pts = [(e1, float(e2)) for e1 in np.arange(-4.5, 5.0) for e2 in range(-3, 4)]
                box, ext = (1.5, 1.0), (3.5, 2.0)
            cfgs = [{a.name: a.at(e) for a, e in zip(axes, pt)} for pt in pts]
            t0 = time.time()
            res = pool.map(_one, [(name, c, s, "tune", None, None) for c in cfgs for s in run.TUNE_SEEDS],
                           chunksize=1)
            keys = [run.score(res[2 * i:2 * i + 2], target, core.BUDGET) for i in range(len(pts))]

            def show(k):
                return "%.4g passes" % k[1] if k[0] == 0 else "gap %.2g" % k[1]

            ib = min(range(len(pts)), key=lambda i: keys[i])
            inbox = [i for i, p in enumerate(pts) if all(abs(e) <= m + 1e-9 for e, m in zip(p, box))]
            ibox = min(inbox, key=lambda i: keys[i])
            where = ("inside the box" if ib in inbox else
                     "in the one-sided extension" if all(abs(e) <= m + 1e-9 for e, m in zip(pts[ib], ext))
                     else "OUTSIDE the box and its extension")
            log(f"{name}: centres " + ", ".join(f"{a.name} = {a.center:.4g} (ratio {a.ratio:g})" for a in axes)
                + f"; target {target:g}; {len(pts)} points, {time.time() - t0:.0f} s")
            log(f"    wide best  e = {pts[ib]} cfg " + ", ".join(f"{k} = {v:.4g}" for k, v in cfgs[ib].items())
                + f": {show(keys[ib])}  [{where}]")
            log(f"    box best   e = {pts[ibox]} cfg " + ", ".join(f"{k} = {v:.4g}" for k, v in cfgs[ibox].items())
                + f": {show(keys[ibox])}")
            if len(axes) == 1:
                log("    profile: " + "; ".join(f"{p[0]:+.1f}: {show(k)}" for p, k in zip(pts, keys)))
            else:
                good = sorted(range(len(pts)), key=lambda i: keys[i])[:6]
                log("    six best: " + "; ".join(f"{pts[i]}: {show(keys[i])}" for i in good))


# ====================================================================== SketchySAGA against its paper
TABLE10 = {"a9a": 15, "mushrooms": 20, "phishing": 71, "w8a": 28}      # epochs to an absolute gap 1e-4 (page 39)


def first_hit(points, stop):
    for p in points:
        if float(p[2]) <= stop:
            return p
    return None


def cmd_promise(args):
    run = load_run()
    workers = len(os.sched_getaffinity(0))
    seeds = (10, 11, 12)
    # ---- (a) the paper's setting: binary logistic regression with nu = 1e-2/n (Section 6, page 33), rows of unit
    # norm (the public code normalizes the rows; second-hand, read by the author of the method), b_g = 256,
    # defaults rho = 1e-3 and r = 10. In the K = 2 softmax parametrization of the harness this is lam = 2 nu and
    # rho = 2e-3 (test U3). "Epochs" = stochastic gradients / n, as the paper counts; "passes" = everything counted
    # by the protocol (Hessian batches and Hessian products included).
    log("(a) Table 10 of arXiv:2309.02014v3 (SketchySAGA-NySSN, epochs to an absolute gap 1e-4, nu = 1e-2/n)")
    for ds, paper in TABLE10.items():
        p0 = core.load_problem(ds, "ill", "raw", need_ref=False)
        X = np.asarray(p0._X, dtype=float)              # test code only: builds the paper's preprocessing
        norms = np.sqrt((X * X).sum(axis=1))
        norms[norms == 0] = 1.0
        n = X.shape[0]
        prob = core.Problem(ds + "-unitrows", X / norms[:, None], p0._y, 2e-2 / n, track="raw", lam_name="paper")
        prob.b = 256
        ref = core.reference(prob, max_seconds=300.0, log=lambda s: None)
        prob.set_reference(ref["fref"], ref["cert"])
        stop = 1e-4 / (prob.f0 - prob.fref)
        G["prob"] = prob
        tasks = [(m, {"step_scale": 1.0, "rho": 2e-3}, s, "report", 200, stop)
                 for m in ("sketchysaga_nys", "sketchysaga_ssn") for s in seeds]
        with Pool(min(workers, len(tasks))) as pool:
            res = pool.map(_one, tasks, chunksize=1)
        for j, m in enumerate(("sketchysaga_nys", "sketchysaga_ssn")):
            out = []
            for r in res[3 * j:3 * j + 3]:
                h = first_hit(r["points"], stop)
                out.append("not reached (%s, final gap %.1e abs)" % (r["status"][:9], float(r["points"][-1][2])
                                                                     * (prob.f0 - prob.fref))
                           if h is None else "%.1f epochs (%.1f counted passes)" % (h[4] * prob.b / n, h[0]))
            log(f"  {ds:10s} n = {n}, d = {prob.d}, K = {prob.K}, reference certificate {prob.cert:.1e}: {m}: "
                + "; ".join(out) + (f"   [paper, NySSN: {paper} epochs]" if j == 0 else ""))
    # ---- (b) the default damping on the benchmark's scaled track. The paper's rho = 1e-3 is given for rows of
    # unit norm; on other data the same method is rho = 1e-3 * mean ||x_i||^2 (the Hessian scales with the squared
    # row norm). Literal against scaled, default step, seeds 10-12, benchmark cells (scaled, lam = 1/n, b = 128).
    log("(b) default rho on the scaled track: literal 1e-3 against 1e-3 * mean ||x_i||^2 (passes to 1e-3 / 1e-6)")
    for ds in args.datasets.split(","):
        prob = core.load_problem(ds, "main", "scaled")
        prob.b = 128
        G["prob"] = prob
        msq = float(prob.feature_stats()[0].mean())
        variants = [("literal 1e-3", 1e-3), ("1e-3 * mean|x|^2 = %.3g" % (1e-3 * msq), 1e-3 * msq)]
        meths = ("sketchysaga_ssn", "sketchysaga_nys") if ds != "mnist" else ("sketchysaga_nys",)
        tasks = [(m, {"step_scale": 1.0, "rho": rho}, s, "report", core.BUDGET, 1e-6)
                 for m in meths for _, rho in variants for s in seeds]
        with Pool(min(workers, len(tasks))) as pool:
            res = pool.map(_one, tasks, chunksize=1)
        k = 0
        for m in meths:
            for label, _ in variants:
                out = []
                for r in res[k:k + 3]:
                    pts = [[q[0], q[1], float(q[2])] for q in r["points"]]
                    a, c = core.passes_to(pts, 1e-3), core.passes_to(pts, 1e-6)
                    out.append("%s / %s%s" % ("-" if a is None else "%.1f" % a, "-" if c is None else "%.1f" % c,
                                              "" if c is not None else " (final gap %.1e)" % pts[-1][2]))
                k += 3
                log(f"  {ds:10s} mean|x|^2 = {msq:.4g}  {m} rho {label}: " + "; ".join(out))


# ====================================================================== two follow-ups of the scan
def cmd_extra(args):
    """(1) lkatyusha with its strong-convexity parameter mu scanned as well (cfg["mu"], an override the method
    file already has): how much does the shipped form (mu = lam) lose? (2) cov_saga on a9a: a finer scan of the
    corner where the wide scan found its best point, outside the declared box."""
    run = load_run()
    workers = len(os.sched_getaffinity(0))

    def show(k):
        return "%.4g passes" % k[1] if k[0] == 0 else "gap %.2g" % k[1]

    for ds in ("phishing", "a9a"):
        prob = core.load_problem(ds, "main", "scaled")
        prob.b = 128
        G["prob"] = prob
        mod = run.load_method("lkatyusha")
        ax = run.Axis("L", mod.SPEC["hypers"]["L"], prob)
        grid = [(e1, k) for e1 in np.arange(-4.5, 1.0, 0.5) for k in range(0, 6)]
        cfgs = [{"L": ax.at(e1), "mu": prob.lam * 4.0 ** k} for e1, k in grid]
        with Pool(workers) as pool:
            res = pool.map(_one, [("lkatyusha", c, s, "tune", None, None) for c in cfgs for s in run.TUNE_SEEDS],
                           chunksize=1)
        keys = [run.score(res[2 * i:2 * i + 2], 1e-6, core.BUDGET) for i in range(len(grid))]
        log(f"lkatyusha on {ds}: L centre {ax.center:.4g}, lam = {prob.lam:.3g}; best per value of mu "
            f"(L = centre * 4^e, e from -4.5 to 0.5 by 0.5):")
        for k in range(0, 6):
            ii = [i for i, g in enumerate(grid) if g[1] == k]
            ib = min(ii, key=lambda i: keys[i])
            log(f"    mu = {4 ** k:4d} lam: best e = {grid[ib][0]:+.1f} (L = {cfgs[ib]['L']:.4g}): {show(keys[ib])}")
    prob = core.load_problem("a9a", "main", "scaled")
    prob.b = 128
    G["prob"] = prob
    mod = run.load_method("cov_saga")
    axes = [run.Axis(k, h, prob) for k, h in mod.SPEC["hypers"].items()]
    grid = [(e1, e2) for e1 in np.arange(-4.0, 0.0, 0.5) for e2 in np.arange(-5.0, 2.0, 1.0)]
    cfgs = [{a.name: a.at(e) for a, e in zip(axes, pt)} for pt in grid]
    with Pool(workers) as pool:
        res = pool.map(_one, [("cov_saga", c, s, "tune", None, None) for c in cfgs for s in run.TUNE_SEEDS],
                       chunksize=1)
    keys = [run.score(res[2 * i:2 * i + 2], 1e-6, core.BUDGET) for i in range(len(grid))]
    good = sorted(range(len(grid)), key=lambda i: keys[i])[:8]
    log("cov_saga on a9a, finer scan (lr = 2 * 4^e1, delta = 4^e2), eight best: "
        + "; ".join(f"{grid[i]}: {show(keys[i])}" for i in good))
    inbox = [i for i, p in enumerate(grid) if abs(p[0]) <= 1.5 and abs(p[1]) <= 1.0]
    ib = min(inbox, key=lambda i: keys[i])
    log(f"    best of this grid inside the declared box: {grid[ib]}: {show(keys[ib])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("unit")
    p = sub.add_parser("scan")
    p.add_argument("--dataset", required=True)
    p.add_argument("--methods", default="")
    p = sub.add_parser("promise")
    p.add_argument("--datasets", default="a9a,phishing,pendigits,mnist")
    sub.add_parser("extra")
    args = ap.parse_args()
    {"unit": cmd_unit, "scan": cmd_scan, "promise": cmd_promise, "extra": cmd_extra}[args.cmd](args)


if __name__ == "__main__":
    main()
