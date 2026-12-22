#!/usr/bin/env python3
"""Tests of the full-batch baselines of adam/bench (lbfgs, newton_cg, newton_cg_sub). Run from the repository root:

  python3 adam/bench/tests/test_fullbatch.py            # checks 1-5 (about a minute, one process)
  python3 adam/bench/tests/test_fullbatch.py --tune     # also check 6: the harness's tuning of newton_cg_sub on
                                                        # phishing and pendigits, written to a temporary folder

1. The helper newton_cg.full_value_residuals (the missing value primitive) returns the harness objective and the
   residuals of prob.full_residuals bit for bit, and charges n component gradients.
2. lbfgs through the primitives follows scipy's L-BFGS-B run on the harness's own value_and_grad (uncounted),
   iterate by iterate, and is charged exactly one pass per function-gradient evaluation.
3. newton_cg is charged 1 + sum over steps of (CG products + Armijo trials) passes; newton_cg_sub the same with
   s/n per product.
4. Targets on the scaled track, main lam: passes to 1e-3, 1e-6, 1e-9 within 100 passes (and within 400 when 100 is
   not enough), seed 10.
5. The default rule of newton_cg_sub reaches 1e-6 on both datasets within the budget.
Every check prints its numbers; an assertion stops the script at the first failure."""
import argparse
import os
import sys
import tempfile
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH / "methods"))
import core        # noqa: E402
import lbfgs       # noqa: E402
import newton_cg   # noqa: E402
import run as harness  # noqa: E402

DATASETS = ("phishing", "pendigits")


class CaptureRec(core.Recorder):
    """Recorder that also keeps (component gradients charged, copy of W) at every update."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.trace = []

    def after_update(self, W):
        self.trace.append((self.prob.grads, np.array(W, copy=True)))
        super().after_update(W)


def check_value(prob):
    rng = np.random.default_rng(1)
    worst, same, charge = 0.0, True, True
    for scale in (0.0, 0.1, 1.0, 10.0):
        W = scale * rng.standard_normal((prob.K, prob.d))
        g0 = prob.grads
        F, R = newton_cg.full_value_residuals(prob, W)
        charge &= prob.grads - g0 == prob.n
        worst = max(worst, abs(F - prob.objective(W)) / abs(prob.objective(W)))
        same &= bool(np.array_equal(R, prob.full_residuals(W)))
    print(f"  [1] {prob.name}: helper value vs harness objective, largest relative difference {worst:.1e}; residuals "
          f"identical to full_residuals: {same}; charge n per call: {charge}")
    assert worst == 0.0 and same and charge


def check_lbfgs_vs_scipy(prob, m=10, iters=25):
    from scipy.optimize import minimize
    K, d = prob.K, prob.d
    direct, nfev = [], [0]

    def fg(w):
        nfev[0] += 1
        F, G = prob.value_and_grad(w.reshape(K, d))
        return F, G.ravel()

    def cb(xk):
        direct.append((nfev[0], prob.objective(xk.reshape(K, d))))
        if len(direct) >= iters:
            raise StopIteration

    try:
        minimize(fg, np.zeros(K * d), jac=True, method="L-BFGS-B", callback=cb,
                 options={"maxcor": m, "maxls": lbfgs.MAXLS, "ftol": 0.0, "gtol": 0.0, "maxiter": 10 ** 9})
    except StopIteration:
        pass
    rec = CaptureRec(prob, budget=100, stop_gap=0.0)
    with np.errstate(over="ignore"):
        try:
            lbfgs.lbfgs_loop(prob, _Budget(rec, iters), m)
        except StopIteration:
            pass
    worst, evals_ok = 0.0, True
    for k in range(iters):
        g, W = rec.trace[k]
        Fk = prob.objective(W)
        worst = max(worst, abs(Fk - direct[k][1]) / (prob.f0 - prob.fref))
        evals_ok &= (g == direct[k][0] * prob.n)
    print(f"  [2] {prob.name}: lbfgs (m = {m}) vs scipy L-BFGS-B on value_and_grad, first {iters} iterations: "
          f"largest |F difference|/(F0 - Fref) {worst:.1e}; charged passes = scipy's evaluation count: {evals_ok} "
          f"(iteration {iters}: {direct[iters - 1][0]} evaluations)")
    assert worst < 1e-8 and evals_ok


class _Budget:
    """Forwarding wrapper that stops a run after a given number of updates (test 2 only)."""

    def __init__(self, rec, updates):
        self._rec, self._left = rec, updates

    def __getattr__(self, k):
        return getattr(self._rec, k)

    def after_update(self, W):
        self._rec.after_update(W)
        self._left -= 1
        if self._left <= 0:
            raise StopIteration


def check_newton_costs(prob, frac=None):
    tr = []
    rec = CaptureRec(prob, budget=100, stop_gap=0.0)
    if frac is None:
        newton_cg.newton_loop(prob, rec, 10, trace=tr)
        s = prob.n
    else:
        newton_cg.newton_loop(prob, rec, 10, frac=frac, zeta=0.01, maxcg=10, trace=tr)
        s = max(1, int(round(frac * prob.n)))
    expected = prob.n                               # the gradient at W_0
    ok = True
    for (cg, alpha, gn, eta), (g, W) in zip(tr, rec.trace):
        trials = 1 + int(round(np.log2(1.0 / alpha)))
        expected += cg * s + trials * prob.n
        ok &= abs(g - expected) < 1e-6
    name = "newton_cg" if frac is None else f"newton_cg_sub (frac {frac})"
    print(f"  [3] {prob.name}: {name}: charged passes = 1 + sum(CG products x {s}/{prob.n} + trials) at all "
          f"{len(tr)} steps: {ok}; CG products per step {[t[0] for t in tr][:12]}; steps {[t[1] for t in tr][:12]}")
    assert ok


def passes_to_targets(prob, mod, cfg, budget=100):
    r = harness.execute(prob, mod, cfg, 10, budget=budget, stop_gap=0.0 if budget > 100 else None)
    pts = r["_rec"].points
    return {t: core.passes_to(pts, t, budget) for t in (1e-3, 1e-6, 1e-9)}, r


def fmt(h):
    return ", ".join(f"{t:g}: {'-' if p is None else round(p, 2)}" for t, p in h.items())


def check_targets(prob):
    out = {}
    for name, cfg in (("lbfgs", {}), ("lbfgs", None), ("newton_cg", {}), ("newton_cg_sub", None)):
        mod = harness.load_method(name)
        h, r = passes_to_targets(prob, mod, cfg)
        line = f"  [4] {prob.name}: {name} cfg {r['cfg']}: passes to {fmt(h)} ({r['seconds']} s)"
        if h[1e-6] is None:
            h4, r4 = passes_to_targets(prob, mod, cfg, budget=400)
            line += f"; with a 400-pass budget: {fmt(h4)}"
            assert h4[1e-6] is not None, "no convergence even with 400 passes"
        print(line)
        out[(name, str(r["cfg"]))] = h
    assert out[("newton_cg_sub", "{'frac': 0.1, 'maxcg': 10}")][1e-6] is not None     # check 5
    return out


def tune_in_tmp(dataset):
    """Check 6: run.py tune for newton_cg_sub, result file in a temporary folder (not in adam/results)."""
    tmp = Path(tempfile.mkdtemp(prefix="bench-fullbatch-"))
    core.RES = tmp
    args = argparse.Namespace(dataset=dataset, method="newton_cg_sub", lam="main", track="scaled", b=128, workers=1)
    try:
        harness.cmd_tune(args)
    except ValueError as e:                         # its last log line expects a file under the repository
        if "subpath" not in str(e):
            raise
    import json
    f = next(tmp.rglob("newton_cg_sub.json"))
    d = json.loads(f.read_text())
    print(f"  [6] {dataset}: selected {d['tuned']['selected']}, extension {d['tuned']['extension_configurations']}, "
          f"tuned {d['tuned']['summary']}; default {d['default']['summary']}  (file {f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    for ds in DATASETS:
        prob = core.load_problem(ds)
        check_value(prob)
        check_lbfgs_vs_scipy(prob)
        check_newton_costs(prob)
        check_newton_costs(prob, frac=0.1)
        check_targets(prob)
    if args.tune:
        for ds in DATASETS:
            tune_in_tmp(ds)
    print("all checks passed")


if __name__ == "__main__":
    main()
