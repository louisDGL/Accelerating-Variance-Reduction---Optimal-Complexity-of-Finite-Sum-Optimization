"""Independent recount of the data accesses of one method (auditor of the second round, 23 Dec 2026).

Run from the root of a private copy of the harness (adam/tools/dev_copy.sh), through the cluster helper:
  python3 adam/tools/cluster.py run -c 4 -t 9 -n auditor-q -- python3 <this file> --method M --dataset D
          [--cfg default | '{"lr": 0.1}'] [--seed 10] [--passes 6] [--twice]

core.py is not changed. The script replaces the class of the Problem object by a subclass that
  * keeps its own tally of the rows touched by every counted primitive (gradients and matrix passes, by the
    charges that adam/bench/README.md Section 1 states) and compares it with the counters of the harness that the
    recorder reports;
  * lists every back-projection whose rows are not the rows of the last charged call (a back-projection is free
    in the harness as "the second half of the same gradients": on other rows it would be an uncharged access);
  * measures the uncharged floating-point work of the free primitives, in units of passes (a back-projection of
    c columns on r rows is r c / (2 K) gradients, the accounting of prob.project): the squared back-projections,
    the stacked ones and the full ones of the drift control are all in it;
  * lists every read of the data matrix, of the labels or of the harness-only functions made from a file that is
    not core.py, and every write of the counters made from a file that is neither core.py nor run.py;
  * records what was spent before the first update.
With --twice the same configuration and seed are run twice and the checkpoints are compared (determinism).
"""
import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench"))

import numpy as np  # noqa: E402

import core  # noqa: E402
import run as harness  # noqa: E402

GUARDED = {"_X", "_y", "_Xsq", "_cache_X", "_cache_X2", "_block", "_block2", "_squares", "objective",
           "value_and_grad"}
COUNTERS = {"grads", "matrix"}


def _caller(depth=2):
    f = sys._getframe(depth)
    return os.path.basename(f.f_code.co_filename), f.f_lineno


class Tally:
    def __init__(self, prob):
        self.n, self.K = prob.n, prob.K
        self.grad = 0.0            # my count of charged gradients
        self.matrix = 0.0          # my count of matrix passes
        self.calls = {}
        self.last = None           # rows of the last charged call ("all" for a full call)
        self.unpaired = []         # back-projections on other rows
        self.bp_work = 0.0         # work of every back-projection, in gradients (r c / (2K))
        self.sq_work = 0.0         # of which squared
        self.full_bp_work = 0.0    # of which full (drift control and the like)
        self.direct = {}           # (name, file, line) -> count
        self.writes = {}
        self.first_update = None
        self.dup_rows = 0          # rows charged more than once inside one call (duplicates in idx)
        self.label_only = 0        # probabilities() on rows that are not the last charged rows

    def hit(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1


class AuditProblem(core.Problem):
    def __getattribute__(self, name):
        if name in GUARDED:
            fn, ln = _caller()
            if fn != "core.py":
                t = object.__getattribute__(self, "__dict__").get("_tally")
                if t is not None:
                    t.direct[(name, fn, ln)] = t.direct.get((name, fn, ln), 0) + 1
        return object.__getattribute__(self, name)

    def __setattr__(self, name, value):
        if name in COUNTERS:
            fn, ln = _caller()
            if fn not in ("core.py", "run.py"):
                t = self.__dict__.get("_tally")
                if t is not None:
                    t.writes[(name, fn, ln)] = t.writes.get((name, fn, ln), 0) + 1
        object.__setattr__(self, name, value)

    # ---- charged primitives
    def residuals(self, W, idx):
        t = self._tally
        t.hit("residuals")
        t.grad += len(idx)
        t.dup_rows += len(idx) - len(np.unique(idx))
        t.last = np.array(idx, copy=True)
        return core.Problem.residuals(self, W, idx)

    def full_residuals(self, W):
        t = self._tally
        t.hit("full_residuals")
        t.grad += self.n
        t.last = "all"
        return core.Problem.full_residuals(self, W)

    def hess_vec_residuals(self, W, V, idx=None, R=None):
        t = self._tally
        t.hit("hess_vec_residuals")
        t.grad += self.n if idx is None else len(idx)
        t.last = "all" if idx is None else np.array(idx, copy=True)
        return core.Problem.hess_vec_residuals(self, W, V, idx=idx, R=R)

    def weighted_gram(self, idx=None, w=None):
        t = self._tally
        t.hit("weighted_gram")
        t.matrix += (self.n if idx is None else len(idx)) / self.n
        return core.Problem.weighted_gram(self, idx=idx, w=w)

    def gram_matvec(self, v, idx=None):
        t = self._tally
        t.hit("gram_matvec")
        t.grad += (self.n if idx is None else len(idx)) / self.K
        return core.Problem.gram_matvec(self, v, idx=idx)

    def project(self, V, idx=None):
        t = self._tally
        t.hit("project")
        r = 1 if np.ndim(V) == 1 else np.shape(V)[1]
        t.grad += (self.n if idx is None else len(idx)) * r / (2.0 * self.K)
        return core.Problem.project(self, V, idx=idx)

    # ---- free primitives
    def backproject(self, Rb, idx, squared=False):
        t = self._tally
        t.hit("backproject_squared" if squared else "backproject")
        paired = isinstance(t.last, np.ndarray) and len(t.last) == len(idx) and np.array_equal(t.last, idx)
        if not paired:
            fn, ln = _caller()
            t.unpaired.append((fn, ln, len(idx), bool(squared)))
        w = len(idx) * np.shape(Rb)[1] / (2.0 * self.K)
        t.bp_work += w
        if squared:
            t.sq_work += w
        return core.Problem.backproject(self, Rb, idx, squared=squared)

    def full_backproject(self, R, squared=False):
        t = self._tally
        t.hit("full_backproject_squared" if squared else "full_backproject")
        w = self.n * np.shape(R)[1] / (2.0 * self.K)
        t.bp_work += w
        t.full_bp_work += w
        if squared:
            t.sq_work += w
        return core.Problem.full_backproject(self, R, squared=squared)

    def probabilities(self, Rb, idx=None):
        t = self._tally
        t.hit("probabilities")
        if idx is None or not (isinstance(t.last, np.ndarray) and len(t.last) == len(idx)
                               and np.array_equal(t.last, idx)):
            t.label_only += 1
        return core.Problem.probabilities(self, Rb, idx=idx)

    def feature_stats(self):
        self._tally.hit("feature_stats")
        return core.Problem.feature_stats(self)


def one(args, cfg):
    prob = core.load_problem(args.dataset, args.lam, "scaled")
    prob.b = args.b
    mod = harness.load_method(args.method)
    prob.__class__ = AuditProblem
    tally = Tally(prob)
    object.__setattr__(prob, "_tally", tally)

    orig_after = core.Recorder.after_update
    orig_init = core.Recorder.__init__

    def init(self, p, *a, **k):
        orig_init(self, p, *a, **k)
        # the default rule ran before the recorder: what it spent is in setup_grads / setup_matrix
        tally.setup = (float(p.grads), float(p.matrix), tally.grad, tally.matrix)

    def after(self, W):
        if tally.first_update is None:
            tally.first_update = {"harness_grads": float(prob.grads), "harness_matrix": float(prob.matrix),
                                  "my_grads": tally.grad, "my_matrix": tally.matrix,
                                  "bp_work": tally.bp_work, "calls": dict(tally.calls)}
        return orig_after(self, W)

    core.Recorder.__init__, core.Recorder.after_update = init, after
    try:
        r = harness.execute(prob, mod, cfg, args.seed, budget=args.passes, stop_gap=args.stop_gap)
    finally:
        core.Recorder.__init__, core.Recorder.after_update = orig_init, orig_after
    return prob, tally, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--lam", default="main")
    ap.add_argument("--cfg", default="default")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--passes", type=float, default=6.0)
    ap.add_argument("--stop-gap", type=float, default=0.0)
    ap.add_argument("--b", type=int, default=128)
    ap.add_argument("--twice", action="store_true")
    args = ap.parse_args()
    cfg = None if args.cfg == "default" else json.loads(args.cfg)

    prob, t, r = one(args, cfg)
    n = prob.n
    hg, hm = float(prob.grads), float(prob.matrix)
    print(f"RECOUNT {args.method} on {args.dataset} (lam {args.lam}, b {args.b}), cfg {r['cfg']}, seed {args.seed}, "
          f"budget {args.passes} passes: status {r['status']}, {r['updates']} updates")
    print(f"  n = {n}, d = {prob.d}, K = {prob.K}")
    print(f"  harness: {hg / n:.6f} passes, {hm:.6f} matrix passes (last checkpoint: {r['points'][-1][0]} passes, "
          f"{r['points'][-1][3]} matrix passes, gap {r['points'][-1][2]})")
    print(f"  my tally: {t.grad / n:.6f} passes, {t.matrix:.6f} matrix passes;  difference "
          f"{(hg - t.grad) / n:+.3e} passes, {hm - t.matrix:+.3e} matrix passes")
    fu = t.first_update
    if fu:
        print(f"  before the first update: harness {fu['harness_grads'] / n:.6f} passes, "
              f"{fu['harness_matrix']:.6f} matrix passes; my tally {fu['my_grads'] / n:.6f}, {fu['my_matrix']:.6f}; "
              f"calls {fu['calls']}")
    print(f"  calls: {dict(sorted(t.calls.items()))}")
    print(f"  duplicate rows inside one charged call (charged once each time they appear): {t.dup_rows}")
    print(f"  free back-projection work: {t.bp_work / n:.4f} pass-equivalents in all (a plain table method spends "
          f"0.5 per pass = {0.5 * t.grad / n:.4f} here); of which squared {t.sq_work / n:.4f}, full "
          f"{t.full_bp_work / n:.4f}; excess over the second half of the charged gradients: "
          f"{(t.bp_work - 0.5 * t.grad) / n:+.4f} pass-equivalents")
    print(f"  back-projections on rows that are not the rows of the last charged call: {len(t.unpaired)}")
    seen = {}
    for fn, ln, m, sq in t.unpaired:
        seen[(fn, ln, sq)] = seen.get((fn, ln, sq), 0) + m
    for (fn, ln, sq), m in sorted(seen.items()):
        print(f"      {fn}:{ln} squared={sq}: {m} rows in all = {m / n:.4f} passes")
    print(f"  probabilities() on rows that are not the last charged rows (labels only, no features): {t.label_only}")
    print(f"  direct reads of the data or of harness-only functions outside core.py: {len(t.direct)}")
    for (name, fn, ln), c in sorted(t.direct.items()):
        print(f"      {name} at {fn}:{ln} x{c}")
    print(f"  writes of the counters outside core.py and run.py: {len(t.writes)}")
    for (name, fn, ln), c in sorted(t.writes.items()):
        print(f"      {name} at {fn}:{ln} x{c}")
    for target in (1e-3, 1e-6):
        p = core.passes_to(r["_rec"].points, target, args.passes)
        if p is not None:
            mp = [q[3] for q in r["_rec"].points if q[0] == p][0]
            print(f"  reaches {target:g} at {p:.3f} passes + {mp:.3f} matrix passes = {p + mp:.3f}")
        else:
            print(f"  does not reach {target:g} within {args.passes} passes")
    ok = abs(hg - t.grad) < 1e-6 * max(1.0, hg) and abs(hm - t.matrix) < 1e-9 + 1e-9 * hm \
        and not t.direct and not t.writes and not t.unpaired
    print("  VERDICT of the recount: " + ("the harness counters equal my tally; no uncharged row access found"
                                           if ok else "SEE THE LINES ABOVE"))
    if args.twice:
        prob2, t2, r2 = one(args, cfg)
        a = [[p[0], p[2], p[3], p[4]] for p in r["_rec"].points]
        b2 = [[p[0], p[2], p[3], p[4]] for p in r2["_rec"].points]
        same = len(a) == len(b2) and all(x == y for x, y in zip(a, b2))
        print(f"  DETERMINISM: second run of the same configuration and seed: checkpoints "
              f"{'identical (passes, gap at full precision, matrix passes, updates)' if same else 'DIFFER'}; "
              f"final gap {r['final_gap_full']!r} against {r2['final_gap_full']!r}")


if __name__ == "__main__":
    main()
