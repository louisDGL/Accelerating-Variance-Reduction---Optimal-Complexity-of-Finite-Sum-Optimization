#!/usr/bin/env python3
"""Tests of promise.py, on opened problems only.

  python3 adam/recognized/test_promise.py unit
        no network: the lock refuses the fresh problems before any download, split and random features are those of
        the source (written again here with numpy's global generator), correction of rows, table, published file
  python3 adam/recognized/test_promise.py optimum [NAMES] [--workers N]
        downloads the problems, compares sizes with the public ones and our minimum (core.reference) with the published
        one, for the two ridge values. Expected: ours lower, by much less than 1e-4
  python3 adam/recognized/test_promise.py replay [NAMES] [--workers N]
        the source's SAGA (opts/saga.py) written again with the source's stream of batches, at the step that the
        published results show to be the best: the published curve must come back digit for digit (three are stored).
        Exception: where no step reached 1e-4 (phishing r2, ijcnn1) the best one may be so large that the run never
        settles, and rounding is amplified; at the smaller steps these runs come back too (checked apart, 1e-15)
  python3 adam/recognized/test_promise.py saga [NAMES] [--workers N] [--seeds 3]
        saga of adam/bench on our problem at the same steps (learning rate = eta/2 in our two-class softmax): passes to
        the absolute gap 1e-4 against the published ones. Differences left: our table starts with one full pass, our
        batches are independent, checkpoints every half pass, then every pass
  python3 adam/recognized/test_promise.py methods [NAMES] --files F1.py F2.py [--workers N]
        methods with their default rule, one seed, 40 passes: do they accept these problems (empty columns, zero rows,
        1.4 million columns)? Development figures only
The problems are stored as problems.py does; results are printed. Several problems: through adam/tools/cluster.py."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "bench"), os.path.join(os.path.dirname(HERE), "bench", "methods")]
import problems  # noqa: E402  (first: it puts adam/tools and adam/bench on the path)
import core      # noqa: E402
import promise   # noqa: E402

OPENED = [k for k in promise.TASKS if promise.TASKS[k]["status"] == "opened"]


def results():
    with open(promise.PUBLISHED) as f:
        return json.load(f)["problems"]


# ------------------------------------------------------------------ unit
def unit():
    import urllib.request
    import get_data
    calls = []

    def no_network(*a, **k):
        calls.append(a)
        raise AssertionError("network used")
    keep, urllib.request.urlopen = urllib.request.urlopen, no_network
    fresh = [k for k in promise.TASKS if promise.TASKS[k]["status"] == "fresh"]
    locked = get_data.frozen_problem()
    if locked:
        for name in fresh:
            for f in (promise.build, promise.pack, promise.raw, lambda n: promise.unpack(n, {}), lambda n: promise.published([n])):
                try:
                    f(name)
                except AssertionError:
                    raise
                except Exception as e:                         # the lock's own error
                    assert "frozen" in str(e) or "lock" in str(e).lower(), (name, e)
                else:
                    raise AssertionError("not refused: " + name)
    urllib.request.urlopen = keep
    assert not calls
    assert len(promise.TASKS) == 31 and len(fresh) == 7 and set(results()) == set(OPENED)
    print("lock: %s, %d fresh problems, no request" % ("refuses" if locked else "OPEN (method frozen), not tested", len(fresh)))

    # split, scaling and features, on artificial rows, against the source's formulas with the global generator
    r = np.random.default_rng(0)
    A = sp.random(203, 68, density=0.3, random_state=1, format="csr")
    lab = np.where(r.random(203) < 0.4, 1.0, -1.0)
    raw, promise.raw = promise.raw, lambda name: {"train": (A, lab), "test": None, "sha256": {}}
    out = promise.unpack("promise_phishing", promise.pack("promise_phishing"))
    promise.raw = raw
    np.random.seed(2468)
    idx = np.random.permutation(203)
    B = A.toarray() / np.linalg.norm(A.toarray(), axis=1)[:, None]
    W = np.random.randn(100, 68) / np.sqrt(100)
    b = np.random.uniform(0, 2 * np.pi, 100)
    Z = np.sqrt(2 / 100) * np.cos(B[idx] @ W.T + b)
    assert out["X"].shape == (162, 100) and np.abs(out["X"] - Z[:162]).max() < 1e-14
    assert np.abs(out["X_test"] - Z[162:]).max() < 1e-14
    assert np.array_equal(out["y"], (lab[idx[:162]] > 0) * 1) and np.array_equal(out["y_test"], (lab[idx[162:]] > 0) * 1)
    print("split and random features: same as the source's formulas")

    script = "sed -i '2s/.*/-1 1:0.5 7:2/' $1/webspam_wc_normalized_unigram.svm\nsed -i '1s/.*/0 1:9/' $1/HIGGS\n" \
             "sed -i '4s/.*/1 3:1/' $1/webspam_wc_normalized_unigram.svm"
    assert promise._fix_rows(b"a\nb\nc\nd\n", script, "webspam_wc_normalized_unigram.svm") == b"a\n-1 1:0.5 7:2\nc\n1 3:1\n"
    t = promise.TASKS["promise_a9a"]
    assert t["lams"]["main"](1000) == t["lams"]["r2"](1000) == 2e-5 and t["lams"]["r1"](1000) == 2e-4
    assert promise.promise_table().count("| promise_") == 31
    print("correction of rows, ridge, table: ok")


# ------------------------------------------------------------------ on real data
def problem(name, key):
    data = promise.build(name, test=False)
    t, X = promise.TASKS[name], data["X"]
    assert X.shape == (t["expected"]["n"], t["expected"]["d"]) and set(data["y"]) == {0, 1}, X.shape
    prob = core.Problem(name, X, data["y"], t["lams"][key](X.shape[0]), lam_name=key)
    prob.b = t["b"]
    return prob, data["info"], os.path.getsize(os.path.join(promise.DATA, name + ".npz"))


def optimum(name):
    lines = []
    for key in ("r2", "r1"):
        prob, info, size = problem(name, key)
        sq = prob.feature_stats()[0]
        ref = core.reference(prob, max_seconds=600, log=lambda *a: None)
        pub = results()[name][key]["minimum"]
        lines.append("%-18s %s n=%-6d d=%-7d nu*n=%-4g published %.11f ours %.11f difference %+.2e certificate %.1e  %5.1f s, "
                     "%d empty columns, row norms^2 %.3f to %.3f, %.2f MB on the disk" % (
                         name, key, prob.n, prob.d, promise.MU[key], pub, ref["fref"], pub - ref["fref"], ref["cert"],
                         ref["seconds"], info["empty_columns"], sq.min(), sq.max(), size / 1e6))
    return "\n".join(lines)


def replay(name):
    """Source: opts/saga.py lines of `step`; experiment.py: one permutation per epoch, runs of the grid one after the other
    in one process, so the permutations of the earlier steps are drawn first."""
    short = name[len("promise_"):]
    lines = []
    for key in ("r2", "r1"):
        rs = np.random.RandomState(promise.NP_SEED)
        X, y, Xt, _ = promise.split(name, promise.raw(name), rs)
        X, _ = promise.finish(name, X, Xt, rs, test=False)
        X = X if promise.SPEC[short][8] else sp.csr_matrix(X)
        y = np.where(y == y.max(), 1.0, -1.0)
        n, nu = len(y), promise.MU[key] / len(y)
        pub = results()[name][key]
        saga = pub["methods"]["saga"]
        eta = float(saga["best"])
        for value, passes in saga["passes"].items():           # increasing steps, the order of the source
            if value == saga["best"]:
                break
            for _ in range(passes or 200):
                rs.permutation(n)
        w, u, table, gaps = np.zeros(X.shape[1]), np.zeros(X.shape[1]), np.zeros(n), []
        for _ in range(len(saga["curve"])):
            perm = rs.permutation(n)
            for s in range(0, n, promise.BATCH):
                i = perm[s:s + promise.BATCH]
                Xi = X[i]
                new = -y[i] / (1 + np.exp(y[i] * (Xi @ w)))
                aux = Xi.T @ (new - table[i])
                g = u + aux / len(i)
                u += aux / n
                table[i] = new
                w -= eta * (nu * w + g)
            gaps.append(np.logaddexp(0, -y * (X @ w)).mean() + nu / 2 * (w @ w) - pub["minimum"])
        ours, theirs = np.array(gaps), np.array(saga["curve"], dtype=float)
        off = np.abs(ours / theirs - 1)
        lines.append("%-18s %s eta %.4g: %d epochs, largest relative difference of the gaps %.1e (first ten epochs %.1e; three "
                     "digits stored: at most 5e-3), last gap %.3e against %.3e" % (
                         name, key, eta, len(ours), np.nanmax(off), np.nanmax(off[:10]), ours[-1], theirs[-1]))
    return "\n".join(lines)


def saga_passes(job):
    name, key, seeds = job
    import saga
    prob, _, _ = problem(name, key)
    ref = core.reference(prob, max_seconds=600, log=lambda *a: None)
    prob.set_reference(ref["fref"], ref["cert"])
    pub = results()[name][key]
    target = promise.ABS_TARGET / (prob.f0 - prob.fref)
    row = []
    values = list(pub["methods"]["saga"]["passes"].items())
    for value, theirs in values + [("default", None)]:
        cfg = {"lr": float(value) / 2} if value != "default" else saga.default(prob)
        ours = []
        for seed in range(seeds):
            rec = core.Recorder(prob, budget=promise.PASS_LIMIT, stop_gap=target)
            with np.errstate(all="ignore"):
                saga.run(prob, cfg, seed, rec)
            ours.append(core.passes_to(rec.finish().points, target, budget=promise.PASS_LIMIT + 1))
        row.append("    eta %-9.4g published %-5s ours %s" % (2 * cfg["lr"], theirs if value != "default" else "(our default)",
                                                             " ".join("-" if p is None else "%.1f" % p for p in ours)))
    return "%s %s (absolute gap 1e-4, best published %s)\n%s" % (name, key, pub["methods"]["saga"]["best_passes"], "\n".join(row))


def methods(job):
    name, key, files = job
    import importlib
    prob, _, _ = problem(name, key)
    ref = core.reference(prob, max_seconds=600, log=lambda *a: None)
    prob.set_reference(ref["fref"], ref["cert"])
    target, lines = promise.ABS_TARGET / (prob.f0 - prob.fref), []
    for file in files:
        sys.path.insert(0, os.path.dirname(os.path.abspath(file)))
        mod = importlib.import_module(os.path.basename(file)[:-3])
        t0, prob.grads, prob.matrix = time.time(), 0, 0.0
        try:
            cfg = mod.SPEC["default"](prob)
            rec = core.Recorder(prob, budget=40, stop_gap=min(target, 1e-6), setup_grads=prob.grads, setup_matrix=prob.matrix)
            mod.run(prob, cfg, 0, rec)
            rec.finish()
            lines.append("    %-18s %s, gap %.1e, passes + matrix passes to 1e-4 absolute %s, to 1e-6 relative %s, %.1f s" % (
                mod.SPEC["name"], rec.status, rec.points[-1][2], *[
                    next(("%.2f + %.2f" % (q[0], q[3]) for q in rec.points if q[2] <= g), "-") for g in (target, 1e-6)],
                time.time() - t0))
        except Exception as e:                                 # a method that fails is a result of this test
            lines.append("    %-18s ERROR %s: %s" % (os.path.basename(file), type(e).__name__, str(e)[:200]))
    return "%s %s n=%d d=%d, absolute 1e-4 = relative %.2e\n%s" % (name, key, prob.n, prob.d, target, "\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("unit", "optimum", "replay", "saga", "methods"))
    p.add_argument("names", nargs="*")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--files", nargs="+", default=[])
    a = p.parse_args()
    if a.what == "unit":
        return unit()
    names = a.names or OPENED
    jobs = names
    if a.what in ("saga", "methods"):
        jobs = [(n, k, a.seeds if a.what == "saga" else a.files) for n in names for k in ("r2", "r1")]
    f = {"optimum": optimum, "replay": replay, "saga": saga_passes, "methods": methods}[a.what]
    t0 = time.time()
    with Pool(min(a.workers, len(jobs))) as pool:
        for line in pool.imap(f, jobs, chunksize=1):
            print(line, flush=True)
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
