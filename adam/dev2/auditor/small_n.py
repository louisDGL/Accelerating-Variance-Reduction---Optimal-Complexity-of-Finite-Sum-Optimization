"""Stress test for transfer: the leaders on SMALL-n subsamples of the development datasets (auditor, 24 Dec 2026).

Several fresh datasets of A4.7 have 2,000 to 7,000 rows, where the leaders' curvature feed (max(1024, 8 D) rows about
twice per pass) is as large as a pass. No fresh dataset and no stage C dataset is opened here: a problem is a random
subset (fixed generator, seed 12345) of the rows of a stage A dataset, features divided again by their root mean
square, lam = 1/n, reference value computed in this process by core.reference. One problem per line of --problems.

Tuning, a light copy of the registered one: lr in center * 2^k, k = -4..5, seeds 0 and 1, ranked by (number of seeds
reaching 1e-6, mean passes); then seeds 2 to 9 at the selected lr and at the default rule. Published methods without
a hyperparameter run at their default. Figure: median of passes + matrix passes at the first checkpoint <= 1e-6.

  python3 adam/tools/cluster.py submit -c 8 -t 40 -n audit_new-sn -- python3 <this file>
          --problems w8a:2000,protein:2000 --methods a,b --published newton_exact,bp_ssn_bns_c20,bp_dcd_lr
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench"))
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench", "methods"))

import numpy as np  # noqa: E402

import core  # noqa: E402
import run as harness  # noqa: E402

PROB = None


def med(v):
    v = sorted(v)
    k = len(v)
    return v[k // 2] if k % 2 else 0.5 * (v[k // 2 - 1] + v[k // 2])


def subset(name, m):
    p = core.load_problem(name, "main", "scaled")
    rows = np.sort(np.random.default_rng(12345).choice(p.n, size=min(m, p.n), replace=False))
    X, y = p._X[rows], p._y[rows]
    if isinstance(X, np.ndarray):
        rms = np.sqrt((X * X).mean(axis=0))
        X = np.ascontiguousarray(X[:, rms > 0] / rms[rms > 0])
    q = core.Problem(name, X, y, 1.0 / X.shape[0])
    q.b = 128
    r = core.reference(q, max_seconds=240.0, log=lambda *a: None)
    q.set_reference(r["fref"], r["cert"])
    return q


def one(job):
    method, cfg, seed = job
    r = harness.execute(PROB, harness.load_method(method), cfg, seed, stop_gap=1e-6)
    h = next(((float(p[0]), float(p[3])) for p in r["_rec"].points if float(p[2]) <= 1e-6), None)
    return h, r["cfg"], r["status"]


def main():
    global PROB
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--published", default="newton_exact,bp_ssn_bns_c20,bp_dcd_lr")
    a = ap.parse_args()
    for spec in a.problems.split(","):
        name, m = spec.split(":")
        PROB = subset(name, int(m))
        print(f"== {name} subset: n {PROB.n}, d {PROB.d}, K {PROB.K}, targets {PROB.targets}", flush=True)
        with Pool(len(os.sched_getaffinity(0))) as pool:
            for p in [x for x in a.published.split(",") if x]:
                spec_p = harness.load_method(p).SPEC
                try:
                    res = pool.map(one, [(p, None if spec_p["default"] else {}, s) for s in range(2, 10)], chunksize=1)
                except Exception as e:
                    print(f"  {p:15s} cannot run: {type(e).__name__}: {str(e)[:80]}", flush=True)
                    continue
                v = [sum(h) if h else math.inf for h, _, _ in res]
                pp = [h[0] if h else math.inf for h, _, _ in res]
                print(f"  {p:15s} published, default: median {med(v):.4g} (passes alone {med(pp):.4g}), "
                      f"{sum(x < math.inf for x in v)}/8", flush=True)
            for p in a.methods.split(","):
                sp = harness.load_method(p).SPEC
                c = sp["hypers"]["lr"]["center"]
                c = c(PROB) if callable(c) else c
                grid = [c * 2.0 ** k for k in range(-4, 6)]
                res = pool.map(one, [(p, {"lr": l}, s) for l in grid for s in (0, 1)], chunksize=1)
                sc = []
                for i, l in enumerate(grid):
                    hh = [res[2 * i + j][0] for j in (0, 1)]
                    sc.append((-sum(1 for h in hh if h), sum(h[0] if h else 100.0 for h in hh) / 2, l))
                best = min(sc)
                r2 = pool.map(one, [(p, {"lr": best[2]}, s) for s in range(2, 10)]
                              + [(p, None, s) for s in range(2, 10)], chunksize=1)
                v = [sum(h) if h else math.inf for h, _, _ in r2]
                pp = [h[0] if h else math.inf for h, _, _ in r2]
                t, d, tp = v[:8], v[8:], pp[:8]
                ok = [f"{l:.3g}" for s, _, l in sc if s == -2]
                print(f"  {p:15s} tuned lr {best[2]:.3g}: median {med(t):.4g} (passes alone {med(tp):.4g}) "
                      f"[{min(t):.4g}, {max(t):.4g}] {sum(x < math.inf for x in t)}/8; default lr "
                      f"{r2[8][1]['lr']:.3g}: {med(d):.4g} {sum(x < math.inf for x in d)}/8; lr reaching on both "
                      f"tuning seeds: {ok}", flush=True)


if __name__ == "__main__":
    main()
