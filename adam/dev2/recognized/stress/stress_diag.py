#!/usr/bin/env python3
"""Diagnosis (not a proposal) of the slow or non-monotone runs of ct_adam10 found by the stress test: the same engine with ONE internal
constant changed at a time, on seeds 10 to 13, b = 128. The engine file is not modified.  python3 work/stress_diag.py CAP problem:lam ...
What is printed: gap at some passes, final state, number of steps shortened by the limit on the path, theta, rows read again."""
import json, os, sys
import multiprocessing as mp
import numpy as np
import stress_sets2 as S2
import stress_run as R
R.S = S2; R.core._get_data = lambda: S2
import importlib.util
sys.path.insert(0, os.path.join(str(R.core.BENCH), "methods"))
import _ct_adam10 as E
ARMS = {"as is": {}, "cg 30": {"cg": 30}, "no path limit": {"travel": float("inf")}, "path limit 20": {"travel": 20.0}, "no own-row step": {"own": 0.0}, "pay all": {"pay": 1e9},
        "tol 0.05": {"tol": 0.05}, "c 1.25": {"c": 1.25}, "beta1 0": {"beta1": 0.0}, "matrix shape": None}


def job(a):
    name, lam, arm, seed = a
    prob = R.problem(name, lam, 128)
    rec = R.Rec(prob, budget=60, stop_gap=1e-6)
    if arm == "matrix shape":                        # the dense D x D shape although D > 1024 (exact step), when it fits
        if (prob.K - 1) * prob.d > 2600: return None
        feed = E.DenseTable(prob, seed, rec)
    else:
        feed = (E.WideTable if (prob.K - 1) * prob.d > E.D_MAX else E.DenseTable)(prob, seed, rec, {k: v for k, v in ARMS[arm].items() if k in (E.WIDE if (prob.K - 1) * prob.d > E.D_MAX else E.DENSE)})
    err = ""
    try:
        with np.errstate(all="ignore"): E.adam(prob, rec, feed)
    except Exception as e: err = repr(e)[:100]
    rec.finish()
    return {"problem": name, "lam": lam, "arm": arm, "seed": seed, "status": rec.status + err, "seconds": rec.elapsed, "matrix": prob.matrix, "report": feed.report(),
            "points": [[round(p[0], 2), float("%.3g" % p[2]), round(p[3], 2), p[4]] for p in rec.points]}


if __name__ == "__main__":
    R.CAP = float(sys.argv[1]); cells = [x.split(":") for x in sys.argv[2:]]
    T = [(p, l, a, s) for s in (10, 11, 12, 13) for p, l in cells for a in ARMS]
    f = open(os.path.join(R.HERE, "out", f"diag_{os.getpid()}.json"), "a")
    with mp.get_context("fork").Pool(len(os.sched_getaffinity(0))) as pool:
        for r in pool.imap_unordered(job, T):
            if r is None: continue
            f.write(json.dumps(r) + "\n"); f.flush()
            q = r["points"]; at = lambda x: next((p[1] for p in q if p[0] >= x), None)
            print(f"{r['problem']} {r['lam']} {r['arm']:16s} s{r['seed']} {r['status'][:26]:26s} {q[-1][0]:5.1f}p {q[-1][3]}u {r['seconds']:.0f}s gap at 4/8/12/16/20/30/40/60: {[at(x) for x in (4, 8, 12, 16, 20, 30, 40, 60)]} shortened {r['report']['shortened']} theta {r['report']['theta']:.2f} reread {r['report']['reread']:.1f}", flush=True)
