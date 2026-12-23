"""Development emulation (lineage base_published) of the registered one-hyperparameter tuning of README Section 4
(coarse ratio-4 scan of 8 values around the declared centre, extension of 4 values once if the best is at an edge,
16 refined values at ratio 2^(1/4), tuning seeds 0 and 1 with the stall rule, then the ten reporting seeds 10 to 19)
with ONE change: configurations are scored by the mean over the two tuning seeds of passes + matrix passes to 1e-6
(the figure of A5.3) instead of passes alone. Not the registered procedure: a development figure that says what the
selection on the counted figure would give. Usage: python3 work/tune_sum.py --method M --datasets a,b"""
import argparse, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adam", "bench"))
import numpy as np
import core, run  # noqa: E402

PROBS = {}


def prob_of(ds):
    if ds not in PROBS:
        p = core.load_problem(ds, "main", "scaled")
        p.b = 128
        PROBS[ds] = p
    return PROBS[ds]


def one(job):
    ds, meth, key, val, seed, tuning = job
    prob = prob_of(ds)
    prob.grads, prob.matrix = 0, 0.0
    mod = run.load_method(meth)
    r = run.execute(prob, mod, {key: val}, seed, budget=100, stop_gap=1e-6, stall=tuning)
    hit = next((p for p in r["points"] if p[2] <= 1e-6), None)
    return (ds, val, seed, None if hit is None else hit[0] + hit[3], None if hit is None else hit[0],
            None if hit is None else hit[3], r["points"][-1][2])


def score(res, ds, val):
    s = [x for x in res if x[0] == ds and x[1] == val]
    if len(s) == 2 and all(x[3] is not None for x in s):
        return (0, float(np.mean([x[3] for x in s])))
    return (1, float(np.median([x[6] if np.isfinite(x[6]) else 1e300 for x in s])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method"); ap.add_argument("--datasets"); ap.add_argument("--key", default="c")
    ap.add_argument("--center", type=float, default=40.0)
    a = ap.parse_args()
    dss = a.datasets.split(",")
    pool = Pool(len(os.sched_getaffinity(0)))
    res = []
    coarse = {ds: [a.center * 4.0 ** (k - 3.5) for k in range(8)] for ds in dss}
    jobs = [(ds, a.method, a.key, v, s, True) for ds in dss for v in coarse[ds] for s in (0, 1)]
    res += pool.map(one, jobs)
    best = {ds: min(coarse[ds], key=lambda v: score(res, ds, v)) for ds in dss}
    ext = {}
    for ds in dss:
        e = []
        if best[ds] == coarse[ds][0]:
            e = [coarse[ds][0] / 4.0 ** (k + 1) for k in range(4)]
        elif best[ds] == coarse[ds][-1]:
            e = [coarse[ds][-1] * 4.0 ** (k + 1) for k in range(4)]
        ext[ds] = e
    jobs = [(ds, a.method, a.key, v, s, True) for ds in dss for v in ext[ds] for s in (0, 1)]
    res += pool.map(one, jobs) if jobs else []
    for ds in dss:
        best[ds] = min(coarse[ds] + ext[ds], key=lambda v: score(res, ds, v))
    fine = {ds: [best[ds] * 4.0 ** ((j + 0.5) / 8) for j in range(-8, 8)] for ds in dss}
    jobs = [(ds, a.method, a.key, v, s, True) for ds in dss for v in fine[ds] for s in (0, 1)]
    res += pool.map(one, jobs)
    sel = {ds: min(coarse[ds] + ext[ds] + fine[ds], key=lambda v: score(res, ds, v)) for ds in dss}
    jobs = [(ds, a.method, a.key, sel[ds], s, False) for ds in dss for s in range(10, 20)]
    rep = pool.map(one, jobs)
    for ds in dss:
        r = [x for x in rep if x[0] == ds]
        sums = [x[3] if x[3] is not None else float("inf") for x in r]
        k = sum(1 for x in r if x[3] is not None)
        med = float(np.median(sums))
        print(json.dumps({"ds": ds, "method": a.method, "selected": sel[ds], "tuning_score": score(res, ds, sel[ds]),
                          "configs": len(coarse[ds]) + len(ext[ds]) + len(fine[ds]), "reach": k,
                          "median_sum": med if k >= 6 else None,
                          "median_passes": float(np.median([x[4] for x in r if x[4] is not None])) if k else None,
                          "median_matrix": float(np.median([x[5] for x in r if x[5] is not None])) if k else None,
                          "sums": sums}), flush=True)
