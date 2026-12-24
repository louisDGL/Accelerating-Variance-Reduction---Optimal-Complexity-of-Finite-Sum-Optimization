"""How much of a moment is the gated first moment of acc_ms_gate? (auditor, 24 Dec 2026)

Wraps AccelLaw.wants_restart of the engine _acc_ms_gate.py (the arithmetic is untouched) and records, for a run at the
selected configuration, the AGE of the first moment at every update (number of updates it has accumulated since the
last reset, this one included). A moment of age k weighs its content by 1 - 0.9^k (no bias correction after the
first reset): 0.1 at age 1, 0.65 at age 10. Prints the resets per update, the share of updates by age, and the mean
of 1 - 0.9^k = the factor by which the resets shorten a step of size lr along a constant gradient.

  python3 adam/tools/cluster.py run -c 4 -t 9 -n audit_new-q -- python3 <this file>
          --plan '{"w8a": 0.1297}' [--seeds 10,11] [--stop-gap 1e-6]
"""
import argparse
import json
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
import _acc_ms_gate as eng  # noqa: E402

AGES = []
_orig = eng.AccelLaw.wants_restart


def wrapped(self, g, g_sag):
    out = _orig(self, g, g_sag)
    AGES.append(1 if (out or not AGES) else AGES[-1] + 1)
    return out


eng.AccelLaw.wants_restart = wrapped


def one(job):
    ds, lr, seed, stop = job
    prob = core.load_problem(ds, "main", "scaled")
    prob.b = 128
    AGES.clear()
    mod = harness.load_method("acc_ms_gate")
    eng.AccelLaw.wants_restart = wrapped
    r = harness.execute(prob, mod, {"lr": lr}, seed, stop_gap=stop)
    a = np.array(AGES)
    h = next(((p[0], p[3]) for p in r["points"] if float(p[2]) <= 1e-6), None)
    if not len(a):
        return f"{ds} seed {seed}: the wrapped law was not called"
    f = lambda m: round(float(np.mean(m)), 3)
    half = len(a) // 2
    return (f"{ds:11s} lr {lr:.4g} seed {seed}: {len(a)} updates after the burn-in, resets/update "
            f"{f(a == 1)} (second half {f(a[half:] == 1)}), age 1: {f(a == 1)}, 2-5: {f((a > 1) & (a <= 5))}, 6-10: "
            f"{f((a > 5) & (a <= 10))}, > 10: {f(a > 10)}; median age {int(np.median(a))}, largest {a.max()}; mean of "
            f"1 - 0.9^age {f(1 - 0.9 ** a)}; engine count of resets {eng.LAST.get('restarts')}; hit {h}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--seeds", default="10,11")
    ap.add_argument("--stop-gap", type=float, default=1e-6)
    a = ap.parse_args()
    jobs = [(d, l, int(s), a.stop_gap) for d, l in json.loads(a.plan).items() for s in a.seeds.split(",")]
    with Pool(min(len(jobs), len(os.sched_getaffinity(0)))) as pool:
        for line in pool.imap(one, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
