"""Anatomy of the tail (diagnosis (a)): from the stored stage A cells (scaled, main, b = 128, ten reporting seeds),
the median over the seeds of the passes at which the relative gap first reaches 1e-1 ... 1e-9, the passes per decade
in the tail, and for the cooled methods the cooldown floor ln(10) / (2 ln(1/q)) passes per decade (a heuristic, not
a bound: a sign-like step whose length per coordinate is about lr_0 q^passes keeps the iterate at a distance of order
lr_t once it is near the solution, so the gap then falls at best like q^(2 passes)).
Usage: python3 anatomy.py <repository root> [datasets]"""
import json
import math
import os
import sys

import numpy as np

ROOT = sys.argv[1]
DS = (sys.argv[2].split(",") if len(sys.argv) > 2 else
      ["protein", "w8a", "sensorless", "shuttle", "seismic", "phishing", "codrna", "ijcnn1", "connect4", "mushrooms",
       "mnist", "rcv1", "realsim"])
TARGET = {"mushrooms": "saga_muon", "phishing": "sketchysaga_ssn", "codrna": "sketchysaga_nys", "shuttle": "nus_saga",
          "ijcnn1": "sketchysaga_ssn", "protein": "cov_saga", "w8a": "table_adam", "seismic": "sketchysaga_ssn",
          "connect4": "cov_saga", "sensorless": None, "rcv1": "sketchysaga_nys", "realsim": "sketchysaga_nys",
          "mnist": "sketchysaga_ssn"}
DEC = [10.0 ** -k for k in range(1, 10)]


def first_pass(points, t):
    for p in points:                         # [passes, seconds, gap, matrix, updates]
        if p[2] is not None and p[2] <= t:
            return p[0] + p[3]
    return math.inf


def med(xs, need=6):
    xs = sorted(xs)
    if sum(np.isfinite(xs)) < need:
        return math.inf
    return float(np.median(xs))


def row(ds, m):
    f = os.path.join(ROOT, "adam/results/bench/scaled/main", ds, m + ".json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    t = d["tuned"]
    runs = t["runs"]
    out = {"cfg": t["selected"], "edge": t.get("selected_at_edge_of_tried_values"),
           "ext": t.get("extension_configurations"), "ncfg": t.get("configurations")}
    out["p"] = [med([first_pass(r["points"], x) for r in runs]) for x in DEC]
    out["final"] = float(np.median([r["final_gap_full"] for r in runs]))
    return out


def fmt(x):
    return "  -  " if not np.isfinite(x) else f"{x:5.1f}"


for ds in DS:
    print(f"== {ds}")
    meths = ["table_adam", "table_adam_white", "saga", "saga_muon", "cov_saga", "sketchysaga_ssn", "sketchysaga_nys",
             "nus_saga", "cov32_nus_m2", "wcs_polar_strat", "lbfgs", "newton_cg_sub"]
    print("  method             " + " ".join(f"{x:5.0e}" for x in DEC) + "  ppd(1e-3..1e-6) ppd(cool) final_gap cfg")
    for m in meths:
        r = row(ds, m)
        if r is None:
            continue
        p = r["p"]
        ppd = (p[5] - p[2]) / 3 if np.isfinite(p[5]) and np.isfinite(p[2]) else math.inf
        q = r["cfg"].get("q") if isinstance(r["cfg"], dict) else None
        cool = math.log(10) / (2 * math.log(1 / q)) if q and q < 1 else math.inf
        tag = " <- target" if m == TARGET.get(ds) else ""
        print(f"  {m:18s} " + " ".join(fmt(x) for x in p) + f"   {fmt(ppd)}          {fmt(cool)}   {r['final']:8.1e} "
              f"{json.dumps(r['cfg'])} edge={r['edge']} ext={r['ext']}{tag}")
