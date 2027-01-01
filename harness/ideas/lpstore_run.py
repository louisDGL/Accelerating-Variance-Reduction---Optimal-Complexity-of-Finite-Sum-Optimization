#!/usr/bin/env python3
"""Laplace propagation (LP, Smola, Vishwanathan and Eskin 2003), a published rival, stored on the dev tasks where the study did not run it (more than 300 unknowns, sizes.LAPLACE).
Written on 1 January 2027 (agent lpstore). Nothing of the study is changed: the runs go through adam/recognized/suite.py as they are, in this process only with
  * sizes.laplace_refused -> None (the study refuses LP above 300 unknowns because of its cost; gritl.c itself has no limit),
  * grit.FILES["laplace"] = ("gritl_big.c",): the same method as gritl.c with the K - 1 rank-one corrections of P fused into one sweep (bit-identical iterates: `check`),
  * the limit of time of one run raised to LIMIT seconds (the study's 300 s would cut LP on the largest of these tasks; the seconds of LP are measured apart, by timing.py),
  * records written to adam/results/recognized_lp_big/ (environment variable ADAM_REC_OUT of suite.py), one file per job.
Then `collect` builds harness/opponents_lp_big.json.gz (same format as opponents.json.gz, method "laplace" only) from these records with the study's stats.py, read by judge.py if present.

  python3 -B harness/ideas/lpstore_run.py check NAME[,NAME] LAM SEEDS PASSES      gritl.c against gritl_big.c: iterates at every checkpoint, seconds
  python3 -B harness/ideas/lpstore_run.py run NAME[,NAME] LAM TAG [MINUTES [SEEDS]]  the study's default track of LP (ten seeds 10-19, or SEEDS), records in recognized_lp_big/cc18/_job-lpbig-TAG.jsonl
  python3 -B harness/ideas/lpstore_run.py seconds NAME[,NAME] LAM SEEDS OUT.jsonl [ARMS]  Ramp, LP (gritl.c), LP (gritl_big.c): seconds to 1e-3 and 1e-6, one process
  python3 -B harness/ideas/lpstore_run.py collect                                 harness/opponents_lp_big.json.gz
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
REC = ROOT / "adam" / "recognized"
OUT = ROOT / "adam" / "results" / "recognized_lp_big"
LIMIT = 3600.0
sys.path[:0] = [str(REC), str(ROOT / "adam" / "bench")]


def check(names, lam, seeds, passes):
    import numpy as np
    import problems
    import grit
    for name in names:
        prob = problems.load(name, lam)
        n = prob.n
        grid = [max(1, int(round(n * x))) for x in [0.25 * i for i in range(1, 4 * passes + 1)]]
        print(f"== {name} {lam} n {n} d {prob.d} K {prob.K} D {(prob.K - 1) * prob.d}", flush=True)
        for seed in seeds:
            got = {}
            for form, files in (("laplace", ("gritl.c",)), ("laplace_big", ("gritl_big.c",))):
                grit.FILES[form] = files
                snaps = []
                t0 = time.perf_counter()
                at, clock = grit._second(form, "gritl", prob, seed, grid, lambda t, s, W: snaps.append((t, W.copy())) and 0, None, False)
                got[form] = (snaps, float(clock[-1]), grit.LAST["multiplications"], list(grit.LAST["info"][:2]), time.perf_counter() - t0)
            a, b = got["laplace"], got["laplace_big"]
            same = len(a[0]) == len(b[0]) and all(x[0] == y[0] for x, y in zip(a[0], b[0]))
            diff = max(float(np.max(np.abs(x[1] - y[1]))) for x, y in zip(a[0], b[0]))
            size = max(float(np.max(np.abs(x[1]))) for x in a[0])
            print(f"seed {seed}: checkpoints equal {same} ({len(a[0])}), max |W_gritl - W_big| {diff:.3g} (max |W| {size:.3g}), bit-identical {diff == 0.0}; "
                  f"mults {a[2]:.6g} / {b[2]:.6g}; Newton steps, bad {a[3]} / {b[3]}; loop seconds gritl {a[1]:.3f}, big {b[1]:.3f}, ratio {b[1] / a[1]:.3f}", flush=True)


def seconds(names, lam, seeds, out, keep=None):
    """Seconds to the gaps 1e-3 and 1e-6 of Ramp (grit, default), LP in gritl.c and LP in gritl_big.c, in ONE process, the arms in a random order inside each seed, by grit.timing_entry
    (the compiled entry that timing.py calls for grit: a first run finds the checkpoints, then three timed runs without evaluations, median). One json line per task appended to `out`."""
    import json
    import random
    import numpy as np
    import problems
    import grit
    old = grit.lib(False, "laplace")
    grit.FILES["laplace"] = ("gritl_big.c",)
    del grit._L["laplace", False]
    big = grit.lib(False, "laplace")
    arms = {"ramp": ({}, None), "lp_gritl": ({"engine": "laplace"}, old), "lp_big": ({"engine": "laplace"}, big)}
    arms = {k: v for k, v in arms.items() if keep is None or k in keep}
    targets = (1e-3, 1e-6)
    for name in names:
        prob = problems.load(name, lam)
        res = {a: {f"{g:g}": [] for g in targets} for a in arms}
        rng = random.Random(0)
        for seed in seeds:
            order = list(arms)
            rng.shuffle(order)
            for a in order:
                cfg, L = arms[a]
                if L is not None:
                    grit._L["laplace", False] = L
                pts = grit.timing_entry(prob, cfg, seed, targets, budget=100, seconds=600)
                for g in targets:
                    hit = next(((r, s) for r, s, gap in pts if gap <= g), None)
                    res[a][f"{g:g}"].append(hit)
        line = {"problem": name, "lam": lam, "n": prob.n, "d": prob.d, "K": prob.K, "seeds": list(seeds), "per_seed": res,
                "median_seconds": {a: {g: (float(np.median([h[1] for h in v])) if v and all(v) else None) for g, v in r.items()} for a, r in res.items()}}
        with open(out, "a") as f:
            f.write(json.dumps(line) + "\n")
        print(name, lam, json.dumps(line["median_seconds"]), flush=True)


def run(names, lam, tag, minutes, seeds=None):
    os.environ["ADAM_REC_OUT"] = str(OUT)
    (OUT / "cc18").mkdir(parents=True, exist_ok=True)
    import suite
    import sizes
    sizes.laplace_refused = lambda d, K: None
    mod = suite.load_method("laplace")
    mod.FILES["laplace"] = ("gritl_big.c",)
    mod._L.clear()
    mod.SHA = dict(mod.SHA, **{"gritl_big.c": hashlib.sha256((REC / "gritl_big.c").read_bytes()).hexdigest()[:16], "lpstore_run.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]})
    suite.limit_of = lambda prob: LIMIT
    args = argparse.Namespace(grid="fine", workers=None, minutes=minutes, retry=None, methods_dir=[])
    cells = [(n, lam, "laplace", ("default",), *([list(seeds)] if seeds else [])) for n in names]      # seeds: a cell of some of the ten seeds (suite.py puts them together)
    return suite.run_cells(cells, args, part=f"lpbig-{tag}")


def collect():
    """opponents_lp_big.json.gz: the cost of LP on the tasks of these records, by the rules of collect.py (stats.py of the study)."""
    import gzip
    import json
    import tempfile
    sys.path.insert(0, str(ROOT / "harness"))
    import collect as C
    import stats
    with tempfile.TemporaryDirectory() as t:
        os.symlink(OUT / "cc18", Path(t) / "cc18")
        D = stats.read_results(t)
    out = {"gaps": [f"{g:g}" for g in C.GAPS], "units": list(C.UNITS), "source": "adam/results/recognized_lp_big (harness/ideas/lpstore_run.py, code gritl_big.c)", "tasks": {}}
    for p in D.problems("cc18"):
        T = {}
        for lam in ("main", "ill"):
            c = {}
            for g in C.GAPS:
                if not D.valid(p, lam, g):
                    continue
                f = {u: D.one(p, lam, "laplace:default", g, u) for u in C.UNITS}
                if any(f.values()):
                    c[f"{g:g}"] = [C.short(f[u]["v"]) if f[u] else 0 for u in C.UNITS]
            if c:
                T[lam] = {"cost": {"laplace": c}}
        if T:
            out["tasks"][p] = T
    raw = json.dumps(out, separators=(",", ":"), sort_keys=True).encode()
    dest = ROOT / "harness" / "opponents_lp_big.json.gz"
    with open(dest, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
        z.write(raw)
    for p, T in sorted(out["tasks"].items()):
        print(p, {lam: T[lam]["cost"]["laplace"] for lam in T})
    print(f"{len(out['tasks'])} tasks in {dest.name}")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "check":
        check(sys.argv[2].split(","), sys.argv[3], [int(s) for s in sys.argv[4].split(",")], int(sys.argv[5]))
    elif what == "run":
        sys.exit(1 if run(sys.argv[2].split(","), sys.argv[3], sys.argv[4], float(sys.argv[5]) if len(sys.argv) > 5 else None,
                          [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else None) else 0)
    elif what == "seconds":
        seconds(sys.argv[2].split(","), sys.argv[3], [int(x) for x in sys.argv[4].split(",")], sys.argv[5], sys.argv[6].split(",") if len(sys.argv) > 6 else None)
    elif what == "collect":
        collect()
    else:
        sys.exit(__doc__)
