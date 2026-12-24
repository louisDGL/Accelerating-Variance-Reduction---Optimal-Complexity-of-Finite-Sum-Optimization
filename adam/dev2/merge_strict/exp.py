"""Quick development runs (design seeds below 10). One job = (dataset, method file, cfg, seed); a pool of
len(os.sched_getaffinity(0)) workers. Usage, from the root of the private copy, inside a cluster job:
    python3 work/exp.py work/<list>.json
<list>.json: [{"d": dataset, "m": method file name, "cfg": {...}, "seeds": [0, 1], "budget": 100, "tag": "..."}, ...]
Prints one line per job: passes + matrix passes at the first checkpoint with gap <= 1e-6 (or the final gap), seconds."""
import importlib
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "adam", "bench"), os.path.join(ROOT, "adam", "bench", "methods")):
    sys.path.insert(0, p)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import core  # noqa: E402

_P = {}


def one(job):
    d, mname, cfg, seed, budget, tag, lam = job[:7]
    key = (d, lam)
    if key not in _P:
        _P[key] = core.load_problem(d, lam=lam)
    prob = _P[key]
    mod = importlib.import_module(mname)
    stop = job[7] if len(job) > 7 else 1e-6
    rec = core.Recorder(prob, budget=budget, stop_gap=stop)
    try:
        c = mod.SPEC["default"](prob) if cfg == "default" else cfg
        mod.run(prob, c, seed, rec)
    except Exception as e:  # noqa
        return (d, mname, tag, cfg, seed, "error " + repr(e)[:200])
    rec.finish()
    hit = next((p for p in rec.points if p[2] <= stop), None)   # first checkpoint at or below the stop gap
    if hit:
        s = "%.2f (%.1f+%.2f) %.1fs" % (hit[0] + hit[3], hit[0], hit[3], hit[1])
    else:
        best = min(p[2] for p in rec.points)
        s = "no(final %.1e, best %.1e, %.0fp+%.1fm) %.1fs" % (rec.points[-1][2], best, rec.points[-1][0], rec.points[-1][3], rec.elapsed)
    return (d, mname, tag, cfg, seed, s)


if __name__ == "__main__":
    jobs = []
    for j in json.load(open(sys.argv[1])):
        for seed in j.get("seeds", [0, 1]):
            jobs.append((j["d"], j["m"], j["cfg"], seed, j.get("budget", 100), j.get("tag", ""), j.get("lam", "main"), j.get("stop", 1e-6)))
    # heavy datasets first so that the pool balances
    nw = len(os.sched_getaffinity(0))
    print(f"# {len(jobs)} runs, {nw} workers", flush=True)
    with Pool(nw) as pool:
        res = pool.map(one, jobs, chunksize=1)
    last = None
    for r in sorted(res, key=lambda r: (r[0], r[2], r[1], json.dumps(r[3], sort_keys=True), r[4])):
        head = (r[0], r[1], r[2], json.dumps(r[3], sort_keys=True))
        if head != last:
            print("%-10s %-16s %-10s %s" % (r[0], r[1], r[2], json.dumps(r[3], sort_keys=True)))
            last = head
        print("      seed %d: %s" % (r[4], r[5]))
