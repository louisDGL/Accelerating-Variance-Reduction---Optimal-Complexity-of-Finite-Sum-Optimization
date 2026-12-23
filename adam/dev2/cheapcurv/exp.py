"""Quick experiments of the lineage cheapcurv: a list of runs (dataset, seed, cfg, label) spread over the cores of
the job. Kind of every figure printed: ONE RUN each, on a seed below 10, stopped at the relative gap 1e-6.
Usage (root of the private copy, inside a cluster job): python3 work/exp.py <spec.json> [budget passes]
spec.json: {"method": "cc_curv_dev", "runs": [[dataset, seed, {cfg}, label], ...]}"""
import os, sys, json, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
here = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(here, "..", "adam", "bench"))
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import multiprocessing as mp
import core, run as R

spec = json.load(open(sys.argv[1]))
budget = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0
PROBS = {}


def work(task):
    ds, seed, cfg, label = task[:4]
    meth = task[4] if len(task) > 4 else spec["method"]
    if ds not in PROBS:
        PROBS[ds] = core.load_problem(ds)
    prob = PROBS[ds]
    mod = R.load_method(meth)
    t0 = time.time()
    try:
        r = R.execute(prob, mod, dict(cfg), seed, budget=budget, stop_gap=1e-6)
    except Exception as e:                                   # a bug: reported, not hidden
        return (ds, label, seed, None, None, None, f"ERROR {type(e).__name__}: {e}", {}, time.time() - t0)
    hit = [p for p in r["points"] if p[2] <= 1e-6]
    eng = getattr(mod, "_cc_curv", None)
    dg = dict(eng.LAST) if eng is not None else {}
    last = r["points"][-1]
    if hit:
        h = hit[0]
        return (ds, label, seed, h[0], h[3], h[1], r["status"], dg, time.time() - t0)
    return (ds, label, seed, None, last[3], last[1], r["status"] + f" (last: {last[0]} passes, gap {last[2]:.2e})", dg, time.time() - t0)


if __name__ == "__main__":
    ncore = len(os.sched_getaffinity(0))
    runs = sorted(spec["runs"], key=lambda t: t[0])
    res = []
    with mp.Pool(ncore, maxtasksperchild=4) as pool:
        for out in pool.imap_unordered(work, runs, chunksize=1):
            res.append(out)
    res.sort(key=lambda o: (o[0], o[1], o[2]))
    print(f"{'dataset':<11}{'label':<44}{'seed':>4} {'passes':>7} {'matrix':>7} {'SUM':>7} {'loop s':>7}  refreshes/skipped/items/rows/last-refresh")
    for ds, label, seed, p, m, s, status, dg, wall in res:
        extra = f"{dg.get('refreshes')}/{dg.get('skipped')}/{dg.get('items')}/{dg.get('rows')}/{dg.get('last_refresh_passes', 0):.1f} shape={dg.get('shape')} p={dg.get('exponent', 0):.2f}" if dg else ""
        if p is None:
            print(f"{ds:<11}{label:<44}{seed:>4} {'-':>7} {m if m is not None else '-':>7} {'-':>7} {s if s is not None else '-':>7}  {extra} | {status}")
        else:
            print(f"{ds:<11}{label:<44}{seed:>4} {p:>7.2f} {m:>7.3f} {p + m:>7.2f} {s:>7.2f}  {extra}")
