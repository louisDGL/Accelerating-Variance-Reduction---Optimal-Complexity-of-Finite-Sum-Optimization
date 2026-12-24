"""Quick experiments of the lineage merge_simple: a list of runs spread over the cores of the job (adapted from
work/exp.py of the lineage cheapcurv). Kind of every figure printed: ONE RUN each, on a seed below 10, stopped at the
relative gap 1e-6. Usage (root of the private copy, inside a cluster job):
    python3 work/exp.py <spec.json> [budget passes]
spec.json: {"runs": [[dataset, seed, {cfg}, label, method], ...]}
Prints one line per run, then per (dataset, label) the best lr (both seeds reach; smallest mean of the sums)."""
import os, sys, json, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
here = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(here, "..", "adam", "bench"))
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import multiprocessing as mp
import core, run as R

spec = json.load(open(sys.argv[1]))
budget = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
PROBS = {}


def work(task):
    ds, seed, cfg, label, meth = task
    if ds not in PROBS:
        PROBS[ds] = core.load_problem(ds)
    prob = PROBS[ds]
    mod = R.load_method(meth)
    t0 = time.time()
    try:
        r = R.execute(prob, mod, dict(cfg), seed, budget=budget, stop_gap=1e-6)
    except Exception as e:                                   # a bug: reported, not hidden
        return (ds, label, cfg.get("lr"), seed, None, None, None, f"ERROR {type(e).__name__}: {e}", time.time() - t0)
    hit = [p for p in r["points"] if p[2] <= 1e-6]
    last = r["points"][-1]
    if hit:
        h = hit[0]
        return (ds, label, cfg.get("lr"), seed, h[0], h[3], h[1], r["status"], time.time() - t0)
    return (ds, label, cfg.get("lr"), seed, None, last[3], last[1],
            r["status"] + f" (last: {last[0]} passes, gap {last[2]:.2e})", time.time() - t0)


if __name__ == "__main__":
    ncore = len(os.sched_getaffinity(0))
    runs = sorted(spec["runs"], key=lambda t: t[0])
    res = []
    with mp.Pool(ncore, maxtasksperchild=8) as pool:
        for out in pool.imap_unordered(work, runs, chunksize=1):
            res.append(out)
    res.sort(key=lambda o: (o[0], o[1], o[2] or 0, o[3]))
    print(f"{'dataset':<11}{'label':<34}{'lr':>9}{'seed':>5} {'passes':>7} {'matrix':>7} {'SUM':>7} {'loop s':>7}")
    best = {}
    for ds, label, lr, seed, p, m, s, status, wall in res:
        if p is None:
            print(f"{ds:<11}{label:<34}{lr:>9.4g}{seed:>5} {'-':>7} {m if m is not None else '-':>7} {'-':>7} "
                  f"{s if s is not None else '-':>7} | {status}")
        else:
            print(f"{ds:<11}{label:<34}{lr:>9.4g}{seed:>5} {p:>7.2f} {m:>7.3f} {p + m:>7.2f} {s:>7.2f}")
        best.setdefault((ds, label), {}).setdefault(lr, []).append((None if p is None else p + m, s))
    print("\nBEST per (dataset, label): lr with the smallest mean SUM among those where every seed reaches")
    for (ds, label), by in sorted(best.items()):
        ok = {lr: v for lr, v in by.items() if all(x[0] is not None for x in v)}
        if not ok:
            print(f"BEST {ds:<11}{label:<34} no lr reaches on every seed ({len(by)} values tried)")
            continue
        lr = min(ok, key=lambda k: sum(x[0] for x in ok[k]) / len(ok[k]))
        sums = " / ".join(f"{x[0]:.1f}" for x in ok[lr])
        secs = " / ".join(f"{x[1]:.1f}" for x in ok[lr])
        edge = " (edge of the grid)" if lr in (min(by), max(by)) else ""
        print(f"BEST {ds:<11}{label:<34} {sums}  at lr {lr:.4g}{edge}; loop s {secs}; reaching lrs {len(ok)}/{len(by)}")
