"""python3 work/many.py ARMS.json BUDGET SEEDS dataset...: every arm on every dataset, one line per run set; cost at 1e-6 = passes + matrix passes."""
import os, sys, json, time, math
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench")
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import multiprocessing as mp
import numpy as np
import core, importlib
core.checkpoint_grid = lambda budget: [0.25 + 0.125 * i for i in range(int(8 * budget) - 1)]
arms = json.load(open(sys.argv[1])); budget = float(sys.argv[2]); seeds = [int(x) for x in sys.argv[3].split(",")]; data = sys.argv[4:]
eng = importlib.import_module(os.environ.get("ENGINE", "_hv"))


def cross(pts, tg):
    for a, b in zip(pts, pts[1:]):
        if b[2] <= tg:
            f = (math.log(a[2]) - math.log(tg)) / max(math.log(a[2]) - math.log(max(b[2], 1e-16)), 1e-12)
            return a[0] + a[3] + f * (b[0] + b[3] - a[0] - a[3])
    return math.inf


def work(task):
    ds, lab, seed = task; t0 = time.time()
    try:
        prob = core.load_problem(ds, os.environ.get("LAM", "main")); rec = core.Recorder(prob, budget=budget, stop_gap=1e-9)
        with np.errstate(all="ignore"):
            eng.run_mc(prob, {}, seed, rec, dict(arms[lab], dbg=False))
        rec.finish(); P = rec.points
        tr = " ".join(f"{p[2]:.0e}" for p in P if abs(p[0] - round(p[0])) < 0.06)
        return ds, lab, seed, cross(P, 1e-3), cross(P, 1e-6), cross(P, 1e-9), P[-1][3] / P[-1][0], tr, dict(eng.LAST), time.time() - t0
    except Exception:
        import traceback
        return ds, lab, seed, math.inf, math.inf, math.inf, 0, "ERROR " + traceback.format_exc()[-500:], {}, 0


if __name__ == "__main__":
    tasks = [(d, l, s) for d in data for l in arms for s in seeds]
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        res = pool.map(work, tasks, chunksize=1)
    for d in data:
        print("##", d)
        for l in arms:
            rs = [r for r in res if r[0] == d and r[1] == l]
            f = lambda k: " ".join(f"{r[k]:5.2f}" if r[k] < math.inf else "  -  " for r in rs)
            La = rs[0][8] or {}
            print(f"  {l:<26} 1e-6 {f(4)} | 1e-3 {f(3)} | 1e-9 {f(5)} | mp/p {rs[0][6]:.2f} paid {La.get('paid_per_row', 0):.2f} clip {La.get('clipped', 0)} sec {La.get('secants', 0)} {max(r[9] for r in rs):3.0f}s | {rs[0][7][:90]}", flush=True)
