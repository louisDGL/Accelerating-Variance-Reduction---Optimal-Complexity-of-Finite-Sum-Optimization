"""Final ablation of CT-Adam: every arm at the default kappa = 1 on the ten reporting seeds, on the benchmark's own checkpoint grid.
  python3 work/ablation.py LAM OUT_DIR BUDGET dataset...      (environment: CT_ENGINE = the frozen engine)
Writes OUT_DIR/<lam>_<dataset>.json: arm -> list over the seeds of the cost (passes + matrix passes) at 1e-3, 1e-6, 1e-9 (null: not reached)."""
import json, math, os, statistics, sys, time
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench")
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import multiprocessing as mp
import numpy as np
import core
import _ct_abl4 as A

ARMS = {
    "reference": {},
    "V: squared gradients, square root": {"sq": 0.5},
    "V: squared gradients, no square root": {"sq": 1.0},
}
SEEDS = [int(x) for x in os.environ["ABL_SEEDS"].split(",")] if "ABL_SEEDS" in os.environ else list(range(10, 20))


def cost(pts, tg):
    for p in pts:
        if p[2] <= tg:
            return p[0] + p[3]
    return None


def one(task):
    lam, ds, arm, seed, budget = task
    t0 = time.time()
    try:
        prob = core.load_problem(ds, lam)
        rec = core.Recorder(prob, budget=budget, stop_gap=1e-9)
        with np.errstate(all="ignore"):
            A.run_mc(prob, {}, seed, rec, dict(ARMS[arm]))
        rec.finish()
        return ds, arm, seed, [cost(rec.points, t) for t in (1e-3, 1e-6, 1e-9)], time.time() - t0, ""
    except Exception as e:
        return ds, arm, seed, [None] * 3, time.time() - t0, repr(e)[:200]


if __name__ == "__main__":
    lam, out, budget, data = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:]
    os.makedirs(out, exist_ok=True)
    tasks = [(lam, d, a, s, budget) for d in data for a in ARMS for s in SEEDS]
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        res = pool.map(one, tasks, chunksize=1)
    for d in data:
        J = {"dataset": d, "lam": lam, "budget": budget, "engine": A.E.__name__, "seeds": SEEDS, "targets": [1e-3, 1e-6, 1e-9], "arms": {}, "errors": {}}
        for a in ARMS:
            rs = sorted((r for r in res if r[0] == d and r[1] == a), key=lambda r: r[2])
            J["arms"][a] = [r[3] for r in rs]
            if any(r[5] for r in rs):
                J["errors"][a] = [r[5] for r in rs]
        json.dump(J, open(os.path.join(out, f"{lam}_{d}.json"), "w"), indent=0)
        for a in ARMS:
            c = sorted(math.inf if r[1] is None else r[1] for r in J["arms"][a])
            print(f"{d:<14}{lam:<5}{a:<44}{statistics.median(c):8.2f}  reach {sum(x < math.inf for x in c)}", flush=True)
