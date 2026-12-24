"""python3 work/many2.py ARMS.json BUDGET SEEDS dataset...: every arm on every dataset; one JSON line per run as soon as it ends (nothing is lost when the job is cut).
Seeds outermost, so that a cut job still has complete seeds. cost at 1e-3, 1e-6, 1e-9 = passes + matrix passes, interpolated between checkpoints 1/8 pass apart.
An arm may name its engine with the key "engine" (default: environment ENGINE)."""
import os, sys, json, time, math
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench")
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import multiprocessing as mp
import numpy as np
import core, importlib
core.checkpoint_grid = lambda budget: [0.25 + 0.125 * i for i in range(int(8 * budget) - 1)]
arms = json.load(open(sys.argv[1])); budget = float(sys.argv[2]); seeds = [int(x) for x in sys.argv[3].split(",")]; data = sys.argv[4:]
stop = float(os.environ.get("STOP", "1e-9")); tmax = float(os.environ.get("TMAX", "1e9")); T0 = time.time()


def cross(pts, tg):
    for a, b in zip(pts, pts[1:]):
        if b[2] <= tg:
            f = (math.log(a[2]) - math.log(tg)) / max(math.log(a[2]) - math.log(max(b[2], 1e-16)), 1e-12)
            return round(a[0] + a[3] + f * (b[0] + b[3] - a[0] - a[3]), 3)
    return None


def work(task):
    ds, lab, seed = task; t0 = time.time()
    if time.time() - T0 > tmax: return None
    arm = dict(arms[lab]); eng = importlib.import_module(arm.pop("engine", os.environ.get("ENGINE", "_il")))
    try:
        prob = core.load_problem(ds, os.environ.get("LAM", "main")); rec = core.Recorder(prob, budget=budget, stop_gap=stop)
        with np.errstate(all="ignore"): eng.run_mc(prob, {}, seed, rec, arm)
        rec.finish(); P = rec.points; q = lambda p: min(P, key=lambda x: abs(x[0] - p))[2]
        out = {"ds": ds, "arm": lab, "seed": seed, "c3": cross(P, 1e-3), "c6": cross(P, 1e-6), "c9": cross(P, 1e-9), "g1": float("%.1e" % q(1)), "g2": float("%.1e" % q(2)), "end": float("%.1e" % P[-1][2]), "mp": round(P[-1][3] / P[-1][0], 3), "s": round(time.time() - t0, 1)}
        out["last"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in getattr(eng, "LAST", {}).items() if isinstance(v, (int, float))}
    except Exception:
        import traceback
        out = {"ds": ds, "arm": lab, "seed": seed, "error": traceback.format_exc()[-600:], "c3": None, "c6": None, "c9": None, "g1": 1, "g2": 1, "mp": 0, "s": 0}
    return out


if __name__ == "__main__":
    tasks = [(d, l, s) for s in seeds for d in data for l in arms]
    with mp.Pool(len(os.sched_getaffinity(0))) as pool:
        for r in pool.imap_unordered(work, tasks, chunksize=1):
            if r: print(json.dumps(r), flush=True)
    print("# done", round(time.time() - T0), "s")
