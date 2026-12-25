"""Gap of ct_adam12 by rows read, with fine checkpoints (development sets, opened data), for note T10, part (c).
Output: out/firstpass_engine.jsonl next to this file, one line per (dataset, ridge, seed): the points [passes, seconds, gap, matrix passes, updates].
Usage: python3 firstpass_engine.py [--workers 8] [--seeds 4]"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# the benchmark code: adam/bench when this file is in adam/dev2/theory12 of the repository, ../adam/bench when it is in the work folder of a copy
BENCH = next(p for p in (os.path.join(os.path.dirname(os.path.dirname(HERE)), "bench"), os.path.join(os.path.dirname(HERE), "adam", "bench")) if os.path.isdir(p))
sys.path.insert(0, BENCH)
sys.path.insert(0, os.path.join(BENCH, "methods"))
import core  # noqa: E402
import ct_adam12  # noqa: E402

DENSE_A = ["mushrooms", "phishing", "codrna", "ijcnn1", "shuttle", "seismic", "sensorless", "connect4", "w8a", "protein"]
GRID = [0.05 * i for i in range(1, 41)] + [2.0 + 0.1 * i for i in range(1, 21)] + [4.0 + 0.25 * i for i in range(1, 33)]


def one(task):
    dataset, lam_name, seed = task
    t0 = time.time()
    prob = core.load_problem(dataset, lam=lam_name)
    rec = core.Recorder(prob, budget=12, stop_gap=1e-6)
    rec._grid = [c * prob.n for c in GRID]
    try:
        ct_adam12.run(prob, {"kappa": 1.0}, seed, rec)
        rec.finish()
        status = rec.status
    except Exception as e:  # the failure is part of the result
        status = "error: %r" % (e,)
    return {"dataset": dataset, "lam": lam_name, "seed": seed, "n": prob.n, "d": prob.d, "K": prob.K, "status": status,
            "points": rec.points, "report": {k: float(v) for k, v in ct_adam12.LAST.items()}, "seconds": time.time() - t0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    names = DENSE_A + ["digits"]
    if a.only:
        names = [x for x in names if x in a.only.split(",")]
    tasks = [(ds, lam, s) for ds in names for lam in (("main",) if ds == "digits" else ("main", "ill")) for s in range(a.seeds)]
    workers = a.workers or len(os.sched_getaffinity(0))
    import multiprocessing as mp
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    dst = os.path.join(HERE, "out", "firstpass_engine.jsonl" if not a.only else "firstpass_engine_" + a.only.replace(",", "-") + ".jsonl")
    with mp.Pool(workers) as pool, open(dst, "w") as fh:
        for r in pool.imap_unordered(one, tasks):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            pts = r["points"]
            def at(c):
                q = [p for p in pts if p[0] >= c - 1e-9]
                return q[0][2] if q else float("nan")
            first = next((p[0] + p[3] for p in pts if p[2] <= 1e-3), None)
            print(r["dataset"], r["lam"], r["seed"], r["status"], "gap at 0.25 0.5 1 2 passes: %.2e %.2e %.2e %.2e" % (at(0.25), at(0.5), at(1.0), at(2.0)),
                  "reads to 1e-3:", first, "%.0f s" % r["seconds"], flush=True)
