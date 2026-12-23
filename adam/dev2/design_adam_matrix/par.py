"""Quick development runs in a worker pool (one process per run; inside a cluster job).
  python3 work/par.py ENGINE SEEDS 'DATASET BUDGET JSON' ['DATASET BUDGET JSON' ...]
Prints per task: dataset, cfg, seed, passes+matrix passes at the first checkpoint with gap <= 1e-6 (or "no" and
the final gap, with the smallest gap seen), loop seconds."""
import importlib
import json
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "adam", "bench"), os.path.join(ROOT, "adam", "bench", "methods")):
    sys.path.insert(0, p)
import core  # noqa: E402


def one(task):
    engine, ds, budget, js, seed = task
    eng = importlib.import_module(engine)
    prob = core.load_problem(ds)
    rec = core.Recorder(prob, budget=budget, stop_gap=1e-6)
    try:
        eng.RUN(prob, json.loads(js), seed, rec)
    except Exception as e:  # noqa
        return f"{ds} {js} seed {seed}: error {e!r}"
    rec.finish()
    hit = next((p for p in rec.points if p[2] <= 1e-6), None)
    if hit:
        res = "%.2f = %.1f+%.2f" % (hit[0] + hit[3], hit[0], hit[3])
    else:
        res = "no (final %.1e, min %.1e, passes %.1f, matrix %.2f)" % (
            rec.points[-1][2], min(p[2] for p in rec.points), rec.points[-1][0], rec.points[-1][3])
    return f"{ds} {js} seed {seed}: {res}  {rec.elapsed:.1f}s"


if __name__ == "__main__":
    engine, seeds = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
    tasks = []
    for a in sys.argv[3:]:
        ds, budget, js = a.split(" ", 2)
        tasks += [(engine, ds, float(budget), js, s) for s in seeds]
    with mp.Pool(min(len(tasks), len(os.sched_getaffinity(0)))) as pool:
        for line in pool.imap(one, tasks):
            print(line, flush=True)
