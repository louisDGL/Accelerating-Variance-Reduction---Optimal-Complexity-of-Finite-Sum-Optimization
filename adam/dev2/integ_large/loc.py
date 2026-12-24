"""python3 work/loc.py ENGINE DATASET SEEDS BUDGET JSON [JSON...]: a few runs one after the other, for local tests of less than two minutes."""
import os, sys, json, time, math, importlib
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "adam", "bench")
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np, core
core.checkpoint_grid = lambda b: [0.25 + 0.125 * i for i in range(int(8 * b) - 1)]
eng = importlib.import_module(sys.argv[1]); p = core.load_problem(sys.argv[2]); seeds = [int(x) for x in sys.argv[3].split(",")]; bud = float(sys.argv[4])
for js in sys.argv[5:]:
    for s in seeds:
        t = time.time(); r = core.Recorder(p, budget=bud, stop_gap=1e-6)
        with np.errstate(all="ignore"): eng.run_mc(p, {}, s, r, json.loads(js))
        r.finish(); q = r.points[-1]
        print(sys.argv[2], js, "seed", s, "cost", round(q[0] + q[3], 2), "gap %.1e" % q[2], "mp", round(q[3], 2), round(time.time() - t, 1), "s |", " ".join("%.0e" % x[2] for x in r.points if abs(x[0] - round(x[0])) < 0.07)[:120], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in eng.LAST.items() if k in ("theta", "queued_per_row", "travel", "paid_per_row", "clipped")}, flush=True)
