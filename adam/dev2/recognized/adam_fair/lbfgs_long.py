"""L-BFGS (deterministic) with a budget of 1000 passes on the datasets where it misses 1e-6 in 100: passes needed; seconds = passes x seconds per pass of table 2."""
import json, sys
sys.path.insert(0, "adam/bench"); sys.path.insert(0, "adam/tools")
import core, run
T = json.load(open("work/timing_b128.json"))["cells"]
for d in sys.argv[1:]:
    p = core.load_problem(d, "main", "scaled"); p.b = 128
    pts = run.execute(p, run.load_method("lbfgs"), {}, 10, budget=1000, stop_gap=1e-6)["_rec"].points
    k = core.passes_to(pts, 1e-6, 1000); s = T[d]["lbfgs"]["seconds_per_pass"]
    print(d, "L-BFGS passes to 1e-6:", k, "last gap %.1e" % pts[-1][2], "estimated seconds on the machine of table 2:", k and round(k * s, 2), "ct:", round(T[d]["ct_adam10"]["1e-06"]["median"], 2), flush=True)
