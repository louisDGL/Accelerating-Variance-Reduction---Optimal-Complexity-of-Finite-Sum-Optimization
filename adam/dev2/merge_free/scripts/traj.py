"""Gap trajectory of one run: python3 work/traj.py dataset method seed cfg-json [passes]"""
import json
import sys

sys.path.insert(0, "adam/bench")
import core  # noqa: E402
import run as R  # noqa: E402

ds, method, seed, cfg = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.loads(sys.argv[4])
budget = float(sys.argv[5]) if len(sys.argv) > 5 else core.BUDGET
prob = core.load_problem(ds, "main", "scaled")
prob.b = 128
r = R.execute(prob, R.load_method(method), cfg, seed, budget=budget, stop_gap=1e-9)
print(ds, method, seed, cfg, r["status"])
print(" ".join(f"{p[0]:.3g}+{p[3]:.2g}:{p[2]:.1e}" for p in r["_rec"].points))
