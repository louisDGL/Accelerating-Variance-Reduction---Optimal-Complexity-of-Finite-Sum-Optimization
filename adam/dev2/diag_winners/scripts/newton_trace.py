"""Line-search trace of newton_exact (diagnostic): accepted step t per Newton iteration and the gap after each
iteration. (The largest change of a logit along the Newton direction was planned but is not computed.)"""
import sys
sys.path.insert(0, "adam/bench"); sys.path.insert(0, "adam/bench/methods")
import numpy as np, core, newton_exact as NE
ds = sys.argv[1]
prob = core.load_problem(ds)
rec = core.Recorder(prob, budget=100, stop_gap=1e-9)
tr = []
NE.newton_exact_loop(prob, rec, trace=tr)
rec.finish()
ts = [t["alpha"] for t in tr]
print(f"{ds}: {len(tr)} Newton iterations, accepted steps t: " + " ".join(f"{t:.3g}" for t in ts))
print("   gaps at the checkpoints: " + " ".join(f"{p[2]:.2g}" for p in rec.points[1:]))
