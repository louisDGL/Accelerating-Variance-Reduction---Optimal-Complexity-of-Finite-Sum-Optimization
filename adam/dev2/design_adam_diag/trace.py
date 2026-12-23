import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench")); sys.path.insert(0, os.path.join(ROOT, "adam", "bench", "methods"))
import core, run as R, _tad
ds = sys.argv[1]; prob = core.load_problem(ds); mod = R.load_method("tad_x")
for cj in sys.argv[2].split(";"):
    cfg = json.loads(cj); cfg["trace"] = True
    r = R.execute(prob, mod, cfg, 0, budget=float(sys.argv[3]) if len(sys.argv) > 3 else 30, stop_gap=1e-7)
    tr = np.array(_tad.LAST["trace"]); upp = prob.n / prob.b
    pts = r["_rec"].points
    print(ds, cj[-60:])
    for p in pts[1:]:
        k = int(round((p[0] - 1) * upp)) if True else 0
        lo, hi = max(0, k - int(upp / 2)), max(1, k)
        seg = tr[lo:hi]
        print(f"   pass {p[0]:5.1f} gap {p[2]:.1e}  lr {seg[-1,1]:.2e}  mean ratio over the last half pass {seg[:,2].mean():.3f}")
