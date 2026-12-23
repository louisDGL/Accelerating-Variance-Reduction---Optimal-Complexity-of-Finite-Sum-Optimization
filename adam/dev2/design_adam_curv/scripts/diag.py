"""Diagnostic (not a method): gap every `every` updates for one run of the engine. Usage:
bash adam/tools/calc.sh -t 5 python3 work/diag.py dataset '{"lr":0.125, "_damp":0.01}' seed passes every"""
import os, sys, json
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(here, "..", "adam", "bench")))
sys.path.insert(0, os.path.join(sys.path[0], "methods"))
import core, run as R, _curvd as _curv
ds, cfg, seed, passes, every = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
method = sys.argv[6] if len(sys.argv) > 6 else "adam_curvd"
prob = core.load_problem(ds)
mod = R.load_method(method)
class Rec(core.Recorder):
    def after_update(self, W):
        super().after_update(W)
        if self.updates % every == 0 or self.updates in (1, 2, 4, 8, 16, 32):
            g = (self.prob.objective(W) - self.prob.fref) / self.scale
            log.append((self.updates, self.prob.grads / self.prob.n, g, self.prob.matrix))
log = []
rec = Rec(prob, budget=passes, stop_gap=1e-9)
mod.run(prob, cfg, seed, rec); rec.finish()
print(ds, cfg, "seed", seed, rec.status, "n/b", prob.n / prob.b, "K d", prob.K, prob.d, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in _curv.LAST.items()})
print(" ".join(f"{u}:{p:.2f}:{g:.3g}" for u, p, g, m in log))
print("matrix", prob.matrix, "to 1e-6:", core.passes_to(rec.points, 1e-6, passes))
