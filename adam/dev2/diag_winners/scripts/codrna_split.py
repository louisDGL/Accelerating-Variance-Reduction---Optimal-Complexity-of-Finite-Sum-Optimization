"""Split of the passes of SketchySAGA on codrna (selected configurations of the stored cells, seed 10): gradients
charged by the preconditioner (Hessian batches, sketches, eigenvalue products) against the SAGA updates."""
import sys
sys.path.insert(0, "adam/bench"); sys.path.insert(0, "adam/bench/methods")
import numpy as np, core
import sketchysaga_ssn as ssn, sketchysaga_nys as nys
for name, cls, cfg in (("ssn", ssn.SubsampledNewton, {"step_scale": 2.5936791093020193, "rho": 0.0063496042078728}),
                       ("nys", nys.NystromSSN, {"step_scale": 2.5936791093020193, "rho": 0.016})):
    prob = core.load_problem("codrna"); prob.b = 128
    acc = {"g": 0.0, "refresh": 0}
    class Wrap(cls):
        def update(self, W, S):
            g0 = prob.grads; r = super().update(W, S); acc["g"] += prob.grads - g0; acc["refresh"] += 1; return r
        def smoothness(self, W, S):
            g0 = prob.grads; r = super().smoothness(W, S); acc["g"] += prob.grads - g0; return r
    rec = core.Recorder(prob, budget=100, stop_gap=1e-6)
    W, log = ssn.sketchy_saga(prob, cfg, 10, rec, lambda p, rho, rng: Wrap(p, rho, rng), order="rr")
    rec.finish()
    hit = core.passes_to(rec.points, 1e-6, 100)
    print(f"codrna {name}: 1e-6 at {hit} passes (seed 10); refreshes {acc['refresh']}, preconditioner gradients "
          f"{acc['g']/prob.n:.3f} pass, matrix passes {prob.matrix:.4f}, SAGA updates {rec.updates} "
          f"({rec.updates*prob.b/prob.n:.2f} passes of batches); lambda_P per refresh: "
          + ", ".join(f"{l[1]:.3g}" for l in log) + "; step: " + ", ".join(f"{l[2]:.3g}" for l in log))
