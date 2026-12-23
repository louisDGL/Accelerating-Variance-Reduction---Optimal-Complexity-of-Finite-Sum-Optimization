"""Diagnostic of SketchySAGA (development, private copy): the published loop (adam/bench/methods/sketchysaga_ssn.py,
unchanged, imported) with three ablations of its preconditioner, and the log of lambda_P and of the step per refresh.
Usage: python3 work/sketchy_diag.py DATASET VARIANT STEP_SCALE RHO SEED [PASSES]
VARIANT: ssn (published), ssn_lamfull (lambda_P on all n rows), ssn_Pfull (preconditioner on all n rows),
         ssn_both (both on all n rows), nys (published Nystrom)."""
import sys
sys.path.insert(0, "adam/bench"); sys.path.insert(0, "adam/bench/methods")
import numpy as np
import core
import sketchysaga_ssn as ssn
import sketchysaga_nys as nys

ds, variant, scale, rho, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
passes = float(sys.argv[6]) if len(sys.argv) > 6 else 100

class Full(ssn.SubsampledNewton):
    full_P = full_lam = False
    def update(self, W, S):
        return super().update(W, np.arange(self.prob.n) if self.full_P else S)
    def smoothness(self, W, S):
        return super().smoothness(W, np.arange(self.prob.n) if self.full_lam else S)

def make(prob, rho_, rng):
    if variant == "nys":
        return nys.NystromSSN(prob, rho_, rng)
    o = Full(prob, rho_, rng)
    o.full_P = variant in ("ssn_Pfull", "ssn_both")
    o.full_lam = variant in ("ssn_lamfull", "ssn_both")
    return o

prob = core.load_problem(ds)
prob.b = 128
rec = core.Recorder(prob, budget=passes, stop_gap=1e-9)
with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
    try:
        W, log = ssn.sketchy_saga(prob, {"step_scale": scale, "rho": rho}, seed, rec, make, order="rr")
    except Exception as e:
        log = []; print("error", e)
rec.finish()
lp = np.array([l[1] for l in log]); et = np.array([l[2] for l in log])
print(f"{ds} {variant} scale={scale} rho={rho} seed={seed}: status {rec.status}, passes {rec.passes():.1f}, matrix {prob.matrix:.3g}")
if len(lp):
    q = np.quantile(lp, [0, 0.1, 0.5, 0.9, 1])
    print(f"  lambda_P over {len(lp)} refreshes: min {q[0]:.4g} q10 {q[1]:.4g} median {q[2]:.4g} q90 {q[3]:.4g} max {q[4]:.4g}; eta median {np.median(et):.4g}, max/min {et.max()/et.min():.3g}")
    print("  first refreshes (passes, lambda_P, eta):", "; ".join(f"{a:.1f} {b:.3g} {c:.3g}" for a, b, c in log[:6]))
pts = rec.points
sel = [p for p in pts if round(p[0], 1) in (2, 4, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100) or p is pts[-1]]
print("  gap:", "; ".join(f"{p[0]:.0f}p {p[2]:.3g}" for p in sel))
for t in (1e-3, 1e-6, 1e-9):
    print(f"  passes to {t:g}: {core.passes_to(pts, t, passes)}", end="")
print()
