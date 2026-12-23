"""psi = 1 - (mean |x|^2)^2 / mean |x|^4 of the datasets given, and the shape the rule picks. Cluster job."""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "adam", "bench"))
import core
for ds in sys.argv[1:]:
    prob = core.load_problem(ds)
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2
    mat = (not prob.sparse) and prob.d <= 4 * prob.b
    shape = ("full" if (prob.K - 1) * prob.d <= 512 else "kron") if mat else "diag"
    print(f"{ds}: n={prob.n} d={prob.d} K={prob.K} sparse={prob.sparse} psi={psi:.4f} p=1-psi/2={1-psi/2:.3f} "
          f"b_imp={round(prob.b*0.5*psi)} shape={shape} mean|x|^2={m1:.4g}", flush=True)
