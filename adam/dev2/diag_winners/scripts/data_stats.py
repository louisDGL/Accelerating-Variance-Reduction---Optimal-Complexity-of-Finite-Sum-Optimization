"""Cheap statistics of the scaled-track data (diagnostic only): row squared norms and covariance spectrum."""
import sys
sys.path.insert(0, "adam/bench")
import numpy as np, core
for ds in sys.argv[1:]:
    prob = core.load_problem(ds)
    rows, cols = prob.feature_stats()
    m = rows.mean()
    q = np.quantile(rows, [0.5, 0.9, 0.99, 0.999])
    s = f"{ds:10s} n={prob.n:6d} d={prob.d:5d} K={prob.K:2d} lam*n={prob.lam*prob.n:.3g}  mean|x|^2={m:9.4g}  max/mean={rows.max()/m:9.4g}  q50/mean={q[0]/m:.3g} q99/mean={q[2]/m:.3g} q999/mean={q[3]/m:.3g}"
    if not prob.sparse:
        Sig = prob._X.T @ prob._X / prob.n
        ev = np.linalg.eigvalsh(Sig)
        s += f"  eig(Sigma): max={ev[-1]:.4g} mean={ev.mean():.4g} min={max(ev[0],0):.3g} max/mean={ev[-1]/ev.mean():.3g}  #eig>1e-8max={int((ev>1e-8*ev[-1]).sum())}"
    # class balance
    cnt = np.bincount(prob._y, minlength=prob.K) / prob.n
    s += f"  class shares min={cnt.min():.3g} max={cnt.max():.3g}"
    print(s, flush=True)
