"""Row statistics of the datasets (free statistic of the harness: prob.feature_stats) and lambda_max of the feature
second-moment matrix by 30 power iterations (diagnostic; charged primitives, not part of a method)."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core
for ds in sys.argv[1].split(","):
    prob = core.load_problem(ds)
    rows, cols = prob.feature_stats()
    v = np.random.default_rng(0).standard_normal(prob.d); v /= np.linalg.norm(v)
    for _ in range(30):
        u = prob.gram_matvec(v) / prob.n
        lam = float(np.linalg.norm(u)); v = u / lam
    qs = np.quantile(rows, [0.5, 0.9, 0.99, 0.999])
    print(f"{ds:<10} n {prob.n} d {prob.d} K {prob.K} | row norm2: mean {rows.mean():.4g} median {qs[0]:.4g} q90 {qs[1]:.4g} q99 {qs[2]:.4g} "
          f"q999 {qs[3]:.4g} max {rows.max():.4g} | tau=max/mean {rows.max()/rows.mean():.4g} m2/m1^2 {np.mean(rows**2)/rows.mean()**2:.3g} | "
          f"lmax(Sigma) {lam:.4g} | col rms min {cols.min():.3g} max {cols.max():.3g}", flush=True)
