import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core
for ds in sys.argv[1:]:
    prob = core.load_problem(ds)
    rows, cols = prob.feature_stats()
    r = rows / rows.mean()
    R0 = prob.full_residuals(np.zeros((prob.K, prob.d)))
    cls = np.bincount(prob._y, minlength=prob.K) / prob.n if False else None
    print(f"{ds:10s} n={prob.n} d={prob.d} K={prob.K} sparse={prob.sparse}  row-norm^2/mean: cv2={r.var():.3g} q99={np.quantile(r,0.99):.3g} max={r.max():.3g}  mean row norm^2={rows.mean():.4g}  col rms min/max={cols.min():.3g}/{cols.max():.3g}")
