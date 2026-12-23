import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, "adam/bench")
import core
for ds in sys.argv[1:]:
    prob = core.load_problem(ds, need_ref=False)
    r2, col = prob.feature_stats()
    m1, m2 = r2.mean(), (r2 ** 2).mean()
    print(f"{ds:<11} n={prob.n} d={prob.d} K={prob.K} n/b={prob.n/128:.0f} (K-1)d={(prob.K-1)*prob.d} mean|x|^2={m1:.3g} max/mean={r2.max()/m1:.1f} "
          f"CV^2={m2/m1**2-1:.3g} 1-1/(1+CV^2)={1-m1**2/m2:.3f} q99/mean={np.quantile(r2,0.99)/m1:.1f}", flush=True)
