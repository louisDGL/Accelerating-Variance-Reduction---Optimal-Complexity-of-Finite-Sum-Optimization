"""Checks of phaseC_cooldown.py: the inlined gradient and polar factor against the lab's functions, and timings."""
import time
import numpy as np
import phaseC_cooldown as P
from lab import polar as LP
prob = P.C.problem(P.SPEC)
rng = np.random.default_rng(0)
W = rng.standard_normal((prob.K, prob.d)) * 0.1
Yt = prob._targets(None)
for idx in (np.array([3]), rng.integers(0, prob.n, 16)):
    Xb = prob.X[idx]
    mine = (Xb @ W.T - Yt[idx]).T @ Xb / len(idx) + prob.lam * W
    print("gradient: max |inlined - prob.grad_batch| =", np.abs(mine - prob.grad_batch(W, idx)).max(), flush=True)
    print("polar:    max |inlined - LP.orth(svd)|    =", np.abs(P.polar(mine) - LP.orth(mine, method="svd")).max(), flush=True)
print("residual rows: max |W x - y - prob._residual_rows| =", np.abs(prob.X[:5] @ W.T - Yt[:5] - prob._residual_rows(prob.X[:5] @ W.T, np.arange(5))).max())
for task in (("saga_muon", 1, 0.8, 0.3, 10, 60), ("R2", 1, 0.8, 0.3, 10, 60), ("muon_b", 1, 0.8, 0.3, 10, 60),
             ("saga_muon", 16, 0.8, 1.0, 10, 300), ("R2", 16, 0.8, 1.0, 10, 300), ("muon_2b", 16, 0.8, 1.0, 10, 300)):
    t = time.time(); r = P.run(task)
    print(task, f"final {r['final']:.3e}  ({time.time() - t:.1f} s)", flush=True)
