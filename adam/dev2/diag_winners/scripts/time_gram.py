import sys, time
sys.path.insert(0, "adam/bench")
import numpy as np, core
prob = core.load_problem("mnist")
w = np.random.default_rng(0).random(prob.n)
t = time.perf_counter(); G = prob.weighted_gram(None, w); t1 = time.perf_counter() - t
import scipy.linalg as sla
A = np.random.default_rng(1).standard_normal((7840, 7840)); A = A @ A.T / 7840 + np.eye(7840)
t = time.perf_counter(); c = sla.cho_factor(A, lower=True, overwrite_a=True); t2 = time.perf_counter() - t
print(f"mnist: one weighted_gram {t1:.2f} s; Cholesky of 7840 x 7840 {t2:.2f} s")
