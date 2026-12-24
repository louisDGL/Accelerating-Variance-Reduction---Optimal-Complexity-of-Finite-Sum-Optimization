"""Shared set-up of the audit scripts: single-threaded BLAS, path of the harness, a synthetic Problem with its reference."""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
ROOT = os.getcwd()
B = os.path.join(ROOT, "adam", "bench")
sys.path.insert(0, B); sys.path.insert(0, os.path.join(B, "methods"))
import numpy as np
import core
import _ct_adam as eng
import ct_adam


def synth(n, d, K, seed=0, kind="gauss", lam=None, scale=1.0, sparse=False, b=128):
    rng = np.random.default_rng([4242, seed, n, d, K])
    if kind == "gauss":
        A = rng.standard_normal((d, d)) * (np.arange(1, d + 1) ** -0.5)
        X = rng.standard_normal((n, d)) @ A.T + 0.5 * rng.standard_normal(d)
    elif kind == "binary":
        X = (rng.random((n, d)) < rng.uniform(0.05, 0.5, d)).astype(float)
    elif kind == "heavy":
        X = rng.standard_normal((n, d)) * np.exp(rng.standard_normal((n, 1)))
    X = X / np.sqrt((X * X).mean(0))
    T = rng.standard_normal((K, d)) * (scale * 3.0 / np.sqrt(d))
    G = rng.gumbel(size=(n, K))
    y = (X @ T.T + G).argmax(1)
    y = np.unique(y, return_inverse=True)[1]
    if sparse:
        import scipy.sparse as sp
        X = sp.csr_matrix(np.where(rng.random(X.shape) < 0.2, X, 0.0))
    p = core.Problem("synthetic", X, y, 1.0 / n if lam is None else lam)
    p.b = b
    return p


def fine(budget):
    return [0.25 + 0.125 * i for i in range(int(8 * budget) - 1)]
