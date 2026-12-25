"""ct_adam12 with the registered rule, numpy engine (reference): checks the compiled code adam/recognized/ct_adam12c.py. See _ct_adam12r.py. Sparse data: stored dense up to 1,024 unknowns;
above, the shape of _ct_adam12_sparse.py, which is the same program as in the registered method."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _ct_adam12r as engine  # noqa: E402

LAST = {}
SPEC = {"name": "ct_adam12r", "hypers": {"kappa": {"center": 1.0, "kind": "log"}}, "fixed": {}, "default": lambda prob: {"kappa": 1.0},
        "source": "this study", "needs_dense": False, "role": "candidate"}


def run(prob, cfg, seed, rec):
    X = prob._X
    if prob.sparse and (prob.K - 1) * prob.d <= engine.D_CHOLESKY:
        prob._X, prob.sparse, prob._cache_idx, prob._Xsq = X.toarray(), False, None, None
    try:
        if prob.sparse:
            import _ct_adam12_sparse as sparse
            table = sparse.Sparse(prob, seed, rec, cfg)
        else:
            table = engine.shape(prob)(prob, seed, rec, cfg)
        W = engine.adam(prob, rec, table)
    finally:
        if prob._X is not X:
            prob._X, prob.sparse, prob._cache_idx, prob._Xsq = X, True, None, None
    LAST.clear()
    LAST.update(table.report())
    return W
