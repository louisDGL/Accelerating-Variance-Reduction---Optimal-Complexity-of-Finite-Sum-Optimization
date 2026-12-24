"""CT-Adam ("curvature-table Adam"): Adam whose two averages are fed by a table with one entry per training row (the residual, the
log-probabilities and the curvature of the row at its last visit). The three recurrences of Adam are kept; what they average changes: g_t is the
gradient that the table predicts, corrected by the rows of the batch, and S_t the curvature that the table holds. The algorithm, the
charges and the meaning of every constant are in the docstring of the engine, _ct_adam10.py.

One hyperparameter: kappa, a factor on the learning rate, default 1. The shape of the second moment (one matrix for dense data with
(K-1) d <= 1024, one matrix per pair of classes for larger dense data, diagonal for sparse data) depends on the sizes only. run_plain runs plain minibatch Adam in the same loop
(the iterates of adam.py, bit for bit)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _ct_adam10 as engine  # noqa: E402

SPEC = {
    "name": "ct_adam10",
    "hypers": {"kappa": {"center": 1.0, "kind": "log"}},
    "fixed": {"dense": {k: v for k, v in engine.DENSE.items() if k != "kappa"},
              "wide": {k: v for k, v in engine.WIDE.items() if k != "kappa"},
              "diagonal": {k: v for k, v in engine.DIAGONAL.items() if k != "kappa"}, "d_max": engine.D_MAX},
    "default": lambda prob: {"kappa": 1.0},
    "source": "this study (second round); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return engine.run(prob, seed, rec, {"kappa": float(cfg["kappa"])})


def run_plain(prob, cfg, seed, rec):
    """Adam itself: the same loop with the feed Minibatch, cfg = {"lr": ...}."""
    return engine.adam(prob, rec, engine.Minibatch(prob, seed, rec, cfg))
