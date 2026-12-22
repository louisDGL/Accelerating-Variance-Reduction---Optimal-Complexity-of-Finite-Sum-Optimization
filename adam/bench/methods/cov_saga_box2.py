"""SAGA in the feature-covariance metric, second search box: the algorithm and the code of cov_saga.py (its `run` is
called unchanged), tuned in the box of the study's linear candidates instead of its own.

Why this file exists (orchestrator, 22 Dec 2026, before any candidate ran on a held-out dataset): the independent audit
of the candidates' engine found that the linear methods of the engine search (lr, delta) around
(4, 10 x mean eigenvalue of X^T X / n), a centre chosen on development data (MNIST), while cov_saga.py searches around
(2, 1 x mean eigenvalue); the point selected on MNIST by the design note is inside the first box and reachable from the
second only through its one-sided extension. A baseline must not lose because of its box: the covariance-metric SAGA is
therefore tuned in both boxes, and each of the two files counts as a method to beat (the best of the two enters the
denominators of the headline). This gives the baseline 48 tuning configurations against 24 for a candidate.

Tuned: lr (centre 4) and delta (centre 10 x trace(X^T X / n) / d). No default rule. Dense data only."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "bench_cov_saga", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cov_saga.py"))
cov_saga = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cov_saga)


def delta_center(prob):
    return 10.0 * cov_saga.mean_eigenvalue(prob)


SPEC = {
    "name": "cov_saga_box2",
    "hypers": {"lr": {"center": 4.0, "kind": "log"},
               "delta": {"center": delta_center, "kind": "log"}},
    "fixed": dict(cov_saga.SPEC["fixed"]),
    "default": None,
    "source": cov_saga.SPEC["source"] + "; same algorithm and code as cov_saga.py, search box of the study's linear "
              "candidates (lr centred on 4, delta on 10 x mean eigenvalue)",
    "needs_dense": True,
}


def run(prob, cfg, seed, rec):
    return cov_saga.run(prob, cfg, seed, rec)
