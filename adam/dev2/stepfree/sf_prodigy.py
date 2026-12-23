"""Prodigy (Adam version): Mishchenko and Defazio, arXiv:2306.06101, Algorithm 3, page 6 (read on the rendered page),
on the minibatch gradient of F. Published method added by the lineage stepfree (protocol, Amendment 6, A6.2).
Formulas and what is and is not from the paper: _sf_pub.py. Tuned (two): gamma (the paper's gamma_k before the cosine
factor, default 1) and the horizon of the cosine annealing in passes (the paper anneals over the training run; the
benchmark counts the passes to a target, so the length of the run is tuned: box centred on 25 passes). Default: the
paper's, gamma = 1 with cosine annealing over the whole budget (100 passes). Every other constant is the paper's
default (d_0 = 1e-6, beta1 = 0.9, beta2 = 0.999, eps = 1e-8). No matrix pass; charged: the gradients of the batches."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _sf_pub  # noqa: E402

SPEC = {
    "name": "sf_prodigy",
    "hypers": {"gamma": {"center": 1.0, "kind": "log"}, "horizon": {"center": 25.0, "kind": "log"}},
    "fixed": {"d0": 1e-6, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "schedule": "cosine to 0 at `horizon` passes",
              "order": "iid"},
    "default": lambda prob: {"gamma": 1.0, "horizon": 100.0},
    "source": "Mishchenko and Defazio, Prodigy: An Expeditiously Adaptive Parameter-Free Learner, arXiv:2306.06101, "
              "Algorithm 3 (Adam version) and its defaults, page 6 (read on the rendered page)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _sf_pub.run_prodigy(prob, cfg, seed, rec, SPEC["fixed"])
