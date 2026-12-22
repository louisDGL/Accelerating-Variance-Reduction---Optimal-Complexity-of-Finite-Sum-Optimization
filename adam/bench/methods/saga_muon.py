"""SAGA-Muon, the recipe of the SAGA-to-Muon paper of this project: the polar factor of the table estimator on the
gauge subspace, with the geometric cooldown lr_t = lr_0 q^(t b / n) (t = number of updates already made).

Arithmetic copied from adam/experiments/n3_mnist.py (family "SAGA-Muon", kind "polar")."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

SPEC = {
    "name": "saga_muon",
    # search boxes centred on the paper's MNIST selection (lr_0, q) = (0.04, 0.85); q is scanned through 1 - q
    "hypers": {"lr": {"center": 0.04, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": {"order": "iid"},                       # the batch size is prob.b (128 in the main tables)
    "default": lambda prob: {"lr": 0.04, "q": 0.85},     # the paper's MNIST selection, used as a constant
    "source": "SAGA-to-Muon paper of this project (paper/neurips/main.tex, Section 'SAGA-Muon'); loop and schedule "
              "as implemented in adam/experiments/n3_mnist.py, family SAGA-Muon",
    "needs_dense": False,
}


def step(state, W, omega, t, info):
    n, b, cfg = info["prob"].n, info["b"], info["cfg"]
    q = cfg["q"]
    lr = cfg["lr"] * q ** (t * b / n) if q != 1.0 else cfg["lr"]
    return lr * core.polar_gauge(omega)


def run(prob, cfg, seed, rec):
    return core.saga_run(prob, cfg, seed, rec, step, b=prob.b,
                         order=SPEC["fixed"]["order"], remean=cfg.get("remean", True))
