"""Loopless Katyusha with the residuals of the reference point stored and the published strong-convexity constant
mu = lam: the iteration of lkatyusha.py (same estimator, same random numbers, same iterates up to rounding at equal
L), charged b gradients per update instead of 2b. One tuned hyperparameter, L, as the published form.

Why this file exists (orchestrator, 22 Dec 2026, before any candidate ran on a held-out dataset): the stored-residual
form of the accelerated baseline was first written with mu tuned next to L (lkatyusha_sr.py). The first results of
Stage A showed that on rcv1, realsim and MNIST the published constant mu = lam is the better one (there the tuned
forms lkatyusha_mu.py and lkatyusha_sr.py, whose 4 x 3 grid resolves L more coarsely, are behind lkatyusha.py). So
that the accelerated baseline also has its stored-residual form at mu = lam, with the 24 configurations of a
one-parameter method, this file calls the `run` of lkatyusha_sr.py unchanged with mu_mult = 1. It counts as a method
to beat like the other three forms. Not a form printed in the source (which recomputes the gradient at the reference
point); its memory is reported.

Tuned: L (same centre as lkatyusha.py). Default track: L = L_b, as lkatyusha.py."""
import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location("bench_" + name, os.path.join(_HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lkatyusha = _load("lkatyusha")
lkatyusha_sr = _load("lkatyusha_sr")

SPEC = {
    "name": "lkatyusha_sr1",
    "hypers": {"L": dict(lkatyusha.SPEC["hypers"]["L"])},
    "fixed": dict(lkatyusha.SPEC["fixed"], reference_residuals="stored (n K floats)"),
    "default": lkatyusha.SPEC["default"],
    "source": lkatyusha.SPEC["source"] + "; same iteration as lkatyusha.py (mu = lam) with the residuals of the "
              "reference point kept (n K floats) instead of recomputed: b gradients per update instead of 2b "
              "(implementation variant of the study, in the baseline's favour)",
    "needs_dense": False,
}


def run(prob, cfg, seed, rec):
    return lkatyusha_sr.run(prob, {"L": float(cfg["L"]), "mu_mult": 1.0}, seed, rec)
