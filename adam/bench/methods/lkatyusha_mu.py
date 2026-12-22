"""Minibatch loopless Katyusha with its strong-convexity constant tuned as well: the algorithm and the code of
lkatyusha.py (its `run` is called unchanged, with cfg["mu"]), two tuned hyperparameters instead of one.

Why this file exists (orchestrator, 22 Dec 2026, before any candidate ran on a held-out dataset): the published form
takes mu = lam, the regularizer, which is only a lower bound of the strong convexity of the objective. The checker of
the baselines found that with mu = lam the method does not reach a relative gap of 1e-6 within 100 passes on phishing
and a9a, while with mu = 64 lam it does (65 and 84 passes, tuning seeds). So that the accelerated baseline is not
weak by construction, both forms are run and each counts as a method to beat. The box of mu below was chosen after
these two scans (one of them on a held-out dataset): a choice in the baseline's favour, disclosed in Amendment 2 of the
protocol.

Tuned: L (same centre as lkatyusha.py) and mu = mu_mult * lam, mu_mult centred on 16 (coarse values 4, 16, 64; one
more value on the side of the best coarse point). No default rule: the default track of the published form is in
lkatyusha.py."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "bench_lkatyusha", os.path.join(os.path.dirname(os.path.abspath(__file__)), "lkatyusha.py"))
lkatyusha = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lkatyusha)

SPEC = {
    "name": "lkatyusha_mu",
    "hypers": {"L": dict(lkatyusha.SPEC["hypers"]["L"]),
               "mu_mult": {"center": 16.0, "kind": "log"}},
    "fixed": dict(lkatyusha.SPEC["fixed"], mu="mu_mult * lam (tuned)"),
    "default": None,
    "source": lkatyusha.SPEC["source"] + "; same algorithm and code as lkatyusha.py with the strong-convexity "
              "constant tuned (mu = mu_mult * lam), a practice of accelerated methods, not a form printed in the source",
    "needs_dense": False,
}


def run(prob, cfg, seed, rec):
    return lkatyusha.run(prob, {"L": float(cfg["L"]), "mu": float(cfg["mu_mult"]) * prob.lam}, seed, rec)
