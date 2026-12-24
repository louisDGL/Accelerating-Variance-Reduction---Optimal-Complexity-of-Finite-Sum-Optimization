"""zp_soapi_norot: ablation rung of zp_soapi_visit (version 4 of the lineage zoo_precond), identical to it except
that the SOAP rotation is switched off (FIXED["rotate"] = False): V is accumulated and divided in the coordinate basis,
as in Adam, with the same estimator (est "visit_imp": half permutation with visit weights, half drawn by stored
gradient norms), the same beta2 rule, gauge, geometric cooldown tuned as d = -ln q, and the same boxes and default
rule. Purpose: measure what the rotation is worth on top of the best method of the lineage (ten-seed figures of the
registered procedure, private copy). Not a candidate of its own. Label strict (Adam's three recurrences, only g_t,
its batch law, the gauge and the cooldown changed). Note: paper/adam/notes/v2_zoo_precond.md, Section 4.3.
Charged: |B_t| gradients per update (distinct rows of the two halves), nothing else.
"""
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zp_pub4  # noqa: E402

FIXED = {"algo": "soap", "rotate": False, "est": "visit_imp", "order": "rr", "beta1": 0.9, "beta2": 0.99,
         "eps": 1e-8, "bias": True, "freq": 10, "shampoo_beta": None, "diag_threshold": 1200, "sched": "geo",
         "gauge": True, "full_threshold": 600, "beta2_frac": 0.25, "beta2_min": 0.9, "beta2_max": 0.999}

SPEC = {
    "name": "zp_soapi_norot",
    "hypers": {"lr": {"center": 0.032, "kind": "log"}, "decay": {"center": 0.35, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.032, "decay": 0.35},
    "source": "second round of the Adam study, paper/adam/notes/v2_zoo_precond.md (ablation of zp_soapi_visit); "
              "Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    c = {k: v for k, v in cfg.items() if k != "decay"}
    c["q"] = math.exp(-float(cfg["decay"]))           # eta_t = lr q^(t b/n) = lr exp(-decay t b/n)
    return _zp_pub4.run_zp(prob, c, seed, rec, FIXED)
