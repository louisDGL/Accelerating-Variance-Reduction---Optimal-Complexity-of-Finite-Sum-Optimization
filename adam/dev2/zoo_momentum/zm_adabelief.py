"""AdaBelief (Zhuang et al. 2020) on minibatch gradients, faithful to its paper, lineage zoo_momentum (round 2 of the Adam study,
protocol Amendment 6, A6.2: a published variant of Adam added to the methods to beat). Engine: _zm_pub.py (the loop
of adam.py; only the moment law changes; formulas, constants and their sources in the engine's docstring).

Step schedule: the protocol's schedule of adam.py, alpha_t = lr_0 / (1 + t / t_0), t_0 = n / b updates (protocol,
Section 6, item 12: minibatch Adam-type methods are run with a tuned schedule and for the 1e-3 target only).
Tuned: lr_0, box centred on 0.001: 1e-3 (the paper's default alpha, Section 2.1). Default rule: lr_0 = 0.001, a constant.
Every other constant at the paper's value (engine _zm_pub.CONST). No variance reduction, no gauge projection.
Label: published. Charged: b gradients per update (ADOPT: one more batch at the start for v_0); no matrix pass."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zm_pub  # noqa: E402

SPEC = {
    "name": "zm_adabelief",
    "hypers": {"lr": {"center": 0.001, "kind": "log"}},
    "fixed": dict(_zm_pub.CONST["adabelief"], schedule="lr_0 / (1 + t / t_0), t_0 = n/b updates", order="iid",
                  law="adabelief"),
    "default": lambda prob: {"lr": 0.001},
    "source": "Zhuang et al., 'AdaBelief Optimizer', NeurIPS 2020, arXiv:2010.07468v5, Algorithm 2, Sections 2.1 and 3 (read on the HTML rendering); schedule of the protocol (Section 6, item 12) as adam.py",
    "needs_dense": False,
    "targets": [1e-3],
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _zm_pub.run_pub(prob, cfg, seed, rec, "adabelief")
