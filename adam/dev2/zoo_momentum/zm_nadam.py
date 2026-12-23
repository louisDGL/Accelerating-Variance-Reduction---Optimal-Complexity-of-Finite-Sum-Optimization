"""NAdam (Dozat 2015/2016) on minibatch gradients, faithful to its paper, lineage zoo_momentum (round 2 of the Adam study,
protocol Amendment 6, A6.2: a published variant of Adam added to the methods to beat). Engine: _zm_pub.py (the loop
of adam.py; only the moment law changes; formulas, constants and their sources in the engine's docstring).

Step schedule: the protocol's schedule of adam.py, alpha_t = lr_0 / (1 + t / t_0), t_0 = n / b updates (protocol,
Section 6, item 12: minibatch Adam-type methods are run with a tuned schedule and for the 1e-3 target only).
Tuned: lr_0, box centred on 0.001: 1e-3 (Adam's default alpha, as adam.py; the paper gives no default). Default rule: lr_0 = 0.001, a constant.
Every other constant at the paper's value (engine _zm_pub.CONST). No variance reduction, no gauge projection.
Label: published. Charged: b gradients per update (ADOPT: one more batch at the start for v_0); no matrix pass."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zm_pub  # noqa: E402

SPEC = {
    "name": "zm_nadam",
    "hypers": {"lr": {"center": 0.001, "kind": "log"}},
    "fixed": dict(_zm_pub.CONST["nadam"], schedule="lr_0 / (1 + t / t_0), t_0 = n/b updates", order="iid",
                  law="nadam"),
    "default": lambda prob: {"lr": 0.001},
    "source": "Dozat, 'Incorporating Nesterov Momentum into Adam', Stanford CS229 report 2015 (ICLR 2016 workshop), Algorithm 8 and Section 4, page 3 (read on the rendered PDF); schedule of the protocol (Section 6, item 12) as adam.py",
    "needs_dense": False,
    "targets": [1e-3],
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _zm_pub.run_pub(prob, cfg, seed, rec, "nadam")
