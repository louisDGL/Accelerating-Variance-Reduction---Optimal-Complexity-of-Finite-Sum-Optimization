"""zm_adan2: Adan (Xie et al. 2022) on minibatch gradients, faithful to its paper INCLUDING ITS INITIAL VALUES (m_0 = g_0,
v_0 = 0, v_1 = g_1 - g_0, n_0 = g_0^2: the line under Algorithm 1, page 5 of arXiv:2208.06677v5, rendered PDF), which
zm_adan (round 1) replaced by zeros. Engine: _zm_pub2.py. Lineage zoo_momentum (round 2 of the Adam study,
protocol Amendment 6, A6.2: a published variant of Adam added to the methods to beat). Previous text of zm_adan: engine _zm_pub.py (the loop
of adam.py; only the moment law changes; formulas, constants and their sources in the engine's docstring).

Step schedule: the protocol's schedule of adam.py, alpha_t = lr_0 / (1 + t / t_0), t_0 = n / b updates (protocol,
Section 6, item 12: minibatch Adam-type methods are run with a tuned schedule and for the 1e-3 target only).
Tuned: lr_0, box centred on 0.001: 1e-3 (Adam's default alpha; the paper gives no single default step). Default rule: lr_0 = 0.001, a constant.
Every other constant at the paper's value (engine _zm_pub.CONST). No variance reduction, no gauge projection.
Label: published. Charged: b gradients per update (ADOPT: one more batch at the start for v_0); no matrix pass."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zm_pub  # noqa: E402
import _zm_pub2  # noqa: E402

SPEC = {
    "name": "zm_adan2",
    "hypers": {"lr": {"center": 0.001, "kind": "log"}},
    "fixed": dict(_zm_pub.CONST["adan"], schedule="lr_0 / (1 + t / t_0), t_0 = n/b updates", order="iid",
                  law="adan"),
    "default": lambda prob: {"lr": 0.001},
    "source": "Xie et al., 'Adan: Adaptive Nesterov Momentum Algorithm', arXiv:2208.06677v5, Algorithm 1 Section III-B, betas of Sections V-B1, V-B2, V-C (Algorithm 1 and its initial values read on the rendered PDF, page 5); schedule of the protocol (Section 6, item 12) as adam.py",
    "needs_dense": False,
    "targets": [1e-3],
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _zm_pub2.run_adan_paper(prob, cfg, seed, rec)
