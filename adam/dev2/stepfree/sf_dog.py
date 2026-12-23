"""DoG (Distance over Gradients): Ivgi, Hinder and Carmon, arXiv:2302.12022, Section 3.1, page 5, and the setting of
r_eps of Section 4.1, page 10 (both read on the rendered pages), on the minibatch gradient of F. Published method
added by the lineage stepfree (protocol, Amendment 6, A6.2). Formulas: _sf_pub.py. The iterate reported is the
weighted average of equation (2). Tuned (one): alpha in r_eps = alpha (1 + |x_0|), box centred on the paper's 1e-4.
Default: alpha = 1e-4. No other constant (the paper's c = 1). No matrix pass."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _sf_pub  # noqa: E402

SPEC = {
    "name": "sf_dog",
    "hypers": {"alpha": {"center": 1e-4, "kind": "log"}},
    "fixed": {"average": True, "order": "iid"},
    "default": lambda prob: {"alpha": 1e-4},
    "source": "Ivgi, Hinder and Carmon, DoG is SGD's Best Friend, arXiv:2302.12022: step size and equation (2), "
              "page 5; r_eps = alpha (1 + |x_0|), alpha = 1e-4, page 10 (read on the rendered pages)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _sf_pub.run_dog(prob, cfg, seed, rec, SPEC["fixed"])
