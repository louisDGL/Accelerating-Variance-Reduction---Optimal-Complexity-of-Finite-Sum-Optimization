"""Schedule-Free AdamW: Defazio, Yang, Mehta, Mishchenko, Khaled and Cutkosky, "The Road Less Scheduled",
arXiv:2405.15682, Algorithm 1, page 13 (read on the rendered page), on the minibatch gradient of F with decay 0 (the
regularizer is in the loss). Published method added by the lineage stepfree (protocol, Amendment 6, A6.2).
Formulas: _sf_pub.py. Tuned (two): the learning rate gamma (the paper sweeps it on its convex problems; box centred
on 0.01) and the warmup length in passes (the paper says a warmup is necessary and gives no value for its convex
experiments; box centred on half a pass). Default: (1e-3, 0.5): Adam's default step and the centre of the warmup box;
NEITHER IS A VALUE OF THE PAPER for this kind of problem. beta1 = 0.9, beta2 = 0.95: the paper's convex experiments
(Appendix G.1, page 30, read in the extracted text only); eps = 1e-8 (Adam's). No matrix pass."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _sf_pub  # noqa: E402

SPEC = {
    "name": "sf_sfadam",
    "hypers": {"lr": {"center": 0.01, "kind": "log"}, "warmup": {"center": 0.5, "kind": "log"}},
    "fixed": {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "decay": 0.0, "order": "iid"},
    "default": lambda prob: {"lr": 1e-3, "warmup": 0.5},
    "source": "Defazio, Yang, Mehta, Mishchenko, Khaled and Cutkosky, The Road Less Scheduled, arXiv:2405.15682, "
              "Algorithm 1 (Schedule-Free AdamW), page 13 (read on the rendered page); beta1 = 0.9, beta2 = 0.95 "
              "from its Appendix G.1, page 30 (extracted text)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _sf_pub.run_sfadam(prob, cfg, seed, rec, SPEC["fixed"])
