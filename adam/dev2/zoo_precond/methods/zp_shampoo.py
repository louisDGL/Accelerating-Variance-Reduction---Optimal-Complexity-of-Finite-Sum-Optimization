"""zp_shampoo: Shampoo (Gupta, Koren, Singer, ICML 2018, arXiv:1802.09568v2), matrix case, written from Algorithm 1
read on the rendered page 3, with the implementation choices of Sections 5 and 6 (pages 12 and 13). Role: published
(a method to beat, protocol Amendment 6, A6.2). Lineage zoo_precond. Engine: _zp_pub.py (algo "shampoo").

    L_0 = eps I_K,  R_0 = eps I_d;   L_t = L_{t-1} + G_t G_t^T,   R_t = R_{t-1} + G_t^T G_t
    W_{t+1} = W_t - eta L^(-1/4) Gbar_t R^(-1/4),   Gbar_t = 0.9 Gbar_{t-1} + 0.1 G_t

G_t: minibatch gradient of F on the common batch stream (core.batches, "iid", b = prob.b), a K x d matrix. Two
adjustments of the paper's experiments (page 13): the roots are recomputed every 50 steps (the paper: "once in every
20-100 steps", almost no impact on accuracy) and momentum 0.9 on the gradient in the step. A dimension above 1200
uses the diagonal variant (page 12: "a threshold of around 1200"; Appendix A, Algorithm 3): on the sparse datasets R
is the diagonal eps + sum of squared columns. Constant eta (Algorithm 1: the decay comes from the sums).
Tuned (two): eta (log, centred on 0.25) and eps (log, centred on 1e-4; Algorithm 1 leaves eps free and the paper
prints no value). The eta centre was MOVED from 1 (the paper's default learning rate for its LM1B run, page 14) to
0.25 after a pilot on tuning seed 0 of mushrooms, phishing, ijcnn1 and w8a (best eta 0.0625 to 0.25 at eps 1e-4): a
choice made on these datasets, in the baseline's favour. Default rule: (1, 1e-4), the paper's learning rate.
No data access beyond the gradient: the factors are built from G (no matrix pass). No variance reduction.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zp_pub  # noqa: E402

FIXED = {"algo": "shampoo", "est": "minibatch", "order": "iid", "root_every": 50, "momentum": 0.9,
         "diag_threshold": 1200, "sched": "const", "gauge": False}

SPEC = {
    "name": "zp_shampoo",
    "hypers": {"lr": {"center": 0.25, "kind": "log"}, "eps": {"center": 1e-4, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 1.0, "eps": 1e-4},
    "source": "Gupta, Koren, Singer, Shampoo, ICML 2018, arXiv:1802.09568v2: Algorithm 1, page 3; implementation "
              "details pages 12-13 (read on the rendered pages)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _zp_pub.run_zp(prob, cfg, seed, rec, FIXED)
