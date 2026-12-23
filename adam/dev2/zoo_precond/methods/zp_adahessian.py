"""zp_adahessian: AdaHessian (Yao, Gholami, Shen, Mustafa, Keutzer, Mahoney, AAAI 2021, arXiv:2006.00719v3), written
from Algorithm 1 and Eqs. (9)-(12) read on the rendered page 7, defaults from page 16. Role: published (a method to
beat, protocol Amendment 6, A6.2). Lineage zoo_precond. Engine: _zp_pub.py (algo "adahessian").

    D_t = z o (H_B z),  z Rademacher,  H_B the Hessian of the minibatch loss (lam z included)   [one HVP, charged |B|]
    m_t = (1 - b1) sum b1^(t-i) g_i / (1 - b1^t),   v_t = ( sqrt( (1 - b2) sum b2^(t-i) D_i o D_i / (1 - b2^t) ) )^k
    W <- W - eta_t m_t / v_t

g_t: minibatch gradient of F on the common batch stream (core.batches, "iid", b = prob.b). Spatial averaging with
block size 1 (none): the paper's setting for its recommendation-system model (page 16), the closest of its tasks to a
linear model; a K x d weight matrix has no spatial structure to average over.
Constants (paper): beta1 = 0.9, beta2 = 0.999 (pages 8 and 16: the betas of Adam for each task). eps: Algorithm 1
prints none; eps_guard = 1e-30 only avoids a 0/0.
Step law: eta_t = lr/(1 + t b/n), the schedule that the protocol fixes for minibatch Adam (Section 6, item 12;
adam.py); the paper uses the schedule of the baseline of each task (page 8).
Tuned (two): lr (log, centred on 0.15, the paper's learning rate for ResNet20/32, page 16) and the Hessian power k
(log, ratio 2, centred on 0.5: coarse values 0.25, 0.5, 1; the paper uses k = 1 and k = 0.5, page 16).
Default rule: (lr, k) = (0.15, 1), the paper's image-classification setting. Charged: 2|B| gradients per update.
No variance reduction: like adam.py it is not expected to reach 1e-6; it is measured as a method to beat.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zp_pub  # noqa: E402

FIXED = {"algo": "adahessian", "est": "minibatch", "order": "iid", "beta1": 0.9, "beta2": 0.999, "bias": True,
         "sched": "inv", "gauge": False, "eps_guard": 1e-30, "block_size": 1}

SPEC = {
    "name": "zp_adahessian",
    "hypers": {"lr": {"center": 0.15, "kind": "log"}, "k": {"center": 0.5, "kind": "log", "ratio": 2}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.15, "k": 1.0},
    "source": "Yao et al., AdaHessian, AAAI 2021, arXiv:2006.00719v3: Algorithm 1 and Eqs. (9)-(12), page 7; "
              "constants page 16 (read on the rendered pages); schedule of the protocol, Section 6 item 12",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    opts = {k: v for k, v in FIXED.items() if k != "block_size"}
    return _zp_pub.run_zp(prob, cfg, seed, rec, opts)
