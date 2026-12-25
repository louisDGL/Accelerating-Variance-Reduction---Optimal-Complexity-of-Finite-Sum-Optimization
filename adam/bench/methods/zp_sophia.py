"""zp_sophia: Sophia-G (Liu, Li, Hall, Liang, Ma, ICLR 2024, arXiv:2305.14342v4), written from Algorithms 2 and 3 read
on the rendered page 3, Eqs. (5)-(6) page 6, and the constants of page 10. Role: published (a method to beat,
protocol Amendment 6, A6.2). Lineage zoo_precond. Engine: _zp_pub.py (algo "sophia").

    m_t = beta1 m_{t-1} + (1 - beta1) g_t
    every k steps (t mod k = 1): hhat = |S| ghat o ghat + lam,  ghat = gradient of the mean loss on a subset S of the
        minibatch with labels sampled from the model (Gauss-Newton-Bartlett, Algorithm 2); h_t = beta2 h_{t-k} +
        (1 - beta2) hhat; else h_t = h_{t-1}
    W <- W - eta_t clip(m_t / max(gamma h_t, eps), 1)            (entrywise, Algorithm 3 line 13)

g_t: minibatch gradient of F on the common batch stream (core.batches, "iid", b = prob.b). The regularizer is part of
F (in g_t), so its exact Hessian lam is added to hhat; the paper decouples weight decay instead (line 12), which here
would double the regularizer.
Constants (paper, page 10): beta1 = 0.96, beta2 = 0.99, eps = 1e-12, k = 10, the GNB estimator on half of the
minibatch (240 of 480 for Sophia-G). The subset is drawn without replacement from the batch with the seed's second
stream; its residuals are requested again, so the second backward pass is charged (|S| = 64 gradients every 10
updates for b = 128: the paper's 5 % overhead).
Step law: eta_t = lr/(1 + t b/n) (protocol, Section 6, item 12, as adam.py); the paper uses a cosine schedule with
warm-up (page 10). No bias correction (Algorithm 3 has none).
Tuned (two, the paper's "two key hyperparameters", page 10): lr (log, centred on 4e-3) and gamma (log, centred on
0.05, the paper's value for Sophia-G). The lr centre was MOVED from 1e-3 (the centre of adam.py) to 4e-3 after a
pilot on tuning seed 0 of mushrooms, phishing, ijcnn1 and w8a (best lr 4e-3 to 1.6e-2 at gamma 0.05): a choice made
on these datasets, in the baseline's favour. Default rule: (lr, gamma) = (4e-3, 0.05). No variance reduction: like adam.py it is not expected to reach 1e-6.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zp_pub  # noqa: E402

FIXED = {"algo": "sophia", "est": "minibatch", "order": "iid", "beta1": 0.96, "beta2": 0.99, "eps": 1e-12,
         "hess_every": 10, "gnb_frac": 0.5, "add_lam": True, "sched": "inv", "gauge": False}

SPEC = {
    "name": "zp_sophia",
    "hypers": {"lr": {"center": 4e-3, "kind": "log"}, "gamma": {"center": 0.05, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 4e-3, "gamma": 0.05},
    "source": "Liu et al., Sophia, ICLR 2024, arXiv:2305.14342v4: Algorithms 2 and 3, page 3; Eqs. (5)-(6), page 6; "
              "constants page 10 (read on the rendered pages); schedule of the protocol, Section 6 item 12",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _zp_pub.run_zp(prob, cfg, seed, rec, FIXED)
