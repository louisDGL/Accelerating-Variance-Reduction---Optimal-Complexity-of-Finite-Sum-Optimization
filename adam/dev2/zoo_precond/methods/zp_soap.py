"""zp_soap: SOAP (Vyas, Morwani, Zhao, Kwun, Shapira, Brandfonbrener, Janson, Kakade, ICLR 2025, arXiv:2409.11321v2),
"Adam in the eigenbasis of Shampoo's preconditioner", written from Algorithms 3 and 4 read on the rendered page 6,
the implementation details of pages 6-7 and the defaults of Appendix A (pages 18-20). Role: published (a method to
beat, protocol Amendment 6, A6.2). Lineage zoo_precond. Engine: _zp_pub.py (algo "soap").

    G' = Q_L^T G Q_R,  M = b1 M + (1 - b1) G,  M' = Q_L^T M Q_R,  V = b2 V + (1 - b2) G' o G'
    N' = Mhat' / (sqrt(Vhat) + eps)  (bias corrections, page 7 item 4),  W <- W - eta_t Q_L N' Q_R^T
    L = b2 L + (1 - b2) G G^T,  R = b2 R + (1 - b2) G^T G;  every f steps Q <- QR(P Q)   (Algorithm 4)

G: minibatch gradient of F on the common batch stream (core.batches, "iid", b = prob.b). First step: L and R are fed
with G_1 and eigendecomposed, then the step is taken (page 6, item 2: eigenvectors initialized by an
eigendecomposition; the boundary is not printed). A dimension above 1200 keeps the identity rotation (page 7, item 3;
threshold of Shampoo's paper): on the sparse datasets only the class side is rotated.
Constants (paper): beta1 = 0.95 (page 18), eps = 1e-8 (page 18), f = 10 (page 7). beta2 (= the factor decay of
Algorithm 3) is tuned: the paper sweeps it over {0.95, 0.99} and keeps 0.99 at the smaller batch (pages 19-20).
Step law: eta_t = lr/(1 + t b/n) (protocol, Section 6, item 12, as adam.py); the paper uses warm-up and cosine decay.
Tuned (two): lr (log, centred on 0.016; the paper sweeps lr from 3.16e-4 to 0.1) and beta2 (log1m, centred on 0.98:
coarse values 0.96, 0.98, 0.99). The lr centre was MOVED from 1e-3 (the centre of adam.py) to 0.016 after a pilot on
tuning seed 0 of mushrooms, phishing, ijcnn1 and w8a (best lr 4e-3 to 6.4e-2 at beta2 0.98): a choice made on these
datasets, in the baseline's favour. Default rule: (0.016, 0.99).
No data access beyond the gradient (no matrix pass). No variance reduction.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zp_pub  # noqa: E402

FIXED = {"algo": "soap", "rotate": True, "est": "minibatch", "order": "iid", "beta1": 0.95, "eps": 1e-8,
         "bias": True, "freq": 10, "shampoo_beta": None, "diag_threshold": 1200, "sched": "inv", "gauge": False}

SPEC = {
    "name": "zp_soap",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}, "beta2": {"center": 0.98, "kind": "log1m"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.016, "beta2": 0.99},
    "source": "Vyas et al., SOAP, ICLR 2025, arXiv:2409.11321v2: Algorithms 3 and 4, page 6; details pages 6-7; "
              "defaults pages 18-20 (read on the rendered pages); schedule of the protocol, Section 6 item 12",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return _zp_pub.run_zp(prob, cfg, seed, rec, FIXED)
