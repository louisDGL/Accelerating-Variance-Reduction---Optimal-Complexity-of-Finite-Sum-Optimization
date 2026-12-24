"""msi_half_v2 (lineage merge_simple, second round, development): the smallest algorithm of the lineage, version 2.
Engine: _sd_two.py (its docstring defines every switch and says whose each piece is). Label: strict.

    g_t      = Gbar + lam W_t + (u_t / n) (1/|B_t|) sum_{i in B_t} (r_i(W_t) - R_i) x_i^T
                    table R of residuals that starts at zero (no initial pass), mean Gbar; B_t: the next block of a
                    fresh permutation per pass; u_t: rows not yet visited in the pass (visit weight)
    m_t      = 0.9 m_{t-1} + 0.1 g_t, bias-corrected                                  Adam's first moment, unchanged
    V_k      = 0.5 V_{k-1} + 0.5 S_k, bias-corrected                                  Adam's second moment in form;
                    S: the second moment of the per-sample gradient with the label drawn from the model (Fisher
                    matrix = Hessian for softmax regression) instead of the square of g_t, kept on the largest
                    blocks of coordinates that fit in D_max = 1024:
                    - all the D = (K-1) d coordinates together (gauge subspace) when the data are dense and
                      D <= 1024;
                    - else the d coordinates of each class together (K blocks) when the data are dense and
                      d <= 1024;
                    - else each coordinate alone (the diagonal: sparse data, large d).
                    Matrix blocks: S is sampled on 8 rows per dimension of a block, at most 2 class pairs per
                    row (edge form), fed at updates 0, 8, 16, 32, ... and then every max(1/2, 2 x matrix passes
                    of one feed) passes. Diagonal: S is exact at the table points, free, fed at every update.
    W_{t+1}  = W_t - lr (V_hat_k + lam I)^(-1/2) m_hat_t                              Adam's step and exponent, no eps

plus, per update, round(128 psi / 2) importance REFRESHES of table entries taken out of the batch (rows drawn in
proportion to curvature x squared norm at the table point; psi = 1 - (mean |x|^2)^2 / mean |x|^4, the dispersion of
the squared row norms; 0 refreshes for rows of equal norm).

CHANGES SINCE msi_half (version 1), both decided on the tuning seeds 0 and 1: (1) the shape "blocks" between the
full matrix and the diagonal (it is what mnist takes: (K-1) d = 7056, d = 784); (2) the curvature rows are 8 per
dimension with no minimum (version 1: at least 1024).

Which of Adam's recurrences survive (A5.1 b): the three, with Adam's beta1 = 0.9, Adam's exponent 1/2, the bias
corrections and a constant lr. What is not Adam's: g_t (a table estimator), S (curvature, a matrix where it fits,
fed on a clock in the matrix shapes and not at every update; beta2 = 0.5 per feed), lam I in place of eps, the
projection of the step on the gauge subspace. Plain minibatch Adam is the setting _sd_two.PLAIN_ADAM (checked:
same iterates as adam/bench/methods/adam.py).

One tuned hyperparameter: lr (log box centred on 0.2). Default rule: lr = 0.1.

Constants, the same on every dataset. From Adam: beta1 = 0.9, exponent 1/2, bias corrections. Taken from the
lineages design_adam_curv and cheapcurv with their values (chosen by them on the stage A datasets): beta2 = 0.5 per
feed; feeds at 0, 8, 16, 32, ... and every half pass; 8 curvature rows per dimension, 4 times as many at update 0;
2 pairs per row; floor of the diagonal of V at 0.5 times the exact table diagonal; the share psi/2 and the law
0.9 a_i/sum(a) + 0.1/n of the importance rows, the law 1/(2n) + a_i/(2 sum a) of the curvature rows, a_i = (kappa_i
+ mean kappa) |x_i|^2. Chosen by this lineage on the stage A datasets (tuning seeds 0 and 1): the fixed exponent
1/2 (instead of the fitted rule p = 1 - psi/2), no burn-in, no clipping, importance rows used as table refreshes
without weights (instead of a weighted mixture), D_max = 1024 (no Kronecker shape; class blocks as the middle
shape), no minimum of curvature rows, the cost factor 2 of the clock (lineage merge_free), the centre 0.2 and the
default 0.1.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _sd_two  # noqa: E402

FIXED = {"estimator": "visit", "second": "curv", "shape": "auto", "full_max": 1024, "expo": 0.5,
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "schedule": "const", "gauge": True,
         "rows": 0, "rows_mult": 8.0, "rows0_mult": 4.0, "pairs": 2, "law_lip": 1.0,
         "first": 8, "growth": 2.0, "cap": 0.5, "cost_mult": 2.0, "floor": 0.5, "clip": None,
         "imp": "psi", "imp_law": 0.9, "own": 1.0, "own_iters": 1}

SPEC = {
    "name": "sd_x",
    "hypers": {"lr": {"center": 0.2, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.1},
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), lineage merge_simple; "
              "built on the engines of the lineages design_adam_curv, cheapcurv, design_adam_sparse and on the "
              "class blocks of design_adam_matrix; Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2 "
              "(as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _sd_two.run_msi(prob, cfg, seed, rec, FIXED)
