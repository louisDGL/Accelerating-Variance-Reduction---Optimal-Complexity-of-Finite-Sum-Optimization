"""th_log2 (lineage thinned, third session, development): Adam's three recurrences on a table estimator whose passes are
THINNED: after the first pass a row is visited every T_i = 1 + log(mean a / a_i)/2 rounds, a_i its curvature weight.
Engine: _th_three.py (= _msi_two.py of the lineage merge_simple plus the switches `thin*`, `gate`, `row_share` and the
exponent rule "psi"; its docstring says whose each piece is). Label: strict.

    round 1 visits every row (a permutation); round k >= 2 visits the rows whose running sum of pi_i passes an integer,
                    pi_i = min(1, 1 / (1 + log(mean(a)/a_i) / 2)),  a_i = (1 - |p_i|^2) |x_i|^2 at the table point of
                    row i (free), in the order of a fresh permutation, cut into batches of 128
    Y_t      = W_t - 0.9 S_{t-1} (matrix shapes; Y_t = W_t in the diagonal shape)            look-ahead of the gate
    g_t      = Gbar + lam Y_t + (u_t / n) (1/|B_t|) sum_{i in B_t} (r_i(Y_t) - R_i) x_i^T
                    table R of residuals that starts at zero, mean Gbar; u_t: rows OF THIS ROUND not yet visited
    m_t      = 0.9 m_{t-1} + 0.1 g_t                       Adam's first moment (bias-corrected until the first reset);
                    matrix shapes: m_{t-1} is set to zero when <g_t, S_{t-1}> < 0 (the gate of the lineage accel)
    V_k      = 0.5 V_{k-1} + 0.5 S_k, bias-corrected       S: second moment of the per-sample gradient with the label
                    drawn from the model (Fisher matrix = Hessian); on min(8 D, max(2 D, n/16)) sampled rows for a matrix
                    of side D (4 times as many at update 0), at most 2 class pairs per row, fed at updates 0, 8, 16, 32, ... and
                    then every max(1/2, 2 x matrix passes of a feed) passes; diagonal shape: exact at the table, free
                    shapes: all the D = (K-1) d coordinates if dense and D <= 1024; else the d coordinates of each class
                    if dense and d <= 512; else the diagonal
    W_{t+1}  = W_t - S_t,  S_t = lr (V_hat_k + lam I)^(-p) m_hat_t,   p = 1 - psi/2 in the matrix shapes, 1/2 (Adam's)
                    in the diagonal shape; psi = 1 - (mean |x|^2)^2 / mean |x|^4
    and round(128 psi/2) importance refreshes of table entries per update, taken out of the batch.
    Matrix shapes, two safeguards: lr is at most 1; at the end of a round, nu = <G, P(V) G>, G = Gbar + lam W (off the table,
    free): when nu exceeds 3 times its smallest value so far and has not halved since the round before, lr <- lr/2.

CHANGE SINCE th_log: the two safeguards only. th_log diverged for a while on 5 of 10 seeds of mushrooms at the step that
the tuning seeds select (its cost is flat in lr up to the edge of stability); on seeds 0 to 7 the safeguards make every
seed reach at 4 times the best lr on mushrooms, shuttle and phishing.

WHY THE LOGARITHM (note paper/adam/notes/v3_thinned.md, Section 2): when the error falls by a factor rho per round, a row
of age T weighs a_i rho^-T in the error of the table mean, so the age that balances the rows is 1 + log(1/a_i)/log(1/rho).
The constant 2 (rho = 0.14) is the only constant that thinning adds; 1 and 3 were compared on these datasets.

One tuned hyperparameter: lr (log box centred on 0.3). Default rule: 0.09 * 2^psi in the matrix shapes (the rule of
acc_ms_gate), 0.4 in the diagonal shape. Plain minibatch Adam: _th_three.PLAIN_ADAM (same iterates as adam.py).
Constants ADJUSTED ON THE STAGE A DATASETS by this lineage (seeds below 10): L = 2, the curvature rows min(8 D, max(2 D, n/16))
(merge_simple: 8 D: too expensive when n is small; 2 D alone fails on w8a), the factor 3 of the halving test, the centre of the box. All others are those of the lineages named above.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _th_three  # noqa: E402

FIXED = {"estimator": "visit", "second": "curv", "shape": "auto", "full_max": 1024, "block_max": 512, "expo": "psi",
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "schedule": "const", "gauge": True, "gate": True,
         "rows": 0, "rows_mult": 8.0, "rows_frac": 16.0, "rows_lo": 2.0, "rows0_mult": 4.0, "row_share": 0.5, "pairs": 2, "law_lip": 1.0,
         "first": 8, "growth": 2.0, "cap": 0.5, "cost_mult": 2.0, "floor": 0.5, "clip": None, "lr_max": 1.0, "halve": 3.0,
         "imp": "psi", "imp_law": 0.9,
         "thin": 1.0, "thin_law": "log", "thin_floor": 2.0, "thin_w": "none", "thin_draw": "credit",
         "thin_src": "table", "thin_from": 1, "thin_cap": 1.0, "thin_pow": 1.0}


def _default(prob):
    if prob.sparse or ((prob.K - 1) * prob.d > FIXED["full_max"] and prob.d > FIXED["block_max"]):
        return {"lr": 0.4}
    r2 = prob.feature_stats()[0]
    return {"lr": 0.09 * 2.0 ** (1.0 - float(r2.mean()) ** 2 / float((r2 * r2).mean()))}


SPEC = {
    "name": "th_log2",
    "hypers": {"lr": {"center": 0.3, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "development method of the study (protocol, Amendments 4 to 7), lineage thinned; built on the engines of "
              "the lineages merge_simple, design_adam_curv, cheapcurv, design_adam_sparse and accel; Adam: Kingma and "
              "Ba, arXiv:1412.6980v9, Algorithm 1, page 2 (as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _th_three.run_msi(prob, cfg, seed, rec, FIXED)
