"""Table-fed Adam whose second moment is the Fisher matrix, fourth version (lineage design_adam_matrix).

DEVELOPMENT METHOD (protocol, Amendments 4 to 6): designed on the stage A datasets; every figure it obtains on them
is a development result. Engine: adam/bench/methods/_am_fis4.py (switches documented there; its DEFAULTS are plain
minibatch Adam, the arithmetic of adam.py).

One estimator and one first moment for all data; the SHAPE of the second moment is the largest one that fits:
  K d <= 1024 and K > 2   one K d x K d matrix: the full Fisher matrix (the Hessian of the data term);
  otherwise, dense data   K class blocks of size d x d (one d x d matrix for K = 2, where it is the full matrix);
  sparse data             the diagonal of the Fisher matrix (K x d numbers).

The three recurrences (K x d parameter W, t = 1, 2, ...):
  g_t   the table estimator from the first update, on a table R of the n x K residuals that starts at zero (no pass
        before the first update). A batch is b_perm rows of a fresh permutation of the rows per pass plus b_imp
        independent draws from p_i = 0.1/n + 0.9 a_i/sum(a), a_i = (kappa_i + mean(kappa)) |x_i|^2,
        kappa_i = 1 - |p_i|^2 at the table point of row i; b_imp = round(b psi/2), psi = 1 - (mean |x|^2)^2/mean |x|^4
        (0 for rows of equal norm), and b_imp = 0 when that is below b/4 (psi < 1/2); b_perm = b - b_imp.
          g_t = Gbar + lam W + (1/|B|) sum_{j in B} (new_j - old_j) x_j^T / (n Q_j),
        Q_j = (b_perm/b) 1[j not yet visited in this pass]/(rows not yet visited) + (b_imp/b) p_j: the density of the
        mixture sampled (with b_imp = 0 the weight is the share of the pass that is left, 1 - pos/n).
  m_t = beta1 m_{t-1} + (1 - beta1) g_t,   beta1 = 0.9, bias-corrected (Adam's, unchanged).
  V_t = beta2 V_{t-1} + (1 - beta2) S_t on the updates where S_t is computed (V_t = V_{t-1} otherwise).
        Matrix shapes: S_t = the Fisher statistic of b rows, sum_i w_i (diag(p_i) - p_i p_i^T) (x) x_i x_i^T (full
        matrix, fed in the edge form with one sampled pair of classes per row: at most b/n matrix passes), or its
        class blocks sum_i w_i 2 p_ik (1 - p_ik) x_i x_i^T (an upper bound; K b/n matrix passes). Rows: those of the
        current batch during the first pass (with their weights 1/(n Q_j)); afterwards b draws from the table
        with probability proportional to w_i (|x_i|^2 + mean |x|^2), w_i the curvature weight of the row (kappa_i,
        or 2 p_ik (1 - p_ik) for block k), each weighted by the inverse of its probability (unbiased; for rows of
        equal norm: draws in proportion to w_i). V_0: the same statistic at W_0 = 0 on min(n, 10 d) rows. Memory: R = min(10 D, 0.1 n / (number of
        matrices)) rows, D = d or (K - 1) d (full matrix); beta2 = max(0.5, 1 - b/R); S_t computed at updates
        spaced geometrically (ratio 1.2), at most min(n/(2b), n/R) apart. Plus the scalar
        s_t = 0.9 s_{t-1} + 0.1 <g_t, P_t g_t>, bias-corrected.
        Diagonal shape (sparse data): S_t = the exact diagonal of the Hessian at the table points,
        (1/n) sum_i p_ik (1 - p_ik) x_ij^2 + lam, kept up to date with every row written (no charge), at every
        update, same rule for beta2.
  step  Matrix shapes: P_t = (V_t + delta I)^-1 (EXPONENT 1, not 1/2), delta = lam + rho * (mean eigenvalue of V_t);
        W_{t+1} = W_t - lr_t * min(1, <mhat, P mhat>/shat) / sqrt(1 + shat/tau^2) * mhat P_t, tau = 1;
        lr_t = lr / (1 + 5 s), s = share of the current permutation pass already made (restarted at each pass).
        Diagonal shape: W_{t+1} = W_t - lr * mhat / (sqrt(vhat) + rho * mean(sqrt(vhat))) (Adam's exponent 1/2,
        constant step).
        Every step is projected on 1^T S = 0.
Charges: passes through prob.residuals only (one gradient per distinct row of a batch); matrix passes through
prob.weighted_gram only. No charge and no feature access: prob.probabilities; no charge: prob.backproject (squared
features for the diagonal), prob.feature_stats (row norms, column mean squares; their time is counted).

Tuned (two): rho (damping, in units of the mean of the second moment) and lr. Default rule: rho = 0.125, lr = 0.5.

Label claimed: strict in the sense of A5.1 (the three recurrences are kept: m_t is Adam's, V_t is an exponential
average, the step is eta_t P(V_t) m_t; the engine's DEFAULTS are plain Adam, checked against adam.py). Said plainly:
on dense data what is averaged is the Fisher matrix (here the Hessian), not squared gradients, and it enters with
exponent 1, so the step is a damped subsampled Newton step on a table estimator, with Adam's first moment and Adam's
ratio as a scalar factor; Adam's square root does not survive there. On sparse data the method is Adam (exponent
1/2, constant step) on the table estimator with the exact Fisher diagonal as second moment.
Taken from other lineages, as they are: the batch law and its constants (adam_curv_psi, design_adam_curv), the edge
form of the Fisher matrix (cheapcurv), the table that starts at zero with visit weights (adam_visit,
design_adam_sparse; adam_curv_psi).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _am_fis4  # noqa: E402

FIXED = {"est": "zero", "order": "rr", "shape": "kron", "stat": "fisher", "expo": 1.0, "beta1": 0.9, "beta2": "rule",
         "win_rows": 10.0, "beta2_min": 0.5, "bias": True, "sched": "two", "T0": 0.0,
         "gauge": True, "growth": 1.2, "cap_passes": 0.5, "lag": 1.0, "short": True, "init_rows": 10, "tau": 1.0,
         "cls": "blocks", "beta2s": 0.9, "snr": True, "permw": True, "taylor": False, "tabw": True, "fast": True,
         "restart": 0.2, "share": 0.1, "imp_share": 0.5, "law_floor": 0.1, "law_lip": 1.0, "full_max": 1024,
         "vlaw": "norm", "imp_unvis": False, "imp_min": 0.25, "dfloor": 0.0, "eps_rel": False}
# sparse data: the diagonal shape (what differs from FIXED, and only that)
SPARSE = dict(FIXED, shape="diag", stat="tfisher", expo=0.5, eps_rel=True, restart=0.0, cls="max", init_rows=0,
              tabw=False, vlaw=False)

SPEC = {
    "name": "am_fisher4",
    "hypers": {"rho": {"center": 0.35, "kind": "log", "ratio": 8.0},
               "lr": {"center": 0.7, "kind": "log", "ratio": 2.0}},
    "fixed": FIXED,
    "default": lambda prob: {"rho": 0.125, "lr": 0.5},
    "source": "second-round design of the study (paper/adam/notes/v2_design_adam_matrix.md), engine _am_fis4.py; Adam: "
              "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (read for adam.py); not a published method",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _am_fis4.run_amat(prob, cfg, seed, rec, SPARSE if prob.sparse else FIXED)
