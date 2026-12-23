"""Table-fed Adam with a matrix second moment read as a Fisher statistic, second version (lineage design_adam_matrix).

DEVELOPMENT METHOD (protocol, Amendments 4 to 6): designed on the stage A datasets; every figure it obtains on them
is a development result. Engine: adam/bench/methods/_am_fis2.py (switches documented there; its DEFAULTS are plain
minibatch Adam, the arithmetic of adam.py). It is table_adam_fisher (engine _amat.py) with two changes:

  batch law   after the first pass a batch is b_perm rows of the permutation plus b_imp independent draws from
        p_i = 0.1/n + 0.9 a_i/sum(a), a_i = (kappa_i + mean(kappa)) |x_i|^2, kappa_i = 1 - |p_i|^2 at the table point;
        b_imp = round(b psi/2), psi = 1 - (mean |x|^2)^2/mean |x|^4; each draw weighted by 1/(n Q_j), Q_j the density
        of the mixture sampled. Law and constants of adam_curv_psi (lineage design_adam_curv), taken as they are.
  shape of V  K > 2 and K d <= 1024: ONE K d x K d matrix, exponential average of the full Fisher matrix (the Hessian
        of the data term), fed in the edge form of the lineage cheapcurv with one sampled pair of classes per row
        (at most b/n matrix passes per feed); otherwise as before: one d x d matrix (K = 2) or K class blocks.

The three recurrences (K x d parameter W, t = 1, 2, ...):
  g_t   first pass (the table R of the n x K residuals is being filled, batches = b_perm rows of the permutation):
        the minibatch gradient of F, as in Adam. Afterwards the table estimator
          g_t = Gbar + lam W + (1/|B|) sum_{j in B} (new_j - old_j) x_j^T / (n Q_j)
        (with b_imp = 0: the weight (1 - pos/n) of table_adam_fisher).
  m_t = beta1 m_{t-1} + (1 - beta1) g_t,   beta1 = 0.9, bias-corrected.
  V_t = (A_t, s_t): A_t = beta2 A_{t-1} + (1 - beta2) S_t on the updates where S_t is computed; S_t = the Fisher
        statistic above on b rows (first pass: the current batch; then rows drawn from the table in proportion to
        their curvature weight); A_0: the same at W_0 = 0 on min(n, 10 d) rows. Memory: R = min(10 D, 0.1 n / (number
        of matrices)) rows, D = d or (K - 1) d (full matrix); beta2 = max(0.5, 1 - b/R); S_t computed at updates
        spaced geometrically (ratio 1.2), at most min(n/(2b), n/R) apart.
        s_t = 0.9 s_{t-1} + 0.1 <g_t, P_t g_t>, bias-corrected (a scalar).
  step  P_t = (A_t + delta I)^-1 (exponent 1, not 1/2), delta = lam + rho * (mean eigenvalue of A_t);
        W_{t+1} = W_t - lr_t * min(1, <mhat, P mhat>/shat) / sqrt(1 + shat/tau^2) * mhat P_t, projected on 1^T S = 0;
        lr_t = 1/(1 + t/8) in the first pass; afterwards lr / (1 + 5 s), s = fraction of the current permutation
        pass already made (a harmonic decay to lr/6, restarted at each pass).
Charges: passes through prob.residuals only (one gradient per distinct row of a batch; no pass before the first
update); matrix passes through prob.weighted_gram only.

Tuned (two): rho and lr. Default rule: rho = 0.125, lr = 0.5.
Label claimed: strict in the sense of A5.1 (the three recurrences are kept: m_t is Adam's, V_t is an exponential
average, the step is eta_t P(V_t) m_t; the engine's DEFAULTS are plain Adam, checked against adam.py). Said plainly:
what is averaged is the Fisher matrix (here the Hessian), not squared gradients, and it enters with exponent 1, so
the step is a damped subsampled Newton step on a table estimator, with Adam's first moment and Adam's ratio as a
scalar factor. Adam's square root does not survive.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _am_fis2  # noqa: E402

FIXED = {"est": "lazy", "order": "rr", "shape": "kron", "stat": "fisher", "expo": 1.0, "beta1": 0.9, "beta2": "rule",
         "win_rows": 10.0, "beta2_min": 0.5, "bias": True, "sched": "two", "lr1": 1.0, "t0_updates": 8.0, "T0": 0.0,
         "gauge": True, "growth": 1.2, "cap_passes": 0.5, "lag": 1.0, "short": True, "init_rows": 10, "tau": 1.0,
         "cls": "blocks", "beta2s": 0.9, "snr": True, "permw": True, "taylor": False, "tabw": True, "fast": True,
         "restart": 0.2, "share": 0.1, "imp_share": 0.5, "law_floor": 0.1, "law_lip": 1.0, "full_max": 1024}

SPEC = {
    "name": "am_fisher2",
    "hypers": {"rho": {"center": 0.35, "kind": "log", "ratio": 8.0},
               "lr": {"center": 0.7, "kind": "log", "ratio": 2.0}},
    "fixed": FIXED,
    "default": lambda prob: {"rho": 0.125, "lr": 0.5},
    "source": "second-round design of the study (paper/adam/notes/v2_design_adam_matrix.md), engine _am_fis2.py; Adam: "
              "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (read for adam.py); not a published method",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _am_fis2.run_amat(prob, cfg, seed, rec, FIXED)
