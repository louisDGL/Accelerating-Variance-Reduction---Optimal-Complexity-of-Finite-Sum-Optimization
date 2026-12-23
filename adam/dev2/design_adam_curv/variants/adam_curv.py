"""adam_curv (second round, development): Adam whose second moment is fed by curvature. Engine: _curv.py (its
docstring defines every switch). The three recurrences of Adam (Kingma and Ba, arXiv:1412.6980, Algorithm 1) as
this file sets them:

    m_t = 0.9 m_{t-1} + 0.1 g_t, bias-corrected            g_t: SAGA table estimator on a table that starts empty
                                                           (32 plain minibatch steps first), batches made of a
                                                           permutation part and an importance part
    V_k = 0.5 V_{k-1} + 0.5 S_k, bias-corrected            S_k: the model-label second moment of the per-sample
                                                           gradient (Fisher matrix = Hessian of the loss) on
                                                           sampled rows at the current iterate, as a matrix
                                                           (full on the gauge subspace if (K-1) d <= 512, else
                                                           A (x) B); fed at updates 0, 8, 16, 32, ... and at least
                                                           every half pass, not at every update
    W_{t+1} = W_t - c_t lr (V_hat_k + lam I)^(-1) m_hat_t  exponent 1 (not 1/2), no eps; c_t <= 1 shortens the step
                                                           to a root-mean-square change of the logits of 1

One tuned hyperparameter: lr. Default rule: lr = 0.03.

Constants, the same on every dataset. From Adam: beta1 = 0.9, bias corrections. Chosen during the development on
seed 0 of the stage A datasets (so adjusted while looking at them): beta2 = 0.5 per refresh; refresh at updates 0,
8, 16, 32, ... (growth 2) and at least every half pass; 1024 curvature rows or 8 per dimension of the matrix (4
times as many at update 0); full matrix up to dimension 512; clipping radius 1; burn-in of min(32, n/(4b)) steps with
step min(1, 3 lr); importance share of the batch 0.5 psi; floor 0.1 and curvature offset 1 of the sampling law;
floor of the diagonal of V at 0.5 times the exact table diagonal; damping 0 (the values 0.003 to 0.03 were tried
and removed). The centre of the search box and the default, 0.03, were chosen on the same runs.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _curv  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": 1.0,
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5}

SPEC = {
    "name": "adam_curv",
    "hypers": {"lr": {"center": 0.03, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.03},
    "source": "second-round development method of the study (protocol, Amendments 4 and 5); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _curv.run_curv(prob, cfg, seed, rec, FIXED)
