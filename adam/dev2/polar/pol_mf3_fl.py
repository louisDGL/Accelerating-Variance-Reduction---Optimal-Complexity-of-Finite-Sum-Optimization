"""pol_mf3_fl (second round, lineage "polar", development): pol_mf3_psig (submission 1223-232628) with ONE
change: a LINEAR FLOOR of the step length in the matrix shapes (floor_gain = 0.01, see "Floor" below). As
pol_mf3_psig it is the method mf_merge3 of the lineage merge_free
(submission 1223-225911, the union of cc_curv_edge and adam_visit under one shape rule) with, in its
matrix shapes only, the clipped linear step replaced by the NORMALIZED POLAR step of the lineage polar. Label:
BROAD. Engine: _pol_mf3.py (= _mf_engine3.py plus the switch `form` and the value "rows" of beta1; with form "clip"
and beta1 = 0.9 it gives the iterates of mf_merge3: check work/check_mf3.py of the lineage).

What it keeps of Adam and what it does not, in one sentence: it keeps the first-moment exponential average
(beta1 = 0.9 in the diagonal shape; beta1 = 1 - 1/(K-1) in the matrix shapes, which is 0, no first moment, for two
classes) and the second-moment exponential average V of mf_merge3 in its three shapes, and in the matrix shapes it
leaves Adam's step W - eta P(V) m: there the step is the polar factor of the whitened first moment, mapped back and
given a prescribed length on a geometric cooldown (a second moment without memory, beta2 = 0, stacked on the
metric V; Muon's step in the metric V). In the diagonal shape (sparse data, or d > 512) it IS mf_merge3, unchanged.

Shape rule of mf_merge3, unchanged: "full" if dense and (K-1) d <= 512 (edge form of the curvature when K > 2),
"kron" if dense and d <= 512, else "diag".
Matrix shapes:
    Z_t      = (V_hat + lam I)^(-p/2) m_hat_t as a (K-1) x d matrix on the gauge subspace, p = 1 - psi/2
    U_t      = polar factor of Z_t;  P_t = (V_hat + lam I)^(-p/2) U_t
    W_(t+1)  = W_t - L_t P_t / |P_t|_Sigma,   |P|_Sigma^2 = trace(P Sigma P^T),
    L_t      = max(lr q^(passes), min(0.01 |N_t|_Sigma, lr)),   N_t = (V_hat + lam I)^(-p) m_hat_t
  Floor: the step changes the logits by lr q^(passes) in root mean square over the rows, whatever the gradient, but
  never by less than the LINEAR step of gain 0.01 would (itself never longer than lr). Reason: the registered tuning
  on two seeds selects the fastest cooldown that reaches 1e-6 on them, and without the floor some other seeds
  freeze above 1e-6 and most freeze above 1e-9; with it the tail is a linear step in the same direction. The gain
  0.01 was chosen among 0.005, 0.01, 0.02 on eight seeds used for nothing else (2 to 9) of nine stage A datasets
  (work/robust.py of the lineage): protein is the only one of them where the floor changes the count of seeds that
  reach 1e-9 (1 of 8 without, 8 of 8 with) and where it costs at 1e-6 (median 10.84 without, 11.82 with 0.01).
  (K = 2: U_t = Z_t/|Z_t|, the step is the normalized preconditioned first moment.) Everything else (table estimator,
  batches, curvature rows, refresh clock, exponent rule, burn-in with its clipped linear steps) is mf_merge3's.
Diagonal shape: mf_merge3 (adam_visit with eps_rel = 1), constant step lr; q is NOT used there.

Tuned (two): lr (matrix shapes: the root-mean-square change of the logits per update at the start, log box centred
on 0.08; diagonal shape: the step of mf_merge3, centred on 0.4) and q (cooldown per pass of the matrix shapes, box
centred on 0.5 through 1 - q with coarse ratio 1.6: 0.6875, 0.5, 0.2; without effect in the diagonal shape, where
the registered procedure therefore tries 8 values of lr instead of 24).
Default rule: matrix shapes lr = 0.16 * 4^(psi^8), q = 0.3 + 0.4 psi (FITTED on the grids of the tuning seeds of
ten stage A datasets with the Kronecker engine of the lineage, not rechecked with this engine); diagonal shape
lr = 0.4 (mf_merge3's).

Constants, the same on every dataset: those of mf_merge3 (see its file; all the non-Adam ones were adjusted on the
stage A datasets by their lineages), and, chosen by the lineage polar on the tuning seeds 0 and 1 of the dense stage
A datasets (so ADJUSTED WHILE LOOKING AT THESE DATASETS): the form "polar_sig", the rule beta1 = 1 - 1/(K-1) of the
matrix shapes, the centres of the box, and the floor gain 0.01 (on seeds 2 to 9).
Charged: as mf_merge3 (gradients of batches and curvature rows; every weighted Gram matrix as rows/n matrix
passes). Not charged: back-projections, eigendecompositions, the SVD of the (K-1) x d whitened first moment (their
time is in the loop seconds).
Determinism: a function of the seed on one machine; the polar step amplifies rounding differences between
processor classes (measured on shuttle with the Kronecker engine: up to two passes on the same seed).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))
import _pol_mf3 as _mf_engine  # noqa: E402

DIM_MAX = 512
MATRIX = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": "psi",
          "beta1": "rows", "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
          "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
          "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
          "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
          "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
          "imp_share": 0.5,
          "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
          "form": "polar_sig", "floor_gain": 0.01}
DIAG = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
        "bias": True, "vmax": False, "eps": 0.0, "eps_rel": 1.0, "eps_anchor": "running", "gauge": True,
        "sched": "geo", "rho_pow": 1.0}
FIXED = {"dim_max": DIM_MAX, "matrix": MATRIX, "diag": DIAG}


def _center(prob):
    return 0.4 if _mf_engine.shape_rule(prob, DIM_MAX) == "diag" else 0.08


def _default(prob):
    """Diagonal shape: lr = 0.4 (q unused). Matrix shapes: lr = 0.16 * 4^(psi^8), q = 0.3 + 0.4 psi."""
    if _mf_engine.shape_rule(prob, DIM_MAX) == "diag":
        return {"lr": 0.4, "q": 0.5}
    psi = _mf_engine.psi_of(prob)
    return {"lr": 0.16 * 4.0 ** (psi ** 8), "q": 0.3 + 0.4 * psi}


SPEC = {
    "name": "pol_mf3_fl",
    "hypers": {"lr": {"center": _center, "kind": "log"}, "q": {"center": 0.5, "kind": "log1m", "ratio": 1.6}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), label broad: mf_merge3 "
              "of the lineage merge_free (cc_curv_edge of cheapcurv + adam_visit of design_adam_sparse, on "
              "adam_curv_psi of design_adam_curv) with the normalized polar step of the lineage polar in the matrix "
              "shapes; Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2 (as cited by adam.py; not "
              "reopened by this lineage)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _mf_engine.run_mf(prob, cfg, seed, rec, FIXED)
