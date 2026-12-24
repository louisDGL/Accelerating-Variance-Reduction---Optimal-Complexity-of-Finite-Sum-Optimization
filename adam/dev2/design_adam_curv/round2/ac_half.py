"""ac_half (second round, lineage design_adam_curv, round 2 of the lineage; label strict): Adam whose second moment is
fed by curvature, in the richest shape the data afford (full matrix, Kronecker pair or diagonal), WITH ADAM'S OWN
EXPONENT 1/2 IN EVERY SHAPE. Successor of adam_curv_psi: its exponent rule p = 1 - psi/2 is gone. Engine:
_ac_curv2.py (its docstring defines every switch). Development method: every figure on the stage A datasets is a
development result (protocol, A4.2).

The three recurrences of Adam (Kingma and Ba, arXiv:1412.6980, Algorithm 1) as this file sets them:

    m_t = 0.9 m_{t-1} + 0.1 g_t, bias-corrected            g_t: SAGA table estimator on a table that starts empty
                                                           (min(32, n/(4b)) plain minibatch steps first), on the
                                                           next rows of a fresh permutation per pass, the correction
                                                           weighted by the fraction of the rows not yet visited;
                                                           when psi >= 1/2, round(b psi/2) rows of the batch are
                                                           drawn by importance (curvature times squared norm) and
                                                           every row is weighted by the density of the mixture
    V_k = 0.5 V_{k-1} + 0.5 S_k, bias-corrected            S_k: ONE statistic in every shape, the second moment of
                                                           the per-sample gradient with the label drawn from the
                                                           model (Fisher matrix = Hessian of the loss); fed at
                                                           updates 0, 8, 16, 32, ... and at least every half pass
        shape rule (on K, d and the density only), with side = 512:
        FULL      (K-1) d <= side, dense data: the matrix on the gauge subspace, from sampled rows at the current
                  iterate, in the edge form of the lineage cheapcurv (at most 2 class pairs per row);
        KRONECKER d <= side < (K-1) d, dense data: A (x) B, one Gram matrix per feed;
        DIAGONAL  sparse data, or d > side: the exact diagonal of the same statistic over the table,
                  Dg_kj = (1/n) sum_i p_ik (1 - p_ik) x_ij^2 (kept up to date for free with the rows written);
    W_{t+1} = W_t - c_t lr P(V_hat_k) m_hat_t              exponent 1/2 everywhere:
        FULL, KRONECKER: P = (V_hat + lam I)^(-1/2) (the matrix inverse square root); c_t <= 1 shortens the step to
                  a root-mean-square change of the logits of 1;
        DIAGONAL: P = (2 V_hat + lam)^(-1/2) entrywise, then the projection on the gauge subspace; c_t = 1.
        No eps anywhere: the ridge lam stands in the denominator.
    psi = 1 - (mean |x|^2)^2 / mean |x|^4, the dispersion of the squared row norms (prob.feature_stats: no charge).

ONE tuned hyperparameter: lr (log box centred on 0.1, every shape). Default rule: lr = 0.085 (full, Kronecker),
0.25 (diagonal).

What survives of Adam in the selected configurations: the three recurrences, beta1 = 0.9, both bias corrections,
THE EXPONENT 1/2, and in the diagonal shape a diagonal V. What is not Adam's: g_t (a table estimator); S (a
curvature statistic, not the square of g_t); V is fed about twice per pass (beta2 = 0.5 per feed: it is frozen
between two feeds) and is a matrix when a matrix of side at most 512 holds it; no eps. Plain minibatch Adam is the
setting _ac_curv2.ADAM of the switches (checked against adam.py: note v2_design_adam_curv.md, Section 13).

What changed from adam_curv_psi, and where each change comes from:
  1. the exponent rule p = 1 - psi/2 (fitted on ten datasets, refuted on mnist) is replaced by Adam's 1/2. Nothing
     is fitted in it; the choice between the constants 1/2, 3/4 and 1 was still made while looking at these
     datasets (registered sweeps of round 1, tuning-seed grids of round 2).
  2. the diagonal shape and the shape rule (sparse data, mnist). The threshold d <= 512 = full_max is the constant
     of adam_curv_psi used a second time; it separates protein (d = 356) from mnist (d = 784): ADJUSTED WHILE
     LOOKING AT THESE DATASETS (the lineage merge_strict uses the same threshold, written 4 b).
  3. the edge form of the full matrix (pairs = 2): lineage cheapcurv, engine _cc_curv.py, unchanged.
  4. the importance part of the batch only when psi >= 1/2 (it was round(b psi/2) rows for every psi): ADJUSTED
     WHILE LOOKING AT THESE DATASETS (with 7 importance rows of 128 the diagonal shape does not reach 1e-6 on mnist
     in 30 passes; with 8 the exponent 1/2 does not reach on protein in 40 passes and reaches at 22.9 without
     them, tuning seeds).
Other constants: those of adam_curv_psi (its file lists them and says which were adjusted on the stage A datasets).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _ac_curv2  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "auto", "exponent": 0.5,
         "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5, "imp_min": 0.5,
         "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
         "auto_diag": True, "diag_p": 0.5, "diag_clock": "refresh", "diag_beta2": None, "diag_imp": True,
         "diag_damp": 0.0}


def _diagonal(prob):
    """The shape rule of the engine, read for the default: diagonal when the data are sparse or d > full_max."""
    return bool(prob.sparse or prob.d > FIXED["full_max"])


def _default(prob):
    """lr = 0.085 in the matrix shapes, 0.25 in the diagonal shape (inside the range of lr that reach 1e-6 on both
    tuning seeds on every dataset tried with that shape: tuning-seed grids of ratio 2)."""
    return {"lr": 0.25 if _diagonal(prob) else 0.085}


SPEC = {
    "name": "ac_half",
    "hypers": {"lr": {"center": 0.1, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), successor of "
              "adam_curv_psi (lineage design_adam_curv) with the edge form of the lineage cheapcurv; Adam: Kingma "
              "and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _ac_curv2.run_curv(prob, cfg, seed, rec, FIXED)
