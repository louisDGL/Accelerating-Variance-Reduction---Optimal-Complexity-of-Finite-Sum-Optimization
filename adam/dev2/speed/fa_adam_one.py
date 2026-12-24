"""fa_adam_one (lineage speed, second round, label strict): ms_adam_one_v2 of the lineage merge_strict on a fast engine
(`_fa_one.py`), with a stated rule for the batch size. AT b = 128 IT IS ms_adam_one_v2: same iterates up to rounding,
same charges (checked on the 13 datasets of stage A: note paper/adam/notes/v3_speed.md). Development method: every
figure on the stage A datasets is a development result.

    g_t      table of residuals that starts empty, next block of a fresh permutation per pass, correction weighted by
             the unvisited fraction of the pass; min(32, n/(4b)) plain minibatch steps first; dense data with d <= 512:
             a share psi/2 of the batch drawn by importance (curvature x squared norm), importance weights
    m_t    = beta1 m_{t-1} + (1 - beta1) g_t, bias-corrected, beta1 = 0.9 at b = 128
    V_k    = beta2 V_{k-1} + (1 - beta2) S_k, bias-corrected. Dense data, d <= 512: S = the second moment of the
             per-sample gradient with the label drawn from the model (Hessian), full matrix if (K-1) d <= 512, else a
             Kronecker product, beta2 = 0.5 per feed, fed at updates 0, 8, 16, 32, ... and every half pass, on
             max(1024, 8 per dimension) rows. Otherwise: the diagonal of the observed second moment over the table,
             beta2 = 0.99, fed at every update
    W_{t+1} = W_t - c_t lr (V_hat + lam I)^(-p) m_hat_t, p = 1 - psi/2, c_t the clipping of the step (matrix);
             W_t - lr m_hat_t / (sqrt(V_hat) + eps_t), eps_t relative (diagonal)

THE RULE FOR b (it changes nothing at b = 128): beta1 = 0.9 ** (b / 128), so that the first moment keeps its memory in
rows; the centre and the default of lr are proportional to b; the importance law is refreshed max(4, 20 * 128 / b)
times per pass; the shape rule d <= 512 does not move with b; the first feed of V comes after at most half a pass.
Decided while looking at the stage A datasets (registered procedure in the private copy of the lineage: tuning scores
on seeds 0 and 1; the ten-seed medians were seen as well).

One tuned hyperparameter: lr, log box centred on 0.1 b/128 (matrix) or 0.4 b/128 (diagonal). Default rule:
0.03 * 2^psi * b/128, or 0.4 * b/128. The other constants are those of ms_adam_one_v2, whose docstring says where each
comes from. What survives of Adam: the three recurrences, beta1 = 0.9 and the bias corrections; the exponent is
between 1/2 and 1 in the matrix shape. Plain minibatch Adam is the setting _fa_one.PLAIN_ADAM (checked against
adam.py: note paper/adam/notes/v3_speed.md)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _fa_one  # noqa: E402

DMAX_MULT = 4.0
FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "rule", "dmax_mult": DMAX_MULT,
         "exponent": "psi", "beta1": 0.9, "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma",
         "damp_rel": False, "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8,
         "refresh_growth": 2.0, "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4,
         "burn_lr": 1.0, "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh",
         "rrw": True, "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5,
         # the curvature feed of the lineage cheapcurv (the switches of cc_curv_edge)
         "pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
         # the diagonal shape
         "diag_src": "table", "second_diag": "fisher", "exponent_diag": 0.5, "beta2_diag": 0.99, "eps_rel": 1.0,
         "imp_share_diag": 0.0, "beta1_law": "passes", "law_per_pass": "2560/b"}


def _matrix_shape(prob):
    """The shape rule of the engine: a matrix second moment iff the data are dense and d <= 4 b."""
    return (not prob.sparse) and prob.d <= DMAX_MULT * 128


def _center(prob):
    return (0.1 if _matrix_shape(prob) else 0.4) * prob.b / 128.0


def _default(prob):
    """Matrix shape: lr = 0.03 * 2^psi, psi = 1 - (mean |x|^2)^2 / mean |x|^4 (prob.feature_stats: no gradient
    charge); diagonal shape: lr = 0.4."""
    if not _matrix_shape(prob):
        return {"lr": 0.4 * prob.b / 128.0}
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0
    return {"lr": 0.03 * 2.0 ** psi * prob.b / 128.0}


SPEC = {
    "name": "fa_adam_one",
    "hypers": {"lr": {"center": _center, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "lineage speed: ms_adam_one_v2 on a fast engine, with a rule for the batch size (no effect at b = 128); second-round development method of the study (protocol, Amendments 4 to 6), merged by the lineage "
              "merge_strict from adam_curv_psi (design_adam_curv), cc_curv_edge (cheapcurv) and adam_visit "
              "(design_adam_sparse); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _fa_one.run_ms(prob, cfg, seed, rec, FIXED)
