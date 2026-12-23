"""sf_visit_auto: adam_visit (design_adam_sparse: Adam fed by a reshuffled table with visit weights, second moment
read off the table) with ITS STEP SET BY A LAW instead of a tuned learning rate. Lineage stepfree, second round of
the Adam study (protocol, Amendments 4 to 6), 23 Dec 2026. Every figure obtained with it on the stage A datasets is
a development result. Note: paper/adam/notes/v2_stepfree.md. Engine: _sf_eng.py (its setting PLAIN is adam.py to
the last bit, its setting VISIT with law "const" is the engine of adam_visit to the last bit: work/check_sf.py);
laws: _sf_law.py.

The three recurrences (Kingma and Ba, Algorithm 1), with what is changed:

    g_t = Gbar_t + lam W_t + rho_t (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T     [adam_visit's estimator]
    m_t = 0.9 m_{t-1} + 0.1 g_t                                                        [Adam's]
    V_t = 0.99 V_{t-1} + 0.01 S_t,  S_t = table second moment (Fisher diagonal)        [adam_visit's]
    W_{t+1} = W_t - eta_t gauge( m^_t / (sqrt(V^_t) + eps_t) ),  eps_t = sqrt(mean of V^_t over its positive entries)
    eta_t = c * boost_t / ( lam_t / 8  +  Lrow_t / (0.8 b) )                           [NEW: the law of eta_t]

with P_t = 1/(sqrt(V^_t) + eps_t) the diagonal preconditioner of the step and
  lam_t   the largest eigenvalue of P_t H_batch(W_t), tracked by a power iteration: one Hessian-vector product on the
          batch of the step every 16 updates (6 at the first update), each CHARGED as |B_t| gradients
          (prob.hess_vec_residuals), geometric running mean (0.8) of the Rayleigh quotients;
  Lrow_t  pbar_t * max_i h(p_i) |x_i|^2: the largest per-sample smoothness, read off the table at no charge every
          eighth of a pass (p_i: the probabilities stored in the table; h(p) = min(max_k p_k, 1 - sum_k p_k^2), an
          upper bound of the top eigenvalue of diag(p) - p p^T; |x_i|^2 from prob.feature_stats(); pbar_t: the mean
          of P_t weighted by the share of each feature in the mean squared row norm);
  boost_t in [1, 4], moved once per update by  log boost += (b/n) clip(log snr_t, -1, 1), where
          snr_t = 19 M_t / S_t - 1 is the signal-to-noise ratio of the momentum: S_t the running mean (0.95) of the
          variance of the table correction of the batch, measured inside the batch with one squared back-projection
          (no charge), M_t the running mean of |m^_t|^2_P, and 19 = (1 + beta1)/(1 - beta1) the value of S/M for a
          momentum made of noise alone. The step is raised (by at most e per pass) while the momentum is mostly
          signal, and returns to the base law when it is mostly noise.

Which of Adam's recurrences survive: all three, beta1 = 0.9, beta2 = 0.99, exponent 1/2, bias corrections; V is not
frozen. What is not Adam's: g_t, S_t, the rule for eps, the gauge projection (all four: adam_visit's), and the law
of eta_t (this file). The step is not constant and is not a cooldown: it follows the curvature seen through P_t.

Tuned (ONE): c, a multiplier of the law (log box centred on 1). Default rule: c = 1: NO tuned hyperparameter.
Constants, the same on every dataset. From Adam / adam_visit: beta1, beta2 (adam_visit's 0.99), eps_rel = 1 (the
centre of adam_visit's box, here fixed). ADJUSTED ON THESE DATASETS (grids on the seeds 0 and 1 of nine stage A
datasets, note Section 3): 8 (curvature term), 0.8 (row term), the largest boost 4, the snr target 1 and the gain 1
per pass. Chosen without a scan: a product every 16 updates, 6 at the start, the running means 0.8 and 0.95, the
refresh of Lrow every eighth of a pass.
Charged: |B_t| gradients per update plus |B_t| per Hessian-vector product (about 1/16 more passes); no matrix pass.
Memory: adam_visit's (n K + 4 K d) plus two K x d arrays of the power iteration and n row norms.
Dense and sparse data."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _sf_eng  # noqa: E402

FIXED = dict(_sf_eng.VISIT, law="row", law_every=16, law_warm=6, law_smooth=0.8, law_kind="rq", eps_rel=1.0,
             row_c1=8.0, row_c2=0.8, row_q=1.0, row_every=0.125, row_boost=4.0, row_trace=False, row_energy=True,
             snr_target=1.0, snr_gain=1.0, snr_mem=0.95)

SPEC = {
    "name": "sf_visit_auto",
    "hypers": {"c": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"c": 1.0},
    "source": "second round of the Adam study, paper/adam/notes/v2_stepfree.md; estimator and second moment: "
              "adam_visit of design_adam_sparse (paper/adam/notes/v2_design_adam_sparse.md); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1, page 2 (as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _sf_eng.run(prob, cfg, seed, rec, SPEC["fixed"])
