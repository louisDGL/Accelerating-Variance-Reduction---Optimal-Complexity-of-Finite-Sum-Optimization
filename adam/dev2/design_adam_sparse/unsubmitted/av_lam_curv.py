"""av_lam_curv: av_lam with another law for the replay draws: half of the batch, drawn by a curvature score.
Second-round method of the Adam study (protocol, Amendments 4 to 6), lineage design_adam_sparse (second agent,
23 Dec 2026). Label: strict. Every figure obtained with it on the stage A datasets is a development result.
Engine: _av_tas4.py (with the switches of av_lam it performs the arithmetic of _av_tas.py, the engine of av_lam).

Two constants of av_lam are changed, nothing else (same estimator, exactly unbiased given the past; same step law
eta_t = c * b / Lam_t; same recurrences; same tuned pair and box):

    replay share   b2 = round(b/2) draws (av_lam: b/4), b1 = b - b2 rows from the permutation of the pass
    law of a draw  q_i = 0.1/n + 0.9 w_i / sum(w),   w_i = (h_i + mean_j h_j) |x_i|^2,   h_i = 1 - |p_i|^2,
                   p_i = the probabilities stored for row i (table residual + its label: prob.probabilities, no
                   charge; a row never visited has p = e_y, so h = 0 and w_i = mean(h) |x_i|^2); recomputed 8 times
                   per pass.  (av_lam: q_i = 0.5/n + 0.5 |T_i| |x_i| / sum.)

Why: h_i |x_i|^2 bounds the largest eigenvalue of the Hessian of sample i up to a constant (the Hessian of the
softmax loss in the logits, diag(p) - p p^T, has trace 1 - |p|^2 = h_i). The rows with a large curvature are those
whose stored gradient goes stale fastest; drawing them more often keeps their table entries fresh, and the
importance weights 1/(n q_i) keep the estimator unbiased. The score is the one of the lineages design_adam_curv and
sampling of this study (their notes); it is used here inside the unbiased replay estimator and with the step law.
Design runs (seeds 0 and 1, one run each; note, Section 11.3): on shuttle, where adam_visit and av_lam do not reach
1e-6, this law reaches it in 25 to 26 passes at (c, eps_rel) = (0.6, 1) or (0.6, 0.1).
The share 1/2 and the weight 0.9 were chosen among four settings (shares 1/4 and 1/2, estimator weight kappa 1 and
0, at theta = 0.9) run on shuttle, w8a, sensorless and protein, seeds 0 and 1: ADJUSTED ON THESE DATASETS.

Tuned (two): c and eps_rel, box of the registered shape centred on (0.3, 1). Default rule: (c, eps_rel) = (0.3, 1).
Charged: the distinct rows touched per update (at most b gradients), nothing else (no matrix pass).
Everything else is av_lam, whose text follows (read "_av_tas4" for "_av_tas", and the law above for its law q).

av_lam: av_replay with the step length given by a law read off the table instead of a tuned constant.
Second-round method of the Adam study (protocol, Amendments 4 to 6), lineage design_adam_sparse (second agent,
23 Dec 2026). Label: strict. Every figure obtained with it on the stage A datasets is a development result.

The step length is   eta_t = c * b / Lam_t,
    Lam_t = sum_{k,j} F_kj / (sqrt(V^_kj) + eps_t)  /  (mean over the seen rows of sum_k |T_ik|),
F = the table statistic S_t below at this update, b = prob.b. Lam_t is the mean over the rows, weighted by |T_i|_1, of
l_i = (|T_i|_2^2 / |T_i|_1) x_i^T P_t x_i, where P_t = diag(1/(sqrt(V^_t) + eps_t)) is the preconditioner of the step:
since the curvature weight of a row is at most its residual (p(1 - p) <= |r|), l_i bounds the per-sample smoothness
of row i in the metric of the step up to a constant, and Lam_t is its residual-weighted mean. A SAGA-type step is
stable when eta * (per-sample smoothness) / b is below a constant: the law keeps eta_t at that limit as the table
second moment shrinks, where the constant lr of adam_visit lets the step grow until the iterate leaves the target
(mushrooms). Lam_t costs nothing: it uses the table and the table statistic only (one sum over K x d per update).
In the engine this is the switch "cap" with lr = infinity (the method file passes lr = 1e30).

Tuned (two): c and eps_rel, box of the registered shape centred on (0.3, 1). Default rule: (c, eps_rel) = (0.3, 1).
The centre 0.3 was read on mushrooms, seeds 0 to 3 (the cap that keeps av_replay below 1e-6 after it reaches it):
ADJUSTED ON THESE DATASETS. Everything else is av_replay, whose text follows (read "eta_t" for "lr").

av_replay: adam_visit with an unbiased estimator: a visit-weighted permutation block plus a replay block.
Second-round method of the Adam study (protocol, Amendments 4 to 6), lineage design_adam_sparse (second agent,
23 Dec 2026). Label: strict. Every figure obtained with it on the stage A datasets is a development result.
Description, proposition on the estimator, figures and risks: paper/adam/notes/v2_design_adam_sparse.md, Part II.
Engine: _av_tas.py (_av_tas.PLAIN is adam.py to the last bit; _av_tas.ADAM_VISIT is adam_visit.py to the last bit).

The three recurrences of Adam (Kingma and Ba, Algorithm 1), with what is changed:

    g_t = Gbar_t + lam W_t + (1 - a) (u_t/|B1|) sum_{i in B1} d_i
                           + (1/b2) sum_{draws i of B2} d_i / (n q_i) * (a if i in U_t else 1)   [changed: what g_t is]
    m_t = beta1 m_{t-1} + (1 - beta1) g_t,                   beta1 = 0.9                  [Adam's, unchanged]
    V_t = beta2 V_{t-1} + (1 - beta2) S_t,                   beta2 = 0.99                 [changed: what S_t is]
    S_t = (1/n_seen) sum_{i seen} (T_i o T_i)^T (x_i o x_i)                               (entrywise squares)
    W_{t+1} = W_t - lr * gauge( m^_t / (sqrt(V^_t) + eps_t) ),   m^, V^ bias-corrected    [changed: eps_t, gauge]
    eps_t = eps_rel * sqrt(mean of V^_t over its positive entries)

- T: table of the residuals (n x K), zero at the start (no initial pass). Gbar_t = T^T X / n. d_i = (r_i(W_t) -
  T_i) x_i^T: the gradient of row i now minus the one stored.
- Batch law (b = prob.b rows per update, b2 = round(b/4), b1 = b - b2). B1: the next b1 rows of a fresh permutation
  per pass; U_t = the rows that the permutation has not yet visited in the running pass, u_t = |U_t|/n. B2: b2 rows
  drawn independently with replacement among ALL rows with the law q_i = 1/(2n) + (1/2) w_i/sum(w), w_i = |T_i| |x_i|
  (norm of the stored gradient; recomputed 8 times per permutation pass; row norms: prob.feature_stats, no charge).
  a = b2/(|B1| + b2). Every row touched is refreshed in the table.
- Why: under reshuffling the block B1 is uniform among the rows of U_t, so (u_t/|B1|) sum_{B1} d_i is an unbiased
  estimate of the part of the correction (1/n) sum_i d_i carried by U_t (the visit weight of adam_visit), and the
  part carried by the visited rows, which adam_visit drops, is estimated without bias by the draws of B2 that fall
  outside U_t. The draws that fall in U_t give a second unbiased estimate of the first part; the two are averaged
  with the weights (1 - a, a). Given the past, E[g_t] = grad F(W_t) exactly (note, Proposition 1 (iv); checked
  numerically). The importance part of q keeps the rows with large stored gradients fresh.
- S_t, the step, eps_t and the gauge projection: as adam_visit. Constant lr, no cooldown.

Which of Adam's recurrences survive: all three, with beta1 = 0.9, beta2 = 0.99, exponent 1/2 and bias corrections;
V is not frozen. What is not Adam's: g_t (table estimator, batch law), S_t (per-sample second moment read off the
table, not the square of g_t), the rule for eps, the gauge projection. Where the tuner selects eps_rel of order 1 or
more the scalar eps dominates the entrywise root (auditor's reading of adam_visit): the second moment then acts
mostly as a common scale.

Tuned (two): lr and eps_rel, box of the registered shape centred on (0.4, 1) (the box of adam_visit). Default rule:
(lr, eps_rel) = (0.2, 1), a constant. Constants and where they come from: beta1 = 0.9 (Adam's default); beta2 = 0.99
and the centre (0.4, 1): inherited from adam_visit, ADJUSTED ON THESE DATASETS there; the replay share 1/4 and the
uniform share 1/2 of q: four settings (1/8, 1/4, 1/2; theta 0.5, 0.9) were run on mushrooms, seeds 0 to 3, and 1/4,
0.5 kept: ADJUSTED ON THESE DATASETS; the default lr = 0.2: from the same runs. No branch on the dataset.
Charged: the distinct rows touched per update (at most b gradients), nothing else (no matrix pass).
Memory: n K + 4 K d + 3 n floats beyond the iterate. Works on dense and on sparse data.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _av_tas4  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
         "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
         "replay": 0.5, "theta": 0.9, "cap": None, "trace": False, "probe": None,
         "kappa": 1.0, "alpha": None, "replay_rule": None, "score": "curv"}

SPEC = {
    "name": "av_lam_curv",
    "hypers": {"c": {"center": 0.3, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"c": 0.3, "eps_rel": 1.0},
    "source": "second round of the Adam study, paper/adam/notes/v2_design_adam_sparse.md; Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1, page 2 (as read for adam.py); table second moment: note T4 of the "
              "study (paper/adam/notes/t4_finite_sums.tex)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    # lr = 1e30: the step length is the law c * b / Lam_t at every update (Lam_t > 0 from the first update on,
    # because eps_rel > 0 and the first batch has entered the table)
    return _av_tas4.run_tas(prob, {"lr": 1e30, "eps_rel": cfg["eps_rel"], "_cap": cfg["c"]}, seed, rec, SPEC["fixed"])
