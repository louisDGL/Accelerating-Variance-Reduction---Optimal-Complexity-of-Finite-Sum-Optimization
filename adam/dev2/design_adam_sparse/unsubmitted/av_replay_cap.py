"""av_replay_cap: av_replay with a cap on the step length read off the table (development variant).
The step length is eta_t = min(lr, 0.3 b / Lam_t), Lam_t defined in the engine _av_tas.py (switch "cap"): the mean over
the rows, weighted by |T_i|, of an upper bound of the per-sample smoothness in the metric of the step. The constant
0.3 was read on mushrooms, seeds 0 to 3 (ADJUSTED ON THESE DATASETS). Everything else as av_replay, whose text follows.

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
import _av_tas  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
         "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
         "replay": 0.25, "theta": 0.5, "cap": 0.3, "trace": False, "probe": None}

SPEC = {
    "name": "av_replay_cap",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.2, "eps_rel": 1.0},
    "source": "second round of the Adam study, paper/adam/notes/v2_design_adam_sparse.md; Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1, page 2 (as read for adam.py); table second moment: note T4 of the "
              "study (paper/adam/notes/t4_finite_sums.tex)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _av_tas.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
