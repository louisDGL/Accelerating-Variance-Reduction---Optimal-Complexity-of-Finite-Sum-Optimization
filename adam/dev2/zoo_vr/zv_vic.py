"""zv_vic: zv_vi with the step clipped (engine _zv_est2.py, switch clip = 1): after the gauge projection the step S
is shortened to length 1 when sqrt(sum_{k,j} S_kj^2 s_j^2) > 1, s_j the root mean square of feature j
(prob.feature_stats: no charge), i.e. a root-mean-square change of the logits of at most 1 if the features were
uncorrelated. The radius 1 and the idea come from adam_curv_psi (design_adam_curv: "clipping radius 1", chosen there
during development on these datasets: ADJUSTED ON THESE DATASETS); the diagonal form of the norm is zoo_vr's. Added by
zoo_vr after the registered cells of zv_e2_visc (codrna 4.0 against 4.5 without the clip) and zv_e2_impc. The text
below is that of zv_vi; the clip is the only change, and Adam's three recurrences are untouched by it (it rescales
the step W_{t+1} - W_t, like a step-size law eta_t).

zv_vi: Adam fed by a visit-weighted reshuffled table with an importance part on data whose squared row norms are
dispersed; the second moment read off the table. Second-round method of the Adam study (protocol, Amendments 4 to
6), lineage zoo_vr, 23 Dec 2026. Label: strict. Every figure obtained with it on the stage A datasets is a
development result. Engine: _zv_est.py (est = "visit_imp", imp_rule = "cv1"); note: paper/adam/notes/v2_zoo_vr.md.

It is adam_visit (lineage design_adam_sparse) with one change of the estimator g_t on dispersed data: the batch law
of adam_curv_psi (lineage design_adam_curv) with its balance-heuristic weights.

    g_t = Gbar_t + lam W_t + sum_{j in B_t} c_j (r_j(W_t) - T_j) x_j^T                  [changed: what g_t is]
    m_t = beta1 m_{t-1} + (1 - beta1) g_t,                beta1 = 0.9                   [Adam's]
    V_t = beta2 V_{t-1} + (1 - beta2) S_t,                beta2 = 0.99                  [changed: what S_t is]
    S_t = (1/n_seen) sum_{i seen} (T_i o T_i)^T (x_i o x_i)                             (entrywise squares)
    W_{t+1} = W_t - lr * gauge( m^_t / (sqrt(V^_t) + eps_t) ),  m^, V^ bias-corrected   [changed: eps_t, gauge]
    eps_t = eps_rel * sqrt(mean of V^_t over its positive entries)

- T: table of the residuals (n x K), zero at the start (no initial pass charged); Gbar_t = T^T X / n.
- Batch law. psi = 1 - (mean |x|^2)^2 / mean |x|^4 = cv^2/(1 + cv^2), cv the coefficient of variation of the
  squared row norms (prob.feature_stats: no gradient charge).
  * psi < 1/2: B_t = consecutive blocks of b rows of a fresh permutation per pass, c_j = rho_t/|B_t|,
    rho_t = (n - rows of the pass visited before B_t)/n (the visit weight). The method is then adam_visit to the
    last bit (same random streams, same arithmetic).
  * psi >= 1/2: b_imp = round(b * 0.5 * psi) of the b rows are independent draws from
    p_i = 0.9 a_i/sum(a) + 0.1/n, a_i = (kappa_i + mean(kappa)) |x_i|^2, kappa_i = 1 - |p_i|^2 at the table point
    of row i (refreshed every round(n/(20 b)) updates); the other b - b_imp rows are the next block of the
    permutation; c_j = cnt_j/(n Q_j |B_t|), Q_j = ((b - b_imp)/|B|) 1[j not yet visited in the pass]/(n - pos)
    + (b_imp/|B|) p_j: the density of the mixture actually sampled (balance heuristic; it reduces to rho_t/|B_t|
    without draws). Every distinct row is charged once and refreshed in the table.
- S_t: per-sample second moment of the data-term gradients stored in the table (empirical Fisher diagonal of note
  T4), kept up to date by the squared back-projection of each batch (not charged: README Section 1).

Which of Adam's recurrences survive: all three, with beta1 = 0.9, beta2 = 0.99, exponent 1/2 and bias corrections;
V is not frozen. What is not Adam's: g_t (table estimator, batch law), S_t (per-sample second moment of the table,
not g_t o g_t), the rule for eps, the gauge projection. Rule 1a of A5.1: the setting _zv_est.PLAIN of the engine is
adam.py to the last bit (work/check_zv.py: iterates identical on mushrooms, rcv1, phishing).

Tuned (two): lr and eps_rel, box of the registered shape centred on (0.4, 1), both kind log (as adam_visit).
Default rule: (lr, eps_rel) = (0.4, 1).
Constants and where they come from (all the same on every dataset):
  beta1 = 0.9 (Adam's default); beta2 = 0.99 and the centre (0.4, 1): from adam_visit, ADJUSTED ON THESE DATASETS by
  design_adam_sparse; importance share 0.5 psi, floor 0.1, offset 1 * mean(kappa), law refreshed 20 times per pass:
  from adam_curv_psi, ADJUSTED ON THESE DATASETS by design_adam_curv; the threshold psi >= 1/2 (cv >= 1): chosen by
  zoo_vr AFTER seeing the registered cells of the estimator with the importance part on every dataset (it gains on
  mushrooms, shuttle, w8a, seismic... and loses on phishing and codrna, whose psi are 0.10 and 0.02): ADJUSTED ON
  THESE DATASETS. No branch on the name of a dataset.
Charged: the distinct rows of each batch (about b gradients per update). No matrix pass, no projection, no Hessian
product. Memory: table n K, Gbar, m, V, the table second moment (n K + 4 K d floats), plus kappa (n) on dispersed
data. Works on dense and sparse data. Deterministic given the seed (permutation stream of core.batches and the
generator SeedSequence(seed).spawn(2)[1] for the draws).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zv_est2 as _zv_est  # noqa: E402

FIXED = dict(_zv_est.BASE, est="visit_imp", imp_rule="cv1", clip=1.0)

SPEC = {
    "name": "zv_vic",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "second round of the Adam study, paper/adam/notes/v2_zoo_vr.md; built on adam_visit "
              "(paper/adam/notes/v2_design_adam_sparse.md) and the batch law of adam_curv_psi "
              "(paper/adam/notes/v2_design_adam_curv.md); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _zv_est.run_est(prob, cfg, seed, rec, FIXED)
