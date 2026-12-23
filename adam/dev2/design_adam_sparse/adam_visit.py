"""adam_visit: Adam fed by a reshuffled table with visit weights, its second moment read off the table.
Second-round method of the Adam study (protocol, Amendments 4 and 5), written by the design agent
design_adam_sparse on 23 Dec 2026. Every figure obtained with it on the stage A datasets is a development result.
Description, check against adam.py, ablation ladder, figures and risks: paper/adam/notes/v2_design_adam_sparse.md.
Engine: _tas.py (every change of Adam's recurrences is a switch there; _tas.PLAIN is adam.py to the last bit).

The three recurrences of Adam (Kingma and Ba, Algorithm 1), with what is changed:

    g_t = Gbar_t + lam W_t + rho_t (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T        [changed: what g_t is]
    m_t = beta1 m_{t-1} + (1 - beta1) g_t,                   beta1 = 0.9                  [Adam's, unchanged]
    V_t = beta2 V_{t-1} + (1 - beta2) S_t,                   beta2 = 0.99                 [changed: what S_t is]
    S_t = (1/n_seen) sum_{i seen} (T_i o T_i)^T (x_i o x_i)                               (entrywise squares)
    W_{t+1} = W_t - lr * gauge( m^_t / (sqrt(V^_t) + eps_t) ),   m^, V^ bias-corrected    [changed: eps_t, gauge]
    eps_t = eps_rel * sqrt(mean of V^_t over its positive entries)

- Batches B_t: consecutive blocks of prob.b rows of a fresh permutation per pass (core.batches, "rr").
- T: table of the residuals (n x K), ZERO at the start: no initial pass is charged. Gbar_t = T^T X / n, updated
  with the table. r_i(W_t): the residuals of the batch (the only charged primitive: |B_t| gradients per update).
- rho_t = (n - number of rows of the running pass visited before B_t) / n: the share of the rows not yet visited.
  Under reshuffling the batch is drawn among those rows only, so rho_t is the weight that makes the correction
  exact in expectation for them; the plain SAGA estimator (rho = 1) is biased by the gap between the staleness of
  the old and of the refreshed entries. In the first pass g_t = Gbar_t + lam W_t + rho_t * (minibatch gradient of
  the data term): the minibatch gradient of plain Adam at the first batch, the table mean at the last.
- S_t: the per-sample second moment of the data-term gradients stored in the table (the empirical Fisher diagonal
  of note T4), over the n_seen rows visited so far; it follows the table through the squared back-projection of
  each batch ("the second half of the same gradients": no charge in the harness, its time is counted).
- Step: Adam's, exponent one half, bias corrections, constant lr (no cooldown: with this S_t the direction
  m^/(sqrt(V^) + eps) vanishes with the gradient). eps is Adam's eps with a rule: relative to the present root mean
  second moment. gauge: the step is projected on 1^T S = 0, as table_adam.py.

Which of Adam's recurrences survive: all three, with beta1 = 0.9, beta2 = 0.99, exponent 1/2 and bias corrections;
V is not frozen. What is not Adam's: g_t (table estimator), S_t (a per-sample second moment read off the table,
not the square of g_t), the rule for eps, the gauge projection.

Tuned (two): lr and eps_rel, box of the registered shape centred on (0.4, 1). Default rule: (lr, eps_rel) =
(0.4, 1), a constant. Constants and where they come from: beta1 = 0.9 (Adam's default); beta2 = 0.99 (three values
0.9, 0.99, 0.999 were tried on mushrooms, seeds 0 to 2: ADJUSTED ON THESE DATASETS); the centre (0.4, 1) is the
first configuration that reached 1e-6 on rcv1 and it is of the right order on mushrooms (seeds 0 and 1: ADJUSTED ON
THESE DATASETS). No branch on the dataset; nothing depends on n, d, K beyond the formulas above.
Charged: |B_t| gradients per update, nothing else (no matrix pass). Memory: table n K, Gbar, m, V, the table
second moment: n K + 4 K d floats beyond the iterate. Works on dense and on sparse data (the K x d arrays are dense).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tas  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
         "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
         "rho_pow": 1.0}

SPEC = {
    "name": "adam_visit",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "second round of the Adam study, paper/adam/notes/v2_design_adam_sparse.md; Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1, page 2 (as read for adam.py); table second moment: note T4 of the "
              "study (paper/adam/notes/t4_finite_sums.tex)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _tas.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
