"""ad_gatev: tad_gate.py (first agent of the lineage design_adam_diag: diagonal Adam fed by a table, normalized step
on a gated cooldown) with ONE change: the importance weights of the stratified batch are exact under reshuffling.
Candidate of the second round, second agent of the lineage (23 Dec 2026); engine _ad_v.py. Development result only
(protocol, Amendment 4). Notes: paper/adam/notes/v2_design_adam_diag.md, Part II.

A SINGLE step form (the first of the two forms of tad_floor.py; no switch behind a hyperparameter). Adam's three
recurrences, entrywise on K x d arrays, beta1 = beta2 = 0.7, exponent 1/2, eps = 0 (0/0 counted as 0), both bias
corrections:
    m_t = 0.7 m_{t-1} + 0.3 g_t,   V_t = 0.7 V_{t-1} + 0.3 g_t o g_t,   W_{t+1} = W_t - eta_t gauge(mhat_t / sqrt(Vhat_t))
  g_t   the SAGA table estimator; the table is filled during the first pass (blocks of one permutation, g_t the
        minibatch gradient there: a plain Adam step). Afterwards half of the batch walks through a permutation and
        half is drawn with probabilities p_i proportional to |R_i| |x_i| (sampler "strat", law "gradnorm" of the
        frozen _wcs.py), and g_t = Gbar + lam W + (1/b) sum_draws (r_i(W) - R_i) x_i^T / (n Q_i) with
        Q_i = (b_c/b) p_i + (b_u/b) 1[i in U]/n_U, U the n_U rows that the running permutation has not reached yet
        (THE CHANGE: tad_gate.py uses (b_u/b)/n for every row, which is biased under reshuffling).
  eta_t gated geometric cooldown: eta_0 = lr, eta_{t+1} = eta_t q^(b/n) at the updates where rho_t = mean over the
        non-zero entries of |mhat_t| / sqrt(Vhat_t) is below theta = 0.45; eta kept otherwise.
Which recurrences survive: all three, with S_t = g_t o g_t; near the solution V is the noise level of the estimator
and the run reaches the target because eta_t is cooled (first agent's note, Section 6).
Tuned: lr and q, the box of tad_gate.py and table_adam.py (lr centred on 0.016, q on 0.85, kind log1m). Default:
lr 0.016, q 0.75. Constants: those of tad_gate.py, unchanged. Plain Adam: the switches _ad_v.ADAM of the engine.
Charges: n gradients for the first pass, then the distinct rows of each batch; no matrix pass. Memory: table and mean
(n K + K d), m and V (2 K d), the sampler (4 n)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _ad_v  # noqa: E402

SPEC = {
    "name": "ad_gatev",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": dict(_ad_v.TABLE_ADAM, **{"est": "lazy", "order": "strat", "law": "gradnorm", "schedule": "gate",
                                       "theta": 0.45, "visit": True, "first": "mb", "low": "none"}),
    "default": lambda prob: {"lr": 0.016, "q": 0.75},
    "source": "second-round design of the study (paper/adam/notes/v2_design_adam_diag.md); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1 (read by the author of adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _ad_v.run_v(prob, cfg, seed, rec, SPEC["fixed"])
