"""ad_bound: diagonal Adam fed by a table, its per-coordinate rate bounded from below by a linear rate read off the
table. Candidate of the second round, lineage design_adam_diag (second agent, 23 Dec 2026); engine _ad_v.py.
Development result only (protocol, Amendment 4). Notes: paper/adam/notes/v2_design_adam_diag.md, Part II.

ONE step form (it replaces the two forms that tad_floor.py selected through its tuned q). Adam's three recurrences,
entrywise on K x d arrays, beta1 = beta2 = 0.7, exponent 1/2, eps = 0 (0/0 counted as 0), both bias corrections:
    m_t = 0.7 m_{t-1} + 0.3 g_t,      V_t = 0.7 V_{t-1} + 0.3 g_t o g_t,
    W_{t+1} = W_t - gauge( mhat_t o P_t ),
    P_t = max( eta_t / sqrt(Vhat_t),  gam / (sqrt(F_t) + sqrt(mean F_t)) )        (entrywise maximum)
  g_t   the SAGA table estimator. The table is filled during the first pass (the blocks of one permutation; g_t is
        the minibatch gradient there, a plain Adam step, and the residuals computed for it are stored). Afterwards
        half of the batch walks through a permutation and half is drawn with probabilities p_i proportional to
        |R_i| |x_i| (stored residual norm times row norm: sampler "strat", law "gradnorm" of the frozen _wcs.py),
        and g_t = Gbar + lam W + (1/b) sum_draws (r_i(W) - R_i) x_i^T / (n Q_i), with the density of a draw
        Q_i = (b_c/b) p_i + (b_u/b) 1[i in U]/n_U, U the n_U rows that the running permutation has not reached yet.
        (tad_gate.py and _wcs.py use (b_u/b)/n for every row: exact for independent uniform draws, biased under
        reshuffling. The weights used here are unbiased given the past: derived, not proved in writing.)
  F_t   the per-sample second moment read off the table, F = (1/n) sum_i R_ik^2 x_ij^2 (running mean over the rows
        seen during the first pass); mean F_t its mean over the K d entries. Computed from residuals already
        charged (squared back-projection of the batch: no charge in the harness, its time is counted).
  eta_t the gated geometric cooldown of tad_gate.py with a FIXED factor: eta_0 = lr, eta_{t+1} = eta_t 0.7^(b/n) at
        the updates where rho_t = mean over the non-zero entries of |mhat_t| / sqrt(Vhat_t) is below 0.45.
Reading. The first term of P_t is Adam's normalized step on a cooldown (tad_gate.py: the form that wins where
coordinates are touched by few rows); the second is the rate of momentum SAGA in the diagonal metric of the table
(the form that wins on dense correlated features, where the normalized step needs a tiny lr). Each coordinate takes
the larger of the two rates at each update. gam -> 0 gives tad_gate.py with q = 0.7 and the new weights; lr -> 0
gives a table method with a linear step in which V plays no part. WHERE THE BOUND IS ACTIVE THE STEP DOES NOT
DEPEND ON V: the note reports the share of such coordinates in the selected configurations.
Tuned (two): lr (centre 0.004, kind log) and gam (centre 0.0625, kind log, coarse ratio 16). Default: lr 0.004,
gam 0.0625 (the centre). Constants: beta1 = beta2 = 0.7, eps = 0, bias corrections, gauge: those of table_adam.py;
half / half split of the batch: _wcs.py; theta = 0.45, law "gradnorm", first pass that fills the table: first agent
of the lineage, chosen on the stage A datasets; q = 0.7, the centres of the box and the ratio 16: chosen by the
second agent on grids of the stage A datasets (tuning seeds 0 and 1); the weight 1 of sqrt(mean F) in the bound: the
only value tried. No branch on the dataset; nothing depends on n, d, K beyond the formulas.
Plain Adam: the switches _ad_v.ADAM of the engine (checked against adam.py, work/check_adam_v.py).
Charges: n gradients for the first pass, then the distinct rows of each batch; no matrix pass. Memory: table and mean
(n K + K d), m, V and F (3 K d), the sampler (4 n)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _ad_v  # noqa: E402

SPEC = {
    "name": "ad_bound",
    "hypers": {"lr": {"center": 0.004, "kind": "log"}, "gam": {"center": 0.0625, "kind": "log", "ratio": 16}},
    "fixed": dict(_ad_v.TABLE_ADAM, **{"est": "lazy", "order": "strat", "law": "gradnorm", "schedule": "gate",
                                       "theta": 0.45, "q": 0.7, "low": "lin", "erel": 1.0, "visit": True,
                                       "first": "mb"}),
    "default": lambda prob: {"lr": 0.004, "gam": 0.0625},
    "source": "second-round design of the study (paper/adam/notes/v2_design_adam_diag.md, Part II); Adam: Kingma and "
              "Ba, arXiv:1412.6980v9, Algorithm 1 (read by the author of adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _ad_v.run_v(prob, cfg, seed, rec, SPEC["fixed"])
