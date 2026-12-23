"""Candidate of the second round, design "diagonal Adam fed by a table" (agent design_adam_diag; engine _tad.py).
Development result only (protocol, Amendment 4).

Adam's three recurrences, entrywise on K x d arrays, with beta1 = beta2 = 0.7, exponent 1/2, eps = 0 (0/0 counted
as 0) and both bias corrections:
    m_t = 0.7 m_{t-1} + 0.3 g_t,    V_t = 0.7 V_{t-1} + 0.3 g_t o g_t,    W_{t+1} = W_t - eta_t gauge(mhat_t / sqrt(Vhat_t)).
What differs from plain minibatch Adam (adam.py):
  1. g_t is the SAGA table estimator, and the table is filled during the first pass ("lazy"): the first ceil(n/b)
     batches are the blocks of one permutation, g_t is the minibatch gradient there (a plain Adam step) and the
     residuals computed for it are stored; afterwards g_t = Gbar + lam W + (1/b) sum_draws w_i (r_i(W) - R_i) x_i^T.
  2. The batches of the table phase are stratified (sampler "strat" of the frozen engine _wcs.py, unchanged): half of
     the batch walks through a permutation, half is drawn independently with probabilities proportional to
     |R_i| |x_i| (law "gradnorm": stored residual norm times row norm), with the unbiased weights 1/(n Q_i).
  3. The step length is a gated geometric cooldown: eta_0 = lr and eta_{t+1} = eta_t q^(b/n) at the updates where
     rho_t = mean over the non-zero entries of |mhat_t| / sqrt(Vhat_t) is below theta = 0.45; otherwise eta is kept.
     With beta1 = beta2 the ratio is at most 1 per entry; it is near 0.3 while the signs of g_t flip from update to
     update and tends to 1 when the steps are too small to follow the gradient, so the cooldown pauses before it
     freezes the iterate. (tad_geo.py is the same method with the ungated cooldown lr q^(t b/n).)
  4. The step is projected on the gauge 1^T step = 0 (as table_adam.py).
Tuned: lr and q, in the box of table_adam.py (lr centred on 0.016, q on 0.85, kind log1m). Default: lr 0.016, q 0.75
(the default of table_adam.py). Constants: beta1 = beta2 = 0.7, eps = 0, gauge: those of table_adam.py; the split
half / half of the sampler: that of _wcs.py; theta = 0.45, the law "gradnorm" and the lazy first pass were chosen on
the development datasets of stage A (notes: paper/adam/notes/v2_design_adam_diag.md).
Charges: n gradients for the first pass, then the distinct rows of each batch; no matrix pass. Memory: table and mean
(n K + K d), m and V (2 K d), the sampler (3 n)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tad  # noqa: E402

SPEC = {
    "name": "tad_gate",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": dict(_tad.TABLE_ADAM, **{"est": "lazy", "order": "strat", "law": "gradnorm", "schedule": "gate", "theta": 0.45}),
    "default": lambda prob: {"lr": 0.016, "q": 0.75},
    "source": "second-round design of the study (paper/adam/notes/v2_design_adam_diag.md); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1 (read by the author of adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _tad.run_tad(prob, cfg, seed, rec, SPEC["fixed"])
