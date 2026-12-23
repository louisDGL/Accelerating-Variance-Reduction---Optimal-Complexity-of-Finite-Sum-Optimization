"""zm_tad_nest: tad_floor (agent design_adam_diag, submission of 22:28) with NAdam's Nesterov form of the first moment
(Dozat 2015, Algorithm 8, page 3, mu_t = beta1 = 0.7 constant) in the step: the step multiplies
mbar = (1 - beta1) g_t/(1 - beta1^t) + beta1 m_t/(1 - beta1^(t+1)) instead of mhat_t. Lineage zoo_momentum.
Label: broad (keeps both accumulators of Adam; the step multiplies a combination of m_t and g_t, not m_t).
Engine: _zm_tad.py (copy of _tad.py with the option "nest"). Everything else, box and default: tad_floor's.
Original docstring of tad_floor follows.

Candidate of the second round, design "diagonal Adam fed by a table" (agent design_adam_diag; engine _tad.py).
Development result only (protocol, Amendment 4).

Adam's three recurrences, entrywise on K x d arrays, with beta1 = beta2 = 0.7, exponent 1/2, eps = 0 (0/0 counted
as 0) and both bias corrections:
    m_t = 0.7 m_{t-1} + 0.3 g_t,    V_t = 0.7 V_{t-1} + 0.3 S_t,    W_{t+1} = W_t - eta_t gauge(mhat_t / sqrt(Vhat_t)),
    S_t = g_t o g_t + s F_t,        s = 1 if q > 0.8, else 0.
  g_t  the SAGA table estimator; the table is filled during the first pass: the first ceil(n/b) batches are the blocks
       of one permutation, g_t is the minibatch gradient there (a plain Adam step) and the residuals computed for it
       are stored; afterwards g_t = Gbar + lam W + (1/b) sum_draws w_i (r_i(W) - R_i) x_i^T.
  F_t  the per-sample second moment read off the table, F = (1/n) sum_i R_ik^2 x_ij^2 (the expected square of a
       one-sample gradient at the stored residuals, without the ridge term; during the first pass, its running mean
       over the rows seen). Kept exact by adding (new^2 - old^2)^T X_B^2 / n when rows of the table are replaced,
       recomputed with the table mean every 10 passes; computed from residuals already charged.
  Batches of the table phase: stratified (sampler "strat" of the frozen engine _wcs.py, unchanged): half of the batch
       walks through a permutation, half is drawn independently with probabilities proportional to |R_i| |x_i| (law
       "gradnorm"), with the unbiased weights 1/(n Q_i).
  eta_t  s = 0: gated geometric cooldown, eta_0 = lr, eta_{t+1} = eta_t q^(b/n) at the updates where rho_t = mean over
       the non-zero entries of |mhat_t| / sqrt(Vhat_t) is below theta = 0.45, eta kept otherwise (tad_gate.py).
       s = 1: the ungated cooldown eta_t = lr q^(t b/n) (with the floor F_t in V, rho_t no longer measures whether
       the steps follow the gradient).
The second tuned hyperparameter therefore selects one of two step forms, and this must be read as such:
  q <= 0.8 (s = 0)  Adam's normalized step on a fast cooldown: the method of tad_gate.py, exactly;
  q >  0.8 (s = 1)  near the solution g_t o g_t << F_t and the step is eta_t mhat_t / sqrt(F_t): linear in the first
                    moment, in the slowly varying diagonal metric sqrt(F_t) (the method of the development file
                    tad_nzb.py, the same statistic written g o g + c^2 F / b with c = sqrt(b)).
The threshold 0.8 lies between the two lower values of the coarse grid of q (0.7 and 0.85), so that each refinement of
the registered tuning stays within one form.
Tuned: lr and q, in the box of table_adam.py (lr centred on 0.016, q on 0.85, kind log1m). Default: lr 0.016, q 0.75
(the default of table_adam.py; s = 0). Constants: beta1 = beta2 = 0.7, eps = 0, gauge: those of table_adam.py; the
split half / half of the sampler: that of _wcs.py; theta = 0.45, the law "gradnorm", the lazy first pass, the weight 1
of F_t and the threshold 0.8 were chosen on the development datasets of stage A
(paper/adam/notes/v2_design_adam_diag.md).
Charges: n gradients for the first pass, then the distinct rows of each batch; no matrix pass. Memory: table and mean
(n K + K d), m, V and F (3 K d), the sampler (3 n)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zm_tad as _tad  # noqa: E402

Q_FLOOR = 0.8

SPEC = {
    "name": "zm_tad_nest",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": dict(_tad.TABLE_ADAM, **{"est": "lazy", "order": "strat", "law": "gradnorm", "theta": 0.45, "nest": True}),
    "q_floor": Q_FLOOR,
    "default": lambda prob: {"lr": 0.016, "q": 0.75},
    "source": "second-round design of the study (paper/adam/notes/v2_design_adam_diag.md); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1 (read by the author of adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    if float(cfg["q"]) > Q_FLOOR:                        # S_t = g o g + F_t, ungated cooldown
        cfg = dict(cfg, c=prob.b ** 0.5, _feed="noise", _schedule="geo")
    else:                                                # S_t = g o g, gated cooldown (tad_gate.py)
        cfg = dict(cfg, _feed="g2", _schedule="gate")
    return _tad.run_tad(prob, cfg, seed, rec, SPEC["fixed"])
