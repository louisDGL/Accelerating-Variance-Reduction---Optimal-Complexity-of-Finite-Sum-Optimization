"""acc_visit_anchor: adam_visit (agent design_adam_sparse) with Katyusha's negative momentum on the table, switched
on by a free signal of the run. Second-round development method (protocol, Amendments 4 to 6); LABEL: strict.
Engine: _acc_tas.py (the loop of _tas.py of design_adam_sparse plus the switches of the lineage accel; with all of
them off it is _tas.py to the last bit, hence plain Adam with the setting PLAIN: note paper/adam/notes/v2_accel.md,
Section 1). Everything not said here is adam_visit (its docstring; note v2_design_adam_sparse.md).

    A_t  = (pos/n) * (mean of the Y of the running pass) + (1 - pos/n) * (mean of the Y of the last pass)
           an estimate of the mean of the points at which the entries of the table were computed (pos = rows of
           the running permutation already visited): the table plays the role of Katyusha's snapshot
    Y_t  = W_t + theta_k (A_t - W_t)                      the point where the estimator is evaluated
    g_t  = Gbar_t + lam Y_t + rho_t (1/|B_t|) sum_{i in B_t} (r_i(Y_t) - T_i) x_i^T     (visit-weighted, as adam_visit)
    m_t  = beta1 m_{t-1} + (1 - beta1) g_t,  beta1 = 0.9          V_t: the table second moment, beta2 = 0.99
    W_{t+1} = W_t - eta_k gauge( m^_t / (sqrt(V^_t) + eps_t) ),   eta_k = lr * max(1, 0.6/(1 - theta_k))
    theta_k, constant over pass k:  0 in the first two passes, then
           theta_k = 0.85 * clip((rho_{k-1} - 0.5)/0.4, 0, 1),
           rho_j = |W_end(j) - W_end(j-1)| / |W_end(j-1) - W_end(j-2)|   (W_end(j): the iterate at the end of pass j)

Reading. The anchor pulls the gradient point back towards where the table was written, which shortens the
correction r_i(Y) - T_i that limits the step of a table method; on the screens it does not change the passes at a
given step, it makes a step 2 to 4 times larger usable (hence the factor in eta_k), and it costs passes when the
run is fast anyway. rho_k says which case holds: a run that converges in a few passes has rho well below 1/2
(theta = 0: the method IS adam_visit), a run that crawls has rho above 0.9 (full anchor).
Which of Adam's recurrences survive: all three, as in adam_visit (beta1 = 0.9, beta2 = 0.99, exponent 1/2, bias
corrections). Changed by this file: where g_t is evaluated (Y_t, not W_t) and the law of eta (piecewise constant,
lr times 1 to 4). No look-ahead, no restart, beta1 untouched.
Tuned (two): lr and eps_rel, the box of adam_visit, centre (0.4, 1). Default rule: (0.4, 1), as adam_visit.
Constants and where they come from: 0.85, and the factor 0.6/(1 - theta): from the screens with a fixed theta on
rcv1 at lam = 1e-2/n, seeds 0 and 1 (theta 0.7: step 2 times larger usable, 0.85: 4 times, 0.95: fails); the
thresholds 0.5 and 0.9 on rho: chosen before the screen that tested them (a gap divided by 8 per pass gives rho
about 0.35, a gap divided by 1.15 per pass gives 0.93); 0.9 instead of 0.85 for the cap was tried and fails on
mushrooms at lam = 1e-2/n. ALL ADJUSTED ON THESE DATASETS.
Charged: |B_t| gradients per update; no matrix pass. Memory: adam_visit's plus three K x d arrays.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _acc_tas  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
         "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
         "rho_pow": 1.0, "accel": "none", "blaw": "const", "beta_max": 0.99, "beta_ref": 0.9, "couple": True,
         "restart": "none", "anchor": 0.85, "anchor_auto": True, "boost": True, "catalyst": 0.0, "pjump": 0.0,
         "pjump_restart": True, "kat": 0.0, "kat2": 0.5}

SPEC = {
    "name": "acc_visit_anchor",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "second round of the Adam study, lineage accel (paper/adam/notes/v2_accel.md); base method adam_visit "
              "(paper/adam/notes/v2_design_adam_sparse.md); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, "
              "page 2 (as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _acc_tas.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
