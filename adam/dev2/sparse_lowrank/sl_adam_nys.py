"""sl_adam_nys: adam_visit plus a low-rank part of the second moment (randomized Nystrom sketch of the Hessian).
Second-round method of the Adam study (protocol, Amendments 4 to 6), lineage sparse_lowrank, 23 Dec 2026. Every
figure obtained with it on the stage A datasets is a development result. Note: paper/adam/notes/v2_sparse_lowrank.md.
Engine: _sl_nys.py (the engine _tas.py of the agent design_adam_sparse with one addition; with rank = 0 it is
adam_visit.py to the last bit, and the setting _sl_nys.PLAIN is adam.py to the last bit: checked on mushrooms and rcv1).

THIS FILE IS AN ABLATION RUNG, SUBMITTED TO MEASURE WHAT THE LOW-RANK PART BUYS. On the tuning seeds of rcv1 and
realsim it buys nothing at lam = 1/n and at lam = 1e-2/n (see the note): expect adam_visit's figures plus the cost
of the sketches.

The recurrences (LABEL strict: Adam's three recurrences, the second moment being a diagonal plus a low-rank part):

    g_t = Gbar_t + lam W_t + rho_t (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T     [adam_visit's estimator]
    m_t = beta1 m_{t-1} + (1 - beta1) g_t,                 beta1 = 0.9                 [Adam's]
    v_t = beta2 v_{t-1} + (1 - beta2) S_t,                 beta2 = 0.99                [diagonal: adam_visit's S_t,
                                                                                        the table Fisher diagonal]
    M_k = beta_L M_{k-1} + (1 - beta_L) N_k,               beta_L = 0.5                [low-rank part, new]
    W_{t+1} = W_t - lr * gauge( s_t o Pi_k (s_t o m^_t) ), s_t = (sqrt(v^_t) + eps_t)^(-1/2) entrywise

- N_k: rank-10 randomized Nystrom approximation of the whitened Hessian diag(s) H_S(W) diag(s) on a Hessian batch S
  of floor(sqrt(n)) rows, refreshed after a quarter of a pass and then once per pass; half of its test matrix is the
  present eigenbasis (one step of subspace iteration), half Gaussian. M_k is kept in factored form at rank 10, with
  the bias correction 1/(1 - beta_L^k).
- Pi_k = I + U diag(tau / max(Lam, tau) - 1) U^T, (U, Lam) the eigenpairs of M^_k, tau the smallest kept eigenvalue:
  the curvature of the kept directions is brought down to tau in the whitened coordinates. Before the first refresh
  Pi = I and the step is adam_visit's.
- eps_t = eps_rel * sqrt(mean of v^_t over its positive entries), as adam_visit.

Which of Adam's recurrences survive: all three, beta1 = 0.9, beta2 = 0.99, exponent one half on the diagonal part,
bias corrections; the low-rank part is an exponential average too (beta_L = 0.5, one term per pass) and enters the
step with exponent one (a deflation), which is not Adam's entrywise rule. Not Adam's: g_t, S_t, N_k, eps_t, the gauge.

Charged: |B_t| gradients per update; per refresh 10 Hessian-matrix products on floor(sqrt(n)) rows through
prob.hess_vec_residuals, each charged floor(sqrt(n)) gradients (as sketchysaga_nys.py charges its sketch): about
10 sqrt(n) / n passes per pass (0.07 on rcv1). No matrix pass. Works on sparse data (the sketch uses the sparse rows).
Memory: n K + (5 + 20) K d floats beyond the iterate.

Tuned (two): lr and eps_rel, the box of adam_visit centred on (0.4, 1). Default rule: (0.4, 1), a constant.
Constants: those of adam_visit (see its file); rank 10 and Hessian batch floor(sqrt(n)): the published defaults of
SketchySAGA-NySSN (PROMISE, arXiv:2309.02014v3, page 11, as read for sketchysaga_nys.py); beta_L = 0.5, start 0.25
pass, one refresh per pass, tau = smallest kept eigenvalue: first values tried, NOT adjusted (the variants tried on
rcv1 and realsim, seeds 0 and 1, changed nothing: see the note). No branch on the dataset.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _sl_nys  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
         "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
         "rho_pow": 1.0,
         "rank": 10, "source": "sketch", "sketch": 10, "hb_mult": 1.0, "beta_L": 0.5, "tau_mult": 1.0, "start": 0.25,
         "every": 1.0, "warm": True, "lr_rule": "abs", "trace_log": False}

SPEC = {
    "name": "sl_adam_nys",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "second round of the Adam study, paper/adam/notes/v2_sparse_lowrank.md; base method adam_visit "
              "(paper/adam/notes/v2_design_adam_sparse.md); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, "
              "page 2 (as read for adam.py); randomized Nystrom approximation and its defaults: Frangella, Rathore, "
              "Zhao, Udell, PROMISE, arXiv:2309.02014v3, eq. (3)-(4) pp. 9-10 and p. 11 (as read for "
              "sketchysaga_nys.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _sl_nys.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
