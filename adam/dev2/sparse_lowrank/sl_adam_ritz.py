"""sl_adam_ritz: adam_visit plus a low-rank boost of the slow directions, built from free secant pairs of the table.
Second-round method of the Adam study (protocol, Amendments 4 to 6), lineage sparse_lowrank, 23 Dec 2026. Every
figure obtained with it on the stage A and B datasets is a development result. Note:
paper/adam/notes/v2_sparse_lowrank.md. Engine: _sl_sec.py (the engine _tas.py of the agent design_adam_sparse plus the
classes LowRank and Secant; with rank = 0 it performs the operations of adam_visit.py).

LABEL: broad. Kept of Adam: the first-moment accumulator (beta1 = 0.9), the diagonal second-moment accumulator
(beta2 = 0.99, exponent one half, bias corrections) and the step W - lr * P m^. Not Adam's (beyond what adam_visit
already changes: the table estimator with visit weights, the table Fisher diagonal, the relative eps, the gauge):
the step is multiplied, on a subspace of at most 10 directions, by factors computed from a SLIDING WINDOW of secant
pairs (a limited-memory curvature estimate, not an exponential average), and a guard may drop that window.

    g_t, m_t, v_t, eps_t, s_t = (sqrt(v^_t) + eps_t)^(-1/2): as adam_visit (see adam_visit.py)
    at the end of pass k (every row has been visited once in the pass; nothing is charged):
        Wbar_k = mean of the iterates at which the batches of the pass were taken
        Gbar_k = table mean = (1/n) sum_i grad f_i(W at the visit of row i in pass k)   ~ grad of the data term at Wbar_k
        pair:  ds = Wbar_k - Wbar_{k-1},   dy = Gbar_k - Gbar_{k-1} + lam ds             (kept: the last 10 pairs)
        Rayleigh-Ritz in the whitened coordinates (S~ = ds / s, S~^T Y~ = ds^T dy): orthonormal U spanning the
        displacements, U^T A U ~ diag(c): the curvatures c_j of F along the directions of travel
        f_j = min(100, kappa / (lr c_j)) if 0 < lr c_j < kappa, else 1                  kappa = 0.01
        guard: if |Gbar_k + lam Wbar_k| > |Gbar_{k-1} + lam Wbar_{k-1}| the pairs are dropped (f = 1 until new pairs)
    W_{t+1} = W_t - lr * gauge( s_t o [ (I + U diag(f - 1) U^T) (s_t o m^_t) ] )

Why (note, Sections 3.2 and 5): on sparse data at b = 128 the step is limited by the sampling noise, not by the top
of the spectrum, so a sketch of the top eigen-directions buys nothing; what is slow at lam = 1e-2/n is the bottom of
the spectrum along which the iterates still travel, and the table gives the curvature there for free. A direction
with lr c_j < kappa contracts by about exp(-lr c_j) per update; the boost brings it to exp(-kappa).

Charged: |B_t| gradients per update and nothing else (no Hessian product, no matrix pass). Works on sparse data.
Memory: n K + (5 + 40) K d floats beyond the iterate at most. Deterministic given the seed.

Tuned (two): lr and eps_rel, the box of adam_visit centred on (0.4, 1). Default rule: (0.4, 1), a constant.
Constants: those of adam_visit; window of 10 pairs (first value tried); kappa = 0.01, max_boost = 100 and the guard
at ratio 1: ADJUSTED ON rcv1 at lam = 1e-2/n, seeds 0 to 2 (kappa among 0.003, 0.01, 0.03, 0.1, 0.3, 1; the guard
among four safeguards: see the note). No branch on the dataset.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _sl_sec  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
         "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
         "rho_pow": 1.0,
         "rank": 10, "source": "ritz", "kappa": 0.01, "max_boost": 100.0, "sec_start": 2, "gcut": 1e-6, "gate": 0.0,
         "lag": 1, "guard": 1.0}

SPEC = {
    "name": "sl_adam_ritz",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "second round of the Adam study, paper/adam/notes/v2_sparse_lowrank.md; base method adam_visit "
              "(paper/adam/notes/v2_design_adam_sparse.md); Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1, "
              "page 2 (as read for adam.py). The secant pairs from the table mean and the Rayleigh-Ritz boost were "
              "written for this study; no source was opened for them (related published ideas, NOT opened in this "
              "round: stochastic L-BFGS with averaged pairs, Anderson acceleration)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _sl_sec.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
