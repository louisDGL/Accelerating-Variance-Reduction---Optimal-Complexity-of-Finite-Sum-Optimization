"""zp_soapi_visit: version 4 of zp_soap_visit = version 3 (zp_soapd_visit: same rotation switches, beta2 rule, decay
box) with a different batch law and estimator (engine _zp_pub4.py, est "visit_imp"): each update takes b - b//2 rows
as the next block of a running permutation, weighted by the visit weight rho_t of adam_visit, and b//2 rows drawn
independently with probability q_i = 1/(2n) + a_i/(2 sum a), a_i = |T_i| |x_i| (stored gradient norm), weighted by
1/(n q_i); g_t = Gbar + lam W + the size-weighted average of the two corrections; the residuals of the distinct rows
are charged; the row norms come from prob.feature_stats() (no charge, time counted). The batch law is the one of
tad_floor (lineage design_adam_diag) and of the "strat" order of _wcs.py; its combination with the visit weights is
ours. CHOSEN ON THESE DATASETS: pilot on tuning seeds 0 and 1 (note Section 3), best configuration per dataset of 12,
against the same method without it: mushrooms 8.5 against 12.5 passes, phishing 9.0 against 10.5, shuttle 20.5
against 34.5, protein 23 against 25, w8a 17.0 (both seeds reach). Strict label: Adam's three recurrences unchanged
from version 1 (only g_t and its batch law change).

Docstring of version 3 (zp_soapd_visit):

zp_soapd_visit: version 3 of zp_soap_visit, identical to zp_soapf_visit (same engine _zp_pub2.py, same switches)
except for the parametrization of the tuned cooldown: the second tuned hyperparameter is the decay rate
d = -ln q per pass (kind "log", ratio 4, centred on 0.35: coarse q = 0.916, 0.705, 0.247) instead of q (kind
"log1m", centred on 0.75: coarse q = 0.875, 0.75, 0.5). Reason: in the evaluator's tuning of versions 1 and 2 the
selected q was the lowest value of the refinement, 0.370, on six datasets of twelve (codrna, ijcnn1, seismic, connect4,
rcv1, realsim): the log1m box cannot go lower without leaving (0, 1) at its extension, while the log box of d can.
The lr box is centred on 0.032 (coarse 0.004, 0.016, 0.064, 0.256; selected values of version 1: 0.0048 to 0.215).
Both centres were CHOSEN ON THESE DATASETS (evaluator's selections of versions 1 and 2). Default rule: (lr, d) =
(0.032, 0.35), a constant (q = 0.705).

Docstring of version 2 (zp_soapf_visit):

zp_soapf_visit: SOAP fed by the SAGA table with visit weights, version 2 of zp_soap_visit (same recurrences) with
two changes: (1) when K d <= 600 the rotation acts on the flattened K d vector (one factor P = EMA of vec(g) vec(g)^T
and its eigenbasis, the full-matrix version of SOAP's rotation) instead of the Kronecker pair (Q_L, Q_R); (2) beta2
follows a rule, beta2 = 1 - 4 b/n clipped to [0.9, 0.999] (the second moment and the factors average over a quarter of
a pass). Engine: _zp_pub2.py (switches full_threshold = 600 and beta2_frac = 0.25); _zp_pub2.PLAIN = _zp_pub.PLAIN
is adam.py. Both changes were CHOSEN ON THESE DATASETS (tuning seed 0, note Section 3): the full rotation took
shuttle from 81 to 33 passes and connect4 from 7.5 to 5.5 but protein from 25 to 45 (hence the threshold 600, below
protein's K d = 1068 and above sensorless's 528); the beta2 rule took mushrooms from 24 to 9 passes and phishing from
17 to 9 against beta2 = 0.99 while keeping beta2 near 0.99 on the datasets with many updates per pass.

Docstring of version 1 (zp_soap_visit), whose description holds with the two changes above:

zp_soap_visit: SOAP fed by the SAGA table with visit weights. Second-round candidate of the lineage zoo_precond
(protocol, Amendments 4 to 6), label "strict" (Amendment 5, A5.1; Amendment 6, A6.1). Every figure obtained with it
on the stage A datasets is a development result. Note: paper/adam/notes/v2_zoo_precond.md. Engine: _zp_pub.py
(algo "soap", est "visit"); _zp_pub.PLAIN is adam.py to the last bit (checked: identical iterates).

The three recurrences of Adam (Kingma and Ba, Algorithm 1), with what is changed:

    g_t = Gbar_t + lam W_t + rho_t (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T        [changed: what g_t is]
    m_t = beta1 m_{t-1} + (1 - beta1) g_t,                         beta1 = 0.9            [Adam's, unchanged]
    V_t = beta2 V_{t-1} + (1 - beta2) S_t,  S_t = (Q_L^T g_t Q_R) o (Q_L^T g_t Q_R),   beta2 = 0.99
                                                                   [changed: S_t is the square of g_t in a rotated basis]
    W_{t+1} = W_t - eta_t gauge( Q_L [ (Q_L^T mhat_t Q_R) / (sqrt(Vhat_t) + eps) ] Q_R^T ),  eps = 1e-8
                                                                   [changed: V enters in the rotated basis; gauge]
    eta_t = lr q^(t b/n)                                           [changed: geometric cooldown]

- Rotation (SOAP, Vyas et al., arXiv:2409.11321v2, Algorithms 3 and 4, page 6): Q_L (K x K) and Q_R (d x d) are the
  eigenbases of two more exponential averages, L = beta2 L + (1 - beta2) g g^T and R = beta2 R + (1 - beta2) g^T g
  (Shampoo's factors with the decay of V), refreshed every 10 updates by one power step and a QR decomposition, first
  set by an eigendecomposition after the first update. V is not re-rotated when the basis moves (Algorithm 3). For
  d > 1200 (the sparse datasets) Q_R = I (SOAP page 7, item 3) and only the class side is rotated.
- g_t: the estimator of adam_visit (lineage design_adam_sparse, engine _tas.py, est "visit", init "zero"): table T of
  residuals starting at zero (no pass charged), a fresh permutation per pass (core.batches "rr"), the correction
  weighted by the share rho_t of the rows not yet visited in the running pass; Gbar = T^T X/n updated with the table
  and recomputed every 10 passes.
- gauge: the step is projected on 1^T S = 0 (softmax is invariant to W + 1 v^T), as table_adam.py.

Which of Adam's recurrences survive: all three, with beta1 = 0.9, beta2 = 0.99, exponent 1/2, bias corrections and
Adam's eps; V is not frozen. What is not Adam's: g_t (table estimator with visit weights), the basis in which V is
accumulated and divided (eigenbasis of the two Shampoo factors, two extra exponential averages of g g^T and g^T g),
the gauge projection, the geometric cooldown. Switch setting that is Adam: _zp_pub.PLAIN (rotate False, est
"minibatch", order "iid", (0.9, 0.999, 1e-8), schedule lr/(1 + t b/n), no gauge).

Tuned (two): lr (log, centred on 0.016 in version 1, 0.02 in version 2) and q (log1m, centred on 0.75: coarse 0.5,
0.75, 0.875). Default rule: (lr, q) = (0.016, 0.75) in version 1, (0.02, 0.75) in version 2, a constant. Constants and where they come from: beta1 = 0.9 (Adam's default); beta2 = 0.99
(SOAP's value at small batch, pages 19-20; also adam_visit's), CHOSEN among 0.7, 0.9, 0.95, 0.98, 0.99 on tuning
seed 0 of these datasets; eps = 1e-8 (Adam's, SOAP's); f = 10 (SOAP's); the box centre was chosen on tuning seed 0
of these datasets (pilot, note Section 3). No branch on the dataset; the only size rule is d > 1200 (identity on the
feature side), from SOAP's and Shampoo's papers.
Charged: |B_t| gradients per update, nothing else (no matrix pass, no data access beyond the residuals of the
batch: the factors are built from g_t, a K x d array). Memory: table n K, Gbar, m, V, L, R, Q_L, Q_R:
n K + 3 K d + 2 K^2 + 2 d^2 floats beyond the iterate (2 d^2 dropped when d > 1200).
"""
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zp_pub4  # noqa: E402

FIXED = {"algo": "soap", "rotate": True, "est": "visit_imp", "order": "rr", "beta1": 0.9, "beta2": 0.99, "eps": 1e-8,
         "bias": True, "freq": 10, "shampoo_beta": None, "diag_threshold": 1200, "sched": "geo", "gauge": True,
         "full_threshold": 600, "beta2_frac": 0.25, "beta2_min": 0.9, "beta2_max": 0.999}

SPEC = {
    "name": "zp_soapi_visit",
    "hypers": {"lr": {"center": 0.032, "kind": "log"}, "decay": {"center": 0.35, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.032, "decay": 0.35},
    "source": "second round of the Adam study, paper/adam/notes/v2_zoo_precond.md; SOAP: Vyas et al., "
              "arXiv:2409.11321v2, Algorithms 3-4 page 6 (read); estimator: adam_visit (design_adam_sparse); Adam: "
              "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    c = {k: v for k, v in cfg.items() if k != "decay"}
    c["q"] = math.exp(-float(cfg["decay"]))           # eta_t = lr q^(t b/n) = lr exp(-decay t b/n)
    return _zp_pub4.run_zp(prob, c, seed, rec, FIXED)
