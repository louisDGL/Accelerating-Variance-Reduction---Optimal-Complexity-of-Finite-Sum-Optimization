"""zp_visit_norot: ABLATION RUNG of zp_soap_visit (lineage zoo_precond): the same file with the SOAP rotation switched
off (rotate False: Q_L = Q_R = I), everything else unchanged (visit table from zero, beta (0.9, 0.99), eps 1e-8, bias
corrections, gauge, geometric cooldown, the same box and default). It is Adam fed by the visit-weighted table with
the squared estimator as S_t: the rung below zp_soap_visit on the ladder Adam -> table -> rotation, submitted so that
the evaluator measures what the rotation is worth under the registered procedure. Label strict.

Docstring of zp_soap_visit (read with rotate False):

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

Tuned (two): lr (log, centred on 0.016) and q (log1m, centred on 0.75: coarse 0.5, 0.75, 0.875). Default rule:
(lr, q) = (0.016, 0.75), a constant. Constants and where they come from: beta1 = 0.9 (Adam's default); beta2 = 0.99
(SOAP's value at small batch, pages 19-20; also adam_visit's), CHOSEN among 0.7, 0.9, 0.95, 0.98, 0.99 on tuning
seed 0 of these datasets; eps = 1e-8 (Adam's, SOAP's); f = 10 (SOAP's); the box centre was chosen on tuning seed 0
of these datasets (pilot, note Section 3). No branch on the dataset; the only size rule is d > 1200 (identity on the
feature side), from SOAP's and Shampoo's papers.
Charged: |B_t| gradients per update, nothing else (no matrix pass, no data access beyond the residuals of the
batch: the factors are built from g_t, a K x d array). Memory: table n K, Gbar, m, V, L, R, Q_L, Q_R:
n K + 3 K d + 2 K^2 + 2 d^2 floats beyond the iterate (2 d^2 dropped when d > 1200).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zp_pub  # noqa: E402

FIXED = {"algo": "soap", "rotate": False, "est": "visit", "order": "rr", "beta1": 0.9, "beta2": 0.99, "eps": 1e-8,
         "bias": True, "freq": 10, "shampoo_beta": None, "diag_threshold": 1200, "sched": "geo", "gauge": True}

SPEC = {
    "name": "zp_visit_norot",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}, "q": {"center": 0.75, "kind": "log1m"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.016, "q": 0.75},
    "source": "second round of the Adam study, paper/adam/notes/v2_zoo_precond.md; SOAP: Vyas et al., "
              "arXiv:2409.11321v2, Algorithms 3-4 page 6 (read); estimator: adam_visit (design_adam_sparse); Adam: "
              "Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 page 2",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _zp_pub.run_zp(prob, cfg, seed, rec, FIXED)
