"""pol_psig_k (second round, lineage "polar", development): a NORMALIZED POLAR step of a table estimator in a counted
curvature metric. Label: BROAD. Engine: _pol_curv.py (the engine _curv.py of the lineage design_adam_curv with the
added switch `form`; its docstring defines every switch).

What it keeps of Adam and what it does not, in one sentence: it keeps a first-moment exponential average m_t of the
(table) gradient estimator (beta1 = 1 - 1/(K-1), which is 0, i.e. no first moment, for two classes) and a second-moment
exponential average V_k of a curvature statistic that preconditions the step with an exponent p in [1/2, 1], and it
leaves Adam's step W - eta P(V) m: the step is the polar factor of the whitened first moment, mapped back and given
a prescribed length on a geometric cooldown, so it is not linear in m (it is Adam's ratio with a second moment
WITHOUT memory, beta2 = 0, stacked on the metric V; Muon's step in the metric V).

    g_t      SAGA table estimator on a table that starts empty (burn-in of min(32, n/(4b)) plain minibatch steps),
             batches = a permutation part with the unvisited-fraction weight + an importance part (as adam_curv_psi)
    m_t      = beta1 m_(t-1) + (1 - beta1) g_t, bias-corrected; beta1 = 1 - 1/(K-1): 0 for K = 2, 0.5 for K = 3, 0.9 for K = 11
    V_k      = 0.5 V_(k-1) + 0.5 S_k, bias-corrected; S_k = the model-label second moment of the per-sample gradient
             (Fisher matrix = Hessian of the loss) on sampled rows at the current iterate, in KRONECKER shape
             A (x) B whenever K > 2 (ONE weighted Gram matrix per refresh, whatever K), the d x d matrix itself when
             K = 2; fed at updates 0, 8, 16, 32, ... and at least every half pass
    Z_t      = (V_hat + lam I)^(-p/2) m_hat_t  as a (K-1) x d matrix on the gauge subspace, p = 1 - psi/2,
             psi = 1 - (mean |x|^2)^2 / mean |x|^4 (the exponent rule of adam_curv_psi)
    U_t      = polar factor of Z_t (all singular values set to 1);  P_t = (V_hat + lam I)^(-p/2) U_t
    W_(t+1)  = W_t - lr q^(passes) P_t / |P_t|_Sigma,   |P|_Sigma^2 = trace(P Sigma P^T): the step changes the logits
             by lr q^(passes) in root mean square over the rows, whatever the gradient

For K = 2 the gauge subspace has one row, U_t = Z_t/|Z_t| and the step is the normalized preconditioned first moment
N_t/|N_t|_Sigma, N_t = (V_hat + lam I)^(-p) m_hat_t. Where it sits between Muon and Adam: Muon is this step with
V = I and Sigma = I; Adam with a matrix second moment is the linear step lr (V_hat)^(-1/2) m_hat (the form "clip" of
the engine, which is adam_curv_psi); here the curvature second moment has memory (beta2 = 0.5 per refresh) and the
polar normalization has none.

Tuned (two): lr (the root-mean-square change of the logits per update at the start; log box centred on 0.08) and q
(the cooldown per pass; box centred on 0.5 through 1 - q, coarse ratio 1.6: 0.6875, 0.5, 0.2).
Default rule: lr = 0.16 * 4^(psi^8), q = 0.3 + 0.4 psi. It was FITTED on the grids of the tuning seeds 0 and 1 of ten
stage A datasets (work/default_scan.py of the lineage) and was not checked on anything else.

Constants, the same on every dataset. Taken unchanged from adam_curv_psi (lineage design_adam_curv, chosen there on
the stage A datasets): beta2 = 0.5 per refresh, the refresh clock, 1024 curvature rows or 8 per dimension (4 times
as many at update 0), the burn-in (its steps keep the clipped linear form with radius 1), the importance share
0.5 psi of the batch with floor 0.1 and offset 1, the diagonal floor 0.5, the exponent rule p = 1 - psi/2.
Chosen by this lineage on the tuning seeds 0 and 1 of the ten dense stage A datasets (so ADJUSTED WHILE LOOKING AT
THESE DATASETS): the form "polar_sig" (against the linear, clipped, normalized, pure polar and ratio forms), the
Kronecker shape for K > 2, the rule beta1 = 1 - 1/(K-1) (after the values 0, 0.5, 0.7 and 0.9 were run on every dataset), the centres of the box.
Charged: gradients of the batches and of the curvature rows (passes); every weighted Gram matrix (rows/n matrix
passes). Not charged, as elsewhere in the harness: back-projections, eigendecompositions and the SVD of the
(K-1) x d whitened first moment (their time is in the loop seconds). Dense data only.
Determinism: a function of the seed on one machine; on another processor class the rounding of the linear algebra
changes the passes to 1e-6 by up to two on shuttle (measured: the same configuration and seeds on two nodes).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _pol_curv  # noqa: E402

FIXED = {"estimator": "lazy", "order": "strat", "second": "curv", "shape": "kron2", "exponent": "psi",
         "beta1": "rows", "beta2": 0.5, "bias": True, "eps": 0.0, "damp": 0.0, "damp_kind": "sigma", "damp_rel": False,
         "rows": 1024, "rows_mult": 8.0, "rows0_mult": 4.0, "refresh_first": 8, "refresh_growth": 2.0,
         "refresh_cap": 0.5, "full_max": 512, "schedule": "const", "burn": 32, "burn_div": 4, "burn_lr": 1.0,
         "burn_mult": 3.0, "clip": 1.0, "clip_q": 1.0, "clip_norm": "sigma", "curv_rows": "fresh", "rrw": True,
         "gauge": True, "law_floor": 0.1, "law_lip": 1.0, "law_metric": "euclid", "diag_floor": 0.5,
         "imp_share": 0.5, "form": "polar_sig"}


def _psi(prob):
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    return 1.0 - m1 * m1 / m2 if m2 > 0 else 0.0


def _default(prob):
    """lr = 0.16 * 4^(psi^8), q = 0.3 + 0.4 psi (prob.feature_stats: no gradient charge, its time is counted)."""
    psi = _psi(prob)
    return {"lr": 0.16 * 4.0 ** (psi ** 8), "q": 0.3 + 0.4 * psi}


SPEC = {
    "name": "pol_psig_k",
    "hypers": {"lr": {"center": 0.08, "kind": "log"}, "q": {"center": 0.5, "kind": "log1m", "ratio": 1.6}},
    "fixed": FIXED,
    "default": _default,
    "source": "second-round development method of the study (protocol, Amendments 4 to 6), label broad; engine "
              "derived from _curv.py of the lineage design_adam_curv; Adam: Kingma and Ba, arXiv:1412.6980v9, "
              "Algorithm 1, page 2 (as cited by adam/bench/methods/adam.py; not reopened by this lineage)",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _pol_curv.run_curv(prob, cfg, seed, rec, FIXED)
