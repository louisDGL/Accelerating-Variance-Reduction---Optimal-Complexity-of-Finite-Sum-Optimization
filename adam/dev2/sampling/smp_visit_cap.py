"""smp_visit_cap (second round, lineage "sampling", development): the method adam_visit of design_adam_sparse
(submission 1223-222844; every option, constant, box and default rule of that file is kept) with ONE change, in
the law that draws the minibatch (module _smp_law_v2.BatchLaw, law "mix", score "curv", weights "cap" with
wmax = 1, share rule "psi"). It differs from smp_visit_mix (same lineage) by the weight of the rows already
visited in the pass only.

    adam_visit:  the batch is a block of b rows of a fresh permutation per pass; the table correction carries the
                 visit weight u/n (u = rows not yet visited in the pass);
    this file:   b_imp = round(b * 0.5 * psi) rows of the batch are independent draws from
                 p_i = 0.9 s_i / sum(s) + 0.1 / n, s_i = (kappa_i + mean kappa) |x_i|^2 (kappa_i = 1 - |p_i|^2 at the
                 table point of row i), the other b - b_imp rows walk through the permutation;
                 a row j NOT yet visited in the pass is weighted by 1/(n Q_j),
                 Q_j = ((b - b_imp)/b)/u + (b_imp/b) p_j (the density of the mixture actually sampled);
                 a row ALREADY visited in the pass is weighted by min(1/(n Q_j), 1), Q_j = (b_imp/b) p_j: the
                 exactly unbiased weight when it is below the plain SAGA weight 1, the plain SAGA weight otherwise
                 (smp_visit_mix gives these rows the weight 0, the exactly unbiased law gives them 1/(n Q_j), which
                 can be as large as b/(b_imp * 0.1)).
    psi = 1 - (mean |x|^2)^2 / mean |x|^4: 0 for rows of equal norm, and then b_imp = 0 and this file IS adam_visit
    (same iterates; this is the case of rcv1 and realsim, whose rows are normalized).
The estimator is biased (rows of low score already visited are under-weighted); the weights are bounded by
max(1, b/(b - b_imp)).

Adam's three recurrences are those of adam_visit, unchanged (engine _smp_tas_v2.py = _tas.py plus the estimator
"law"; the engine with the setting PLAIN is plain minibatch Adam):
    m_t = 0.9 m_{t-1} + 0.1 g_t;  V_t = 0.99 V_{t-1} + 0.01 S_t, S_t the per-sample second moment of the gradients
    stored in the table;  W_{t+1} = W_t - lr gauge(m^_t / (sqrt(V^_t) + eps_t)), eps_t = eps_rel sqrt(mean V^_t).
All three survive, exponent 1/2, bias corrections, V not frozen. Not Adam's: g_t, S_t, the rule of eps, the gauge.

Tuned (two): lr and eps_rel, box centred on (0.4, 1). Default rule: (0.4, 1). Constants of the law: share 0.5 psi,
floor 0.1 and curvature offset 1: those of adam_curv_psi (design_adam_curv), unchanged; the cap 1 was chosen among
0 (smp_visit_mix), 1, 2, 4, 8 and infinity on the stage A datasets (tuning seeds 0 to 5, note
paper/adam/notes/v2_sampling.md, Section 4): ADJUSTED ON THESE DATASETS.
Charged: one gradient per distinct row of each batch; no matrix pass. Two new files are loaded: the engine
_smp_tas_v2.py and the helper _smp_law_v2.py that it imports.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _smp_tas_v2 as _smp_tas  # noqa: E402

LAW = {"law": "mix", "score": "curv", "weights": "cap", "wmax": 1.0, "share": 0.5, "share_rule": "psi",
       "floor": 0.1, "lip": 1.0, "power": 1.0}
FIXED = {"est": "law", "law": LAW, "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9,
         "beta2": 0.99, "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True,
         "sched": "geo", "rho_pow": 1.0}

SPEC = {
    "name": "smp_visit_cap",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "second-round development method of the study: adam_visit (design_adam_sparse) with the batch law of "
              "the lineage sampling (paper/adam/notes/v2_sampling.md); Adam: Kingma and Ba, arXiv:1412.6980v9, "
              "Algorithm 1, page 2 (as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _smp_tas.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
