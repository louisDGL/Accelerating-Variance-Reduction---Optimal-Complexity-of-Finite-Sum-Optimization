"""zm_tv_nest: adam_visit (agent design_adam_sparse; submission of 23 Dec 22:28 in the shared evaluation folder) with
one published moment law changed, lineage zoo_momentum. Label: broad. Engine: _zm_tv.py (the loop of _tas.py; with
the new switches neutral it gives the iterates of adam_visit to the last bit, checked by work/check_zm.py).

Change: NAdam's Nesterov form (Dozat 2015, Algorithm 8, with mu_t = beta1 constant): the step multiplies mbar = (1 - beta1) g_t/(1 - beta1^t) + beta1 m_t/(1 - beta1^(t+1)) instead of mhat_t.
What it keeps of Adam: keeps Adam's first- and second-moment accumulators and the step P(V) x (something), but the step multiplies a combination of m_t and g_t (Nesterov look-ahead), not m_t: it leaves A5.1 in the step.
Everything else is adam_visit's: SAGA table from zero on a fresh permutation per pass with visit weights, beta1 = 0.9,
beta2 = 0.99, exponent 1/2, bias corrections, S_t = table Fisher diagonal (unless changed above), relative eps,
gauge, constant step. Tuned (two): lr and eps_rel, the box of adam_visit centred on (0.4, 1); default rule (0.4, 1).
Constants inherited from adam_visit were ADJUSTED ON THESE DATASETS by its author (beta2, the centre); the constant
of the moment law is the paper's. Charged: |B| gradients per update; no matrix pass."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _zm_tv  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
         "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
         "rho_pow": 1.0}
FIXED.update({'law1': 'nesterov'})

SPEC = {
    "name": "zm_tv_nest",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "adam_visit of the agent design_adam_sparse (paper/adam/notes/v2_design_adam_sparse.md) with a moment "
              "law read in its paper (see _zm_tv.py and _zm_pub.py for the pages read)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _zm_tv.run_tv(prob, cfg, seed, rec, SPEC["fixed"])
