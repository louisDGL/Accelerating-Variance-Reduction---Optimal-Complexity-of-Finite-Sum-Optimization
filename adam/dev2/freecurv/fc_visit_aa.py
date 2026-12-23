"""fc_visit_aa: adam_visit (agent design_adam_sparse) with the acceleration wrapper of the lineage freecurv.
Label: BROAD. Every figure obtained with it on the stage A datasets is a development result (protocol A4.2).
Note: paper/adam/notes/v2_freecurv.md. Engine: _fc_sec.py (loop of _tas.py copied) and the helper _fc_accel.py.

What it keeps of Adam: the three recurrences of adam_visit between two jumps (first moment beta1 = 0.9 fed by the
visit-weighted table estimator on a fresh permutation per pass, second moment beta2 = 0.99 fed by the per-sample
second moment read off the table, exponent 1/2, bias corrections, relative epsilon, constant step, gauge).
What it does not keep: at the end of each pass, from the second pass on, and ONLY while the method contracts
slowly, the iterate is moved by a displacement that is not of the form eta P(V) m: an Anderson extrapolation
computed from the averages, over each of the last six passes, of the iterates and of the steps the method took
(_fc_accel.GradAnderson; no data access, nothing charged).

Tuned (two): lr and eps_rel, the box of adam_visit (centre (0.4, 1)). Default rule: (0.4, 1), a constant.
Constants of the wrapper, the same on all datasets, ALL ADJUSTED ON SEEDS 0 AND 1 OF THESE DATASETS (note, Section
6.3): residual = the step; win = 1 pass (0.125 to 1.5 tried on protein and w8a); mem = 6 windows (3 to 12 tried);
reg = 1e-3 (1e-5 to 1e-1 tried); cmax = 30 (5 tried: too strict); start = 2 passes; slow = 0.8 (a jump only if
the window-mean step shrank by less than a factor 0.8 per pass over the memory: 0.7 and 0.9 give the same on the
13 datasets; without the trigger a jump costs half a pass to one pass on the datasets where the base method is
fast); guard = True (a jump is undone if the next window's mean step is larger than the one before the jump);
restart = False (clearing the history after a jump loses the gain on protein and w8a).
Charged: |B_t| gradients per update, nothing else. No matrix pass. Dense and sparse data.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _fc_sec  # noqa: E402

FIXED = {"est": "visit", "init": "zero", "order": "rr", "second": "fisher", "expo": 0.5, "beta1": 0.9, "beta2": 0.99,
         "bias": True, "vmax": False, "eps": 0.0, "eps_anchor": "running", "gauge": True, "sched": "geo",
         "rho_pow": 1.0, "accel": {"resid": "step", "win": 1.0, "mem": 6, "reg": 1e-3, "cmax": 30.0, "start": 2.0, "slow": 0.8,
                   "guard": True, "restart": False}}

SPEC = {
    "name": "fc_visit_aa",
    "hypers": {"lr": {"center": 0.4, "kind": "log"}, "eps_rel": {"center": 1.0, "kind": "log"}},
    "fixed": FIXED,
    "default": lambda prob: {"lr": 0.4, "eps_rel": 1.0},
    "source": "second round of the Adam study, paper/adam/notes/v2_freecurv.md; base method adam_visit "
              "(paper/adam/notes/v2_design_adam_sparse.md); acceleration: Scieur, d'Aspremont, Bach, "
              "arXiv:1606.04133v1, Algorithm 1 (page 6) and eq. (15) (page 7), read on the rendered pages; "
              "Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 (as read for adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _fc_sec.run_fc(prob, cfg, seed, rec, SPEC["fixed"])
