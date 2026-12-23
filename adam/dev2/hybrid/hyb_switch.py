"""hyb_switch (lineage hybrid, second round, label OTHER): adam_curv_psi for `hswitch` passes, then Newton steps
with full gradients and a sampled Hessian from the iterate reached. Engine: _hyb_switch.py (it imports, unchanged,
the stored engine _curv.py and the options of adam_curv_psi of the lineage design_adam_curv, and the engine
_hyb_grow_v5.py of hyb_grow2).

Why: on the stage A datasets the tail of the best table-fed Adam methods (from a gap of 1e-3 to 1e-6) already costs
no more than a Newton tail with full gradients, except on w8a, where it costs 13.5 to 15 passes + matrix passes and
the Newton tail 8 to 14.5 (note of the lineage, Section 3). The head replaces the globalization phase of Newton's
method (about 8 of its 12 gradient evaluations on w8a), the tail replaces the slow end of the head.

What remains of Adam: the head, entirely (adam_curv_psi, label of its lineage); the tail has none of Adam's
recurrences. Label "other".

Tuned hyperparameters (two): lr (the learning rate of the head, same centre as adam_curv_psi) and hswitch (passes
given to the head, box 2, 8, 32 with one extension step; a head that reaches the target earlier never switches, so
a large hswitch is adam_curv_psi alone). Default rule: lr of adam_curv_psi's default rule, hswitch = 1e9 (no
switch). Fixed constants: those of adam_curv_psi (its FIXED) and of the engine _hyb_grow_v5.py (DEFAULT_OPTS with
stages 0, hmem 0), and the rule for phi of the engine file (1 for K = 2, else 0.25; chosen on seeds 0 and 1 of w8a).
The registered tuning selects on passes alone: where the switch lowers the passes and raises the matrix passes more
(phishing on seeds 0 and 1: 5 to 6 passes + 3.75 to 4.75 against 6 + 1.37) the selection can prefer it.
Dense data only (as both parents)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _hyb_switch as _eng  # noqa: E402

FIXED = {"head": dict(_eng._head.FIXED), "tail": dict(_eng._tail.DEFAULT_OPTS, stages=0, hmem=0.0, W0="head iterate"),
         "tail_phi": "1 if K == 2 else 0.25"}


def _default(prob):
    return {"lr": _eng._head._default(prob)["lr"], "hswitch": 1e9}


SPEC = {
    "name": "hyb_switch",
    "hypers": {"lr": {"center": 0.1, "kind": "log"},
               "hswitch": {"center": 8.0, "kind": "log"}},
    "fixed": FIXED,
    "default": _default,
    "source": "lineage hybrid of the second round (v2_hybrid.md): head = adam_curv_psi of the lineage "
              "design_adam_curv (Adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1), tail = hyb_grow2 without "
              "growth; a switch from a first-order head to a Newton tail is a classical two-phase scheme, no "
              "specific source opened for it",
    "needs_dense": True,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _eng.run_switch(prob, cfg, seed, rec)
