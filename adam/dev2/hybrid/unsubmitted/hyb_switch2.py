"""hyb_switch2 (lineage hybrid, second round, label OTHER): hyb_switch with another box for the switch time.
Same engine, unchanged (_hyb_switch.py): adam_curv_psi of the lineage design_adam_curv (imported, unchanged) for
`hswitch` passes, then Newton steps with full gradients and a sampled Hessian (engine of hyb_grow2, no growth,
phi = 1 for K = 2 and 0.25 otherwise) from the iterate reached. A head that reaches the target before `hswitch`
passes never switches.

The one difference with hyb_switch: the box of `hswitch` is centre 8 with ratio 2 (4, 8, 16; one extension step to
2 or 32; refinement by 2^(1/3)), where hyb_switch had ratio 4 (2, 8, 32; extension to 0.5). So the head has at
least about 1.6 passes. Reason: the registered tuning selects on passes alone, and a switch after a fraction of a
pass is Newton's method from W = 0 with the exact Hessian, which has fewer passes and many more matrix passes.
hyb_switch selected hswitch = 0.31 on mushrooms (7.3 passes + 12.5 matrix passes = 14.8, where the head alone has
7.6 + 2.0 = 9.5) and 0.5 on phishing (5.5 + 5.5 = 10.0 against 6.0 + 1.5 = 7.4).
THIS BOX WAS CHOSEN AFTER READING THE TEN-SEED RESULTS OF hyb_switch on the stage A datasets (development data,
reporting seeds included): it is a correction made while looking at these datasets, and is to be read as such.

Tuned hyperparameters (two): lr (learning rate of the head, centre 0.1, ratio 4) and hswitch (above). Default
rule: the default learning rate of adam_curv_psi and no switch (hswitch = 1e9). Everything else: hyb_switch.py and
the engine file. Dense data only. What remains of Adam: the head, entirely, for hswitch passes."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _hyb_switch as _eng  # noqa: E402

FIXED = {"head": dict(_eng._head.FIXED), "tail": dict(_eng._tail.DEFAULT_OPTS, stages=0, hmem=0.0, W0="head iterate"),
         "tail_phi": "1 if K == 2 else 0.25"}


def _default(prob):
    return {"lr": _eng._head._default(prob)["lr"], "hswitch": 1e9}


SPEC = {
    "name": "hyb_switch2",
    "hypers": {"lr": {"center": 0.1, "kind": "log"},
               "hswitch": {"center": 8.0, "kind": "log", "ratio": 2.0}},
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
