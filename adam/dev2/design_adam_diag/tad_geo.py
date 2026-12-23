"""Second-round design "diagonal Adam fed by a table" (agent design_adam_diag; engine _tad.py): the method of
tad_gate.py with the ungated geometric cooldown eta_t = lr q^(t b/n) of table_adam.py (rung of the ablation ladder
just before the gate; same switches as the earlier development file tad_lazy.py). Adam's three recurrences with
beta1 = beta2 = 0.7, exponent 1/2, eps = 0, bias corrections; g_t the SAGA table estimator with the table filled
during the first pass; stratified batches, half through a permutation, half drawn proportionally to |R_i| |x_i|;
gauge projection. Tuned: lr and q in the box of table_adam.py. Development result only (protocol, Amendment 4)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tad  # noqa: E402

SPEC = {
    "name": "tad_geo",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": dict(_tad.TABLE_ADAM, **{"est": "lazy", "order": "strat", "law": "gradnorm"}),
    "default": lambda prob: {"lr": 0.016, "q": 0.75},
    "source": "second-round design of the study (paper/adam/notes/v2_design_adam_diag.md); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1 (read by the author of adam.py)",
    "needs_dense": False,
    "role": "candidate",
}


def run(prob, cfg, seed, rec):
    return _tad.run_tad(prob, cfg, seed, rec, SPEC["fixed"])
