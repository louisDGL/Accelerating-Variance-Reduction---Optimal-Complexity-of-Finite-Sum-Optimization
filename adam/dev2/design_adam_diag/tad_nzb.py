"""Development method of the second round (agent design_adam_diag): diagonal Adam fed by a SAGA table, engine _tad.py.
Second moment fed by S_t = g_t^2 + c^2 F_t / b with c = 11.3137 (fixed): see the engine, feed "noise". The other switches:
table filled during the first pass, stratified sampler with the law gradnorm, and table_adam's beta1 = beta2 = 0.7,
eps = 0, bias corrections, geometric cooldown, gauge projection. Tuned: lr and q, the box of table_adam.py.
Development result only (protocol, Amendment 4)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tad  # noqa: E402

C = 11.3137
SPEC = {
    "name": "tad_nzb",
    "hypers": {"lr": {"center": 0.016, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}},
    "fixed": dict(_tad.TABLE_ADAM, est="lazy", order="strat", law="gradnorm", feed="noise"),
    "default": lambda prob: {"lr": 0.016, "q": 0.75},
    "source": "second-round design of the study (paper/adam/notes/v2_design_adam_diag.md); Adam: Kingma and Ba, "
              "arXiv:1412.6980v9, Algorithm 1 (read by the author of adam.py)",
    "needs_dense": False,
    "role": "arm",
}


def run(prob, cfg, seed, rec):
    return _tad.run_tad(prob, dict(cfg, c=C), seed, rec, SPEC["fixed"])
