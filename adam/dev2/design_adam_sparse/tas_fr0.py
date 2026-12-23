"""Ladder rung 4 (development): tas_fr.py with ONE change: the table starts at zero and no initial pass is charged
(plain SAGA estimator, the convention of SketchySAGA). adam_visit.py is this file with ONE change: the visit weights.
Same box (lr, eps_rel) centred on (0.4, 1) and same default as adam_visit.py. Engine _tas.py."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tas  # noqa: E402
import adam_visit as final  # noqa: E402

SPEC = dict(final.SPEC, name="tas_fr0", role="arm", fixed=dict(final.FIXED, est="saga", init="zero", order="rr"),
            source="ablation ladder of adam_visit (paper/adam/notes/v2_design_adam_sparse.md)")


def run(prob, cfg, seed, rec):
    return _tas.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
