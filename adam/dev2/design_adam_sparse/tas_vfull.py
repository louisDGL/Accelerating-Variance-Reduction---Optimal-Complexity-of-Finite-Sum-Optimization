"""Removal ablation (development): adam_visit.py with the table filled at W_0 by one charged pass instead of the zero table.
Same box (lr, eps_rel) centred on (0.4, 1) and same default as adam_visit.py. Engine _tas.py."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tas  # noqa: E402
import adam_visit as final  # noqa: E402

SPEC = dict(final.SPEC, name="tas_vfull", role="arm", fixed=dict(final.FIXED, init="full"),
            source="ablation ladder of adam_visit (paper/adam/notes/v2_design_adam_sparse.md)")


def run(prob, cfg, seed, rec):
    return _tas.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
