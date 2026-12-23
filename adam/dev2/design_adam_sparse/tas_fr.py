"""Ladder rung 3 (development): tas_fi.py with ONE change: a fresh permutation per pass instead of independent batches.
Same box (lr, eps_rel) centred on (0.4, 1) and same default as adam_visit.py. Engine _tas.py."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.append(_HERE)
import _tas  # noqa: E402
import adam_visit as final  # noqa: E402

SPEC = dict(final.SPEC, name="tas_fr", role="arm", fixed=dict(final.FIXED, est="saga", init="full", order="rr"),
            source="ablation ladder of adam_visit (paper/adam/notes/v2_design_adam_sparse.md)")


def run(prob, cfg, seed, rec):
    return _tas.run_tas(prob, cfg, seed, rec, SPEC["fixed"])
