"""zv_vradam_sr: VRADAM (zv_vradam.py: Wang and Klabjan, arXiv:2210.05607v2, Algorithm 2, Option A) with the
residuals of the snapshot kept (n K floats, the memory of a SAGA table) instead of recomputed: the same iteration,
charged |B| gradients per inner step instead of 2|B|, plus n per snapshot. Implementation variant in the baseline's
favour, as lsvrg_sr.py is for lsvrg.py (README Section 12); it is not a form printed in the source. Lineage zoo_vr.
Tuned, box and default: those of zv_vradam.py."""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_spec = importlib.util.spec_from_file_location(
    "zv_vradam_base", os.path.join(os.path.dirname(os.path.abspath(__file__)), "zv_vradam.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

SPEC = {
    "name": "zv_vradam_sr",
    "hypers": {k: dict(v) for k, v in base.SPEC["hypers"].items()},
    "fixed": dict(base.SPEC["fixed"], snapshot_residuals="stored (n K floats; |B| per inner step)"),
    "default": base.SPEC["default"],
    "source": base.SPEC["source"] + "; snapshot residuals stored (implementation variant of the study, in the "
              "baseline's favour, as lsvrg_sr.py)",
    "needs_dense": False,
    "role": "published",
}


def run(prob, cfg, seed, rec):
    return base.run(prob, cfg, seed, rec, stored=True)
