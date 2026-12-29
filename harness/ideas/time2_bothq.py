"""time2_bothq: time2_grit with both ON, usual choice of form."""
import importlib.util
import os

_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "time2_grit.py")
_spec = importlib.util.spec_from_file_location("time2_grit_base_time2_bothq", _f)
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)
SPEC = dict(b.SPEC, name="time2_bothq")


def run(prob, cfg, seed, rec):
    return b.run(prob, cfg, seed, rec, default=dict(b.DEFAULT, **{"safe": 2, "bx": 1, "mom": 0.5, "restart": 2}))
