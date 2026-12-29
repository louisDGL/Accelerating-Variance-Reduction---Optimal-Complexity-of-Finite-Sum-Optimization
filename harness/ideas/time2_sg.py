"""time2_sg: time2_grit with the safeguard ON (safe=2, bx=1), RampSAGA on every task (as group8_ramp[safe=2,bx=1])."""
import importlib.util
import os

_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "time2_grit.py")
_spec = importlib.util.spec_from_file_location("time2_grit_base_time2_sg", _f)
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)
SPEC = dict(b.SPEC, name="time2_sg")


def run(prob, cfg, seed, rec):
    return b.run(prob, cfg, seed, rec, default=dict(b.DEFAULT, **{"safe": 2, "bx": 1, "engine": "ramp"}))
