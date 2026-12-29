"""time2_rs: time2_grit with both switches OFF, RampSAGA on every task (as group8_ramp)."""
import importlib.util
import os

_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "time2_grit.py")
_spec = importlib.util.spec_from_file_location("time2_grit_base_time2_rs", _f)
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)
SPEC = dict(b.SPEC, name="time2_rs")


def run(prob, cfg, seed, rec):
    return b.run(prob, cfg, seed, rec, default=dict(b.DEFAULT, **{"engine": "ramp"}))
