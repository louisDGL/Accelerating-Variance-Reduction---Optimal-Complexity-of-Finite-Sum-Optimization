"""timemr_mrq: timemr_grit with the switch on (mom=0.5, restart=2), the form of Ramp chosen as usual (RampNewton unchanged)."""
import importlib.util
import os

_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "timemr_grit.py")
_spec = importlib.util.spec_from_file_location("timemr_grit_base_mrq", _f)
b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b)
SPEC = dict(b.SPEC, name="timemr_mrq")


def run(prob, cfg, seed, rec):
    return b.run(prob, cfg, seed, rec, default={"mom": 0.5, "restart": 2, "engine": ""})
