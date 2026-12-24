import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _sd_diag
def run(prob, cfg, seed, rec):
    c = dict(cfg)
    if "c" in c: c["lr"] = _sd_diag.step_rule(prob, c.pop("c"))
    return _sd_diag.run_diag(prob, c, seed, rec, {})
