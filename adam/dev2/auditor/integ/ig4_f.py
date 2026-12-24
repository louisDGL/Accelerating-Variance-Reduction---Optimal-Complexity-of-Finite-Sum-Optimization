"""Audit wrapper of _ig4.run_few at the setting of the brief (Section 4). Development, not a submission."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _ig4  # noqa: E402
SET = {"fresh": True, "ridge": 1.0, "imp": 0.25, "tau0": 0.7, "shr": 1.0}
SPEC = {"name": "ig4_f", "hypers": {"lr": {"center": 0.25, "kind": "log"}}, "fixed": dict(_ig4.DEF, **SET),
        "default": lambda prob: {"lr": 0.25}, "source": "audit", "needs_dense": True, "role": "candidate"}
def run(prob, cfg, seed, rec):
    return _ig4.run_few(prob, cfg, seed, rec, dict(SET, **{k[1:]: v for k, v in cfg.items() if k.startswith("_")}))
