"""time2_grit: compiled Ramp (a private copy, in the folder of the agent time2, of the copy of the agent timemr) with two changes behind switches:
  GRIT_MR="mom,restart": the end-of-pass extrapolation of smallridge_mr (agent timemr);
  GRIT_SG="safe,bx[,gen]": the per-group safeguard of group8_ramp: each group of 8 rows has its move multiplied by min(1, (1 + beta a) / (a omega)) (safe = 2), omega the
  measured overlap of that group, a = step times curvature of its rows; bx = 1: shortened groups leave the running mean that sets beta. Only RampSAGA (grit2.c, gritk.c).
  In grit2.c (two classes) the switch also forces the general loops for d <= 40 (gen = 1 alone: general loops, no safeguard; a control for the timings).
With all knobs at 0 it is Ramp itself."""
import importlib.util
import os

_COPY = os.path.join(os.path.expanduser("~"), "adam-study-v2", "explore", "time2", "c", "grit.py")
_spec = importlib.util.spec_from_file_location("time2_grit_copy", _COPY)
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)
g.lib()                                                      # compiled once, before the processes start

DEFAULT = {"mom": 0.0, "restart": 0, "safe": 0, "bx": 0, "gen": 0, "engine": ""}
SPEC = dict(g.SPEC, name="time2_grit", source="Ramp of this study with the end-of-pass change of smallridge_mr and the group safeguard of group8_ramp behind switches")


def run(prob, cfg, seed, rec, default=DEFAULT):
    cfg = {**default, **(cfg or {})}
    mom, rs, eng = float(cfg.pop("mom")), int(float(cfg.pop("restart"))), cfg.pop("engine")
    sf, bx, gen = int(float(cfg.pop("safe"))), int(float(cfg.pop("bx"))), int(float(cfg.pop("gen")))
    if eng:
        cfg["engine"] = eng
    old = {k: os.environ.get(k) for k in ("GRIT_MR", "GRIT_SG")}
    os.environ.pop("GRIT_MR", None); os.environ.pop("GRIT_SG", None)
    if mom > 0 or rs > 0:
        os.environ["GRIT_MR"] = f"{mom!r},{rs}"
    if sf > 0 or gen > 0:
        os.environ["GRIT_SG"] = f"{sf},{bx},{gen}"
    try:
        return g.run(prob, cfg, seed, rec)
    finally:
        for k, v in old.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
