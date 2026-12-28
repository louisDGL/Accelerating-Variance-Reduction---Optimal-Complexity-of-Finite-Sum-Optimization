"""timemr_grit: compiled Ramp (a private copy of adam/recognized/grit*, in the folder of the agent timemr) with one change behind a switch, the end-of-pass change of smallridge_mr:
at the end of each later pass, with D_T = W_T - W_{T-1} (the displacement of the pass) and J the table's mean gradient,
  restart=2: if <D_T, D_{T-1}> < 0 (diagonal norm of P^-1), the counter Te that sets the growth of the step (eta = growth (c + Te - 1) / mean curvature) is halved (at least 1);
  mom=m:     if <D_T, D_{T-1}> > 0 and <J + lam W, D_T> < 0, W += m D_T.
Only the RampSAGA forms (grit2.c, gritk.c) carry it; RampNewton is unchanged. With mom=0 restart=0 (the default here) it is Ramp itself."""
import importlib.util
import os

_COPY = os.path.join(os.path.expanduser("~"), "adam-study-v2", "explore", "timemr", "c", "grit.py")
_spec = importlib.util.spec_from_file_location("timemr_grit_copy", _COPY)
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)
g.lib()                                                      # compiled once, before the processes start

DEFAULT = {"mom": 0.0, "restart": 0, "engine": ""}
SPEC = dict(g.SPEC, name="timemr_grit", source="Ramp of this study with the end-of-pass change of smallridge_mr behind a switch")


def run(prob, cfg, seed, rec, default=DEFAULT):
    cfg = {**default, **(cfg or {})}
    mom, rs, eng = float(cfg.pop("mom")), int(float(cfg.pop("restart"))), cfg.pop("engine")
    if eng:
        cfg["engine"] = eng
    old = os.environ.get("GRIT_MR")
    if mom > 0 or rs > 0:
        os.environ["GRIT_MR"] = f"{mom!r},{rs}"
    else:
        os.environ.pop("GRIT_MR", None)
    try:
        return g.run(prob, cfg, seed, rec)
    finally:
        if old is None: os.environ.pop("GRIT_MR", None)
        else: os.environ["GRIT_MR"] = old
