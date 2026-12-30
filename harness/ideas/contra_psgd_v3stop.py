"""contra_psgd_v3stop: rivals2_muon (muon_v3's update rule, unchanged: the file is loaded and run as it is) with the same end rule as psgd_net2 and
psgd_mrr: the run ends at hor + 3 ema + .5 passes when the schedule (lin, cos, wsd) has reached 0. Used by the contradictor of `psgd` so that a grid of
muon_v3 settings costs what the same grid of PSGD-Kron settings costs; changes no figure at levels reached before the end."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("contra_psgd_v3_inner", Path(__file__).resolve().parent / "rivals2_muon.py")
_M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_M)

KNOBS = dict(_M.KNOBS)


class _Stop:
    def __init__(self, rec, end):
        self._r, self._end = rec, end

    def __getattr__(self, k):
        return getattr(self._r, k)

    def __call__(self, w):
        return self._r(w) or self._r.passes() > self._end


def run(prob, o, seed, rec):
    end = o["hor"] + 3 * o["ema"] + 0.5 if o["sched"] in ("lin", "cos", "wsd") else float("inf")
    return _M.run(prob, o, seed, _Stop(rec, end))
