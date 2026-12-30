"""psgd_mrr: rivals_muon (muon_v2's update rule, unchanged: the file is loaded and run as it is) with the rows reshuffled once per pass (rr = 1: a fresh
permutation per pass cut in blocks of b, adam/bench/core.py order "rr"), so that it is compared with psgd_net on the same sampling. bend > 0 (batch
ramp) keeps rivals_muon's own iid draws (no reshuffling there). As psgd_net, the run ends at hor + 3 ema + .5 passes when the schedule (lin, cos, wsd)
has reached 0 (the point no longer moves but for the EMA's tail; saves compute, changes no figure at the levels reached before)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("psgd_mrr_inner", Path(__file__).resolve().parent / "rivals_muon.py")
_M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_M)

KNOBS = dict(_M.KNOBS, rr=1)


class _Shuffled:
    def __init__(self, p):
        self._p = p

    def __getattr__(self, k):
        return getattr(self._p, k)

    def batches(self, seed, b=None, order="rr"):
        return self._p.batches(seed, b, "rr")


class _Stop:
    def __init__(self, rec, end):
        self._r, self._end = rec, end

    def __getattr__(self, k):
        return getattr(self._r, k)

    def __call__(self, w):
        return self._r(w) or self._r.passes() > self._end


def run(prob, o, seed, rec):
    o = dict(o)
    rr = int(o.pop("rr"))
    end = o["hor"] + 3 * o["ema"] + 0.5 if o["sched"] in ("lin", "cos", "wsd") else float("inf")
    return _M.run(_Shuffled(prob) if rr else prob, o, seed, _Stop(rec, end))
