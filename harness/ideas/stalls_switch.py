"""stalls_switch: Ramp (ramp_plain / ramp_newton, unchanged) with its switch to RampNewton moved from n >= d^2 to n >= rows * d^2 (rows = 1/2), for two classes,
full rows and d <= 100. Reason (agent stalls, 1 January 2027): RampSAGA stalls or crawls at the ridge 1e-2/n on tables whose rows have many exact copies and whose
columns are collinear (kc2: n = 469, d = 22, just below the old threshold 484); RampNewton does not. Only tasks with rows * d^2 <= n < d^2 change."""
import importlib.util
from pathlib import Path

KNOBS = {"rows": 0.5}          # RampNewton when n >= rows * d^2 (the rules: 1)


def _load(name):
    spec = importlib.util.spec_from_file_location("stalls_" + name, Path(__file__).resolve().parents[1] / "methods" / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_M = {}


def run(prob, knobs, seed, rec):
    if not _M:
        _M["plain"], _M["newton"] = _load("ramp_plain"), _load("ramp_newton")
    if prob.K == 2 and not prob.sparse and prob.n >= knobs["rows"] * prob.d * prob.d and prob.d <= 100:
        return _M["newton"].run(prob, {}, seed, rec)
    return _M["plain"].run(prob, dict(_M["plain"].KNOBS), seed, rec)
