"""quadswitch_rows: Ramp (ramp_plain / ramp_newton, unchanged) with its switch to RampNewton extended: two classes, full rows, and n >= d^2 with d <= 100 (the rules),
or n >= rows * d^2 with d <= columns (rows = 1/10, columns = 45). Agent quadswitch, 1 January 2027, after quadlook (RampNewton with its proof compiled into its loop).
Compiled, proved stops: below n = d^2, RampNewton is faster than RampSAGA for d <= 45 at both ridges and gaps (5 development tasks, row subsamples), but for d from 46
to 100 it is slower at the ridge 1/n and gap 1e-3 (and for d > 60 nearly everywhere), so columns = 100 (the switch first proposed) regresses there.
On the 41 development tasks, columns 45 and columns 100 change the same five tasks (d 22-42); no LIBSVM table changes."""
import importlib.util
from pathlib import Path

KNOBS = {"rows": 0.1, "columns": 45}          # RampNewton also when n >= rows * d^2 and d <= columns (the rules: only n >= d^2, d <= 100)


def _load(name):
    spec = importlib.util.spec_from_file_location("quadswitch_" + name, Path(__file__).resolve().parents[1] / "methods" / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_M = {}


def run(prob, knobs, seed, rec):
    if not _M:
        _M["plain"], _M["newton"] = _load("ramp_plain"), _load("ramp_newton")
    n, d = prob.n, prob.d
    if prob.K == 2 and not prob.sparse and d <= 100 and (n >= d * d or (d <= knobs["columns"] and n >= knobs["rows"] * d * d)):
        return _M["newton"].run(prob, {}, seed, rec)
    return _M["plain"].run(prob, dict(_M["plain"].KNOBS), seed, rec)
