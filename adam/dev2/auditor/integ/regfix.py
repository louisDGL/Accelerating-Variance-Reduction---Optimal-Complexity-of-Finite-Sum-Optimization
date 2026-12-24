"""A run that reaches 1e-9 stops; when that happens before the next checkpoint of the registered grid, the registered figure is the value at that next
checkpoint: passes = the checkpoint, matrix passes = extrapolated at the mean rate of the run (at most half a pass of extrapolation below 8 passes)."""
import math
REG = [1.5 + 0.5 * i for i in range(14)] + list(range(9, 101))
def fix(r):
    if r.get("reg") is None and r.get("fine") is not None and (r.get("end") or 1) <= 1.0000001e-9:
        c = next(x for x in REG if x >= r["endp"]); r["reg"] = c + r["mat"] * c / r["endp"]
    return r
