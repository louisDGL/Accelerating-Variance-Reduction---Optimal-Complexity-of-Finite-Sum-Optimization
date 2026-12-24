"""Test of one rule of _ct_adam6: which changes of curvature are paid when they exceed the budget. {"top": 0} the engine (a random draw without
bias); {"top": 1} after the first pass, the largest changes, in full; {"top": 2} the same during the first pass too. Development only."""
import numpy as np
import _ct_adam6 as E

LAST = E.LAST
STATE = {"top": 0, "full": False}
draw, pay = E.thinned, E.Table.pay


def thinned(change, old, size, budget, rng):
    if STATE["top"] == 0 or (STATE["top"] == 1 and not STATE["full"]):
        return draw(change, old, size, budget, rng)
    k = max(1, int(round(budget)))
    cut = np.partition(size.ravel(), size.size - k)[size.size - k]
    return np.where(size >= max(cut, 1e-300), change, 0.0)


def paying(self):
    STATE["full"] = self.nseen == self.p.n
    pay(self)


E.thinned, E.Table.pay = thinned, paying


def run_mc(prob, cfg, seed, rec, opt):
    o = {k: v for k, v in opt.items() if k != "dbg"}
    STATE["top"] = o.pop("top", 0)
    return E.run_mc(prob, cfg, seed, rec, o)
