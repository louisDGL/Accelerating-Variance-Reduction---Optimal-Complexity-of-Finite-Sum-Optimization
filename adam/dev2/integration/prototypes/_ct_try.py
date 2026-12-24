"""Tests around _ct_adam6, dense shape: "top" (see _ct_top.py), "least" (smallest number of curvature weights paid per row read, 1/4 in the
engine), "own" = 1 (the entry written is the one the row has after its own move, as in the wide shape). Development only."""
import numpy as np
import scipy.linalg
import _ct_top as T0
import _ct_adam6 as E

LAST = E.LAST


class Tab(E.PairTable):
    """PairTable keeps own_move; the storage of H is that of the dense Table."""
    def __init__(self, prob, norm2, o, rng):
        E.Table.__init__(self, prob, norm2, o, rng)
        self.share = min(1.0, max(o["least"], o["pay"] * (prob.K - 1) * prob.d / prob.n))
    add, apply, model = E.Table.add, None, E.Table.model


class Dense(E.DenseTable):
    default, table = {**E.DENSE, "least": 0.25, "own": 0.0}, Tab

    def second_moment(self, V, g):
        due = self.next_refresh
        V = super().second_moment(V, g)
        if self.o["own"] > 0 and not self.first and self.solve is not None and self.next_refresh != due:
            K1, d = self.p.K - 1, self.p.d
            z = self.rng.choice([-1.0, 1.0], (4, K1 * d))
            Sz = (z.reshape(4 * K1, d) @ self.Sigma).reshape(4, -1)
            self.pbar = float((z * scipy.linalg.cho_solve(self.solve, Sz.T, check_finite=False).T).sum()) / (4 * K1 * float(np.trace(self.Sigma)))
        return V


def run_mc(prob, cfg, seed, rec, opt):
    o = {k: v for k, v in opt.items() if k != "dbg"}
    T0.STATE["top"] = o.pop("top", 0)
    return E.adam(prob, rec, Dense(prob, seed, rec, o))
