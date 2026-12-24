"""Ablation of CT-Adam: the engine (environment variable CT_ENGINE, default _ct_adam3) with one part changed at a time. Switches in opt: any option of the engine, and
theta (fixed coefficient), weight ("one": the whole difference is applied; "bn": b/n, a plain table), radius ("flat": the same radius for every row),
measured (False: a row's own ratio is not used, only its length), metric ("flat": classes weighted equally in the length of a step),
p_end (exponent after the first pass)."""
import importlib
import os

import numpy as np

E = importlib.import_module(os.environ.get("CT_ENGINE", "_ct_adam3"))

LAST = {}


class Val(E.Validity):
    flat = False
    measured = True

    def expired(self, k, seen, b, ahead, most):
        if not self.measured:
            self.twice[:] = False
        return super().expired(np.full_like(k, 0.5) if self.flat else k, seen, b, ahead, most)


class Dense(E.DenseTable):
    def __init__(self, prob, seed, rec, opt):
        sw = {k: opt.pop(k) for k in ("theta", "weight", "radius", "measured", "metric", "p_end") if k in opt}
        super().__init__(prob, seed, rec, opt)
        self.sw = sw
        self.val.__class__ = Val
        self.val.flat, self.val.measured = sw.get("radius") == "flat", sw.get("measured", True)

    def gradient(self, W):
        if "theta" in self.sw:                                          # tn/td replaced so that the regression returns the wanted value
            self.theta = self.sw["theta"]
            self.tn, self.td = 0.0, 0.0
        return super().gradient(W)

    @property
    def theta(self):
        return self.sw["theta"] if "theta" in getattr(self, "sw", {}) else self._theta

    @theta.setter
    def theta(self, x):
        self._theta = x

    @property
    def left(self):                                                     # u, read when the visit weight u/n is formed
        w = getattr(self, "sw", {}).get("weight")
        if w and getattr(self, "_asked", False):
            return self.p.n if w == "one" else self.p.b
        return self._left

    @left.setter
    def left(self, x):
        self._left = x

    def rows(self):
        self._asked = False
        out = super().rows()
        self._asked = True
        return out

    def second_moment(self, V, g):
        self._asked = False
        pe = self.sw.get("p_end")
        if pe is None or self.first:
            return super().second_moment(V, g)
        u = self.t - 1
        due = not (u < self.next_refresh and self.root is not None and getattr(self, "_mine", False))
        if not due:
            return V
        self.T.pay()
        V = self.o["beta2"] * V + (1.0 - self.o["beta2"]) * self.T.H
        e, X = np.linalg.eigh(0.5 * (V + V.T))
        e = np.maximum(e, 0.0) + self.p.lam
        self.solve, self.root, self._mine = None, (X * (e ** -pe * float(e.mean()) ** (pe - 1.0))) @ X.T, True
        self.next_refresh = u + min(self.refresh, max(1, u))
        return V

    def step(self, m, V):
        if self.sw.get("metric") == "flat":
            keep = self.T.psum
            self.T.psum = np.full(self.p.K, self.T.nseen / self.p.K)
            try:
                return super().step(m, V)
            finally:
                self.T.psum = keep
        return super().step(m, V)


def run_mc(prob, cfg, seed, rec, opt):
    f = Dense(prob, seed, rec, {k: v for k, v in opt.items() if k != "dbg"})
    W = E.adam(prob, rec, f)
    LAST.clear(); LAST.update(f.report())
    return W
