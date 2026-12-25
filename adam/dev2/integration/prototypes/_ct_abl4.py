"""One more ablation of CT-Adam (dense shape): after the first pass the second moment averages the squared gradients of the table, as Adam does, instead of
the curvature: S_t = (1/n) sum_i q_i q_i^T, q_i = (Q^T R_i) (x) x_i, R_i the stored residual (the full matrix of second moments; Adam keeps its diagonal).
Everything else is unchanged: the estimate g still uses the stored curvature. S_t is recomputed exactly at every refresh and is NOT charged, which favours this arm.
Switch sq = exponent of the second moment after the first pass (0.5 as in Adam, or 1). Engine: environment variable CT_ENGINE, as in _ct_abl3."""
import numpy as np
import scipy.linalg

import _ct_abl3 as A

E, LAST = A.E, A.LAST


class Dense(A.Dense):
    def __init__(self, prob, seed, rec, opt):
        self.sq = opt.pop("sq", None)
        super().__init__(prob, seed, rec, opt)

    def second_moment(self, V, g):
        if self.sq is None or self.first:
            return super().second_moment(V, g)
        self._asked = False
        u = self.t - 1
        if u < self.next_refresh and getattr(self, "_mine", False):
            return V
        T, n = self.T, self.p.n
        T.pay()                                                         # the curvature is still needed by the estimate g
        R = T.R @ T.Q
        Z = (R[:, :, None] * self.p._X[:, None, :]).reshape(n, -1)
        V = self.o["beta2"] * V + (1.0 - self.o["beta2"]) * (Z.T @ Z / n)
        e, X = np.linalg.eigh(0.5 * (V + V.T))
        e = np.maximum(e, 0.0) + self.p.lam
        self.solve, self.root, self._mine = None, (X * (e ** -self.sq * float(e.mean()) ** (self.sq - 1.0))) @ X.T, True
        self.next_refresh = u + self.refresh
        return V


def run_mc(prob, cfg, seed, rec, opt):
    f = Dense(prob, seed, rec, {k: v for k, v in opt.items() if k != "dbg"})
    W = E.adam(prob, rec, f)
    LAST.clear(); LAST.update(f.report())
    return W
