"""CT-Adam, shape for dense data with many unknowns, D = (K - 1) d > 1,024: class Wide2. It is the class Wide of _ct_adam12.py with ONE rule added.

THE RULE (function `step`). Through a column that a few rows hold, no row met moves its logits by more than `cap` x `radius` in one update: where the step of
the model would do more, that column of the step is shortened, and only that column. "A few rows hold the column": its largest entry, squared, is at least
`far` times its mean square over the rows met (far = 50: the largest entry is 7 times the root mean square; a feature present on fewer than 2 % of the rows).

WHY. With columns scaled to unit variance, a feature that is zero on nearly all the rows is very large on the few others (up to n^(1/2)). Along such a column the
model is the loss of a few rows plus the ridge. When these rows are classified with confidence, rightly or wrongly, their curvature p_a p_c is about zero: the
model along the column has the slope of a few rows and the curvature of the ridge, and its step is hundreds of logit units long where the quadratic model of a
row is good for about one. _ct_adam12 then shortens the WHOLE step (its limit on the path): every direction waits for a few columns. The cap is the same
safeguard applied where it is needed: `radius` is already the distance beyond which _ct_adam12 holds an entry out of date, and `cap` counts in that unit.

WHY ONLY THESE COLUMNS. Shortening the columns of a step one by one changes its direction. On columns shaped like a bell and correlated with each other the
long step is right: the cap applied to every column diverges on two generated cells (six seeds of six), and the condition above removes that. The condition
does not depend on n for a bell-shaped column (its largest entry stays below 7 root mean squares).

KNOWN FAILURE. With the small ridge (1e-2 / n) on image-like data the cap cuts a quarter to a third of the columns in every update and the runs are
unstable: the gap RISES again, after reaching 1e-3 on the full image task (two seeds of three) and without reaching it on smaller image cells, where Wide
goes down slowly. Option `many` = 0.25 gives the cap up in an update where it would cut more than a quarter of the columns: it removes most of that rise,
but it loses seeds with the ridge 1 / n (two of six at 1e-6 on the image task, one of three at 1e-3 on a 3,000-row image cell). It is off by default
(`many` = 1). USE THIS CLASS WITH THE RIDGE 1 / n ONLY. See paper/adam/notes/v3_r5_wide.md.

The largest entry and the mean square of each column are taken from the rows read in the first pass, as _ct_adam12 does for their lengths; after a cut the
predicted gradient is computed again (one product with the pair matrices, no data read).

EASY TO CHANGE. `batch` is the only place that states the batch rule. How the rows not read yet are represented in g_t is not touched here: it stays in
Dense.gradient of _ct_adam12, and the first pass with it.

OPTION `single`: the pair matrices in single precision (half of the main memory term K(K-1)/2 d^2). NOT SAFE: on two generated cells with the small ridge the
gap then stalls near 1e-4 (the predicted gradient is a difference of large terms). Off by default.
Counted cost: as _ct_adam12. Memory: as _ct_adam12, plus 2 d floats."""
import math
import os
import sys

import numpy as np
import scipy.linalg.blas as blas

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _ct_adam12 as base  # noqa: E402

EXTRA = {"cap": 1.0,                                                    # longest move of the logits of a row through one column, per update, in units of `radius` (0: no cap)
         "far": 50.0,                                                   # the cap applies to a column whose largest entry, squared, is at least this many times its mean square
         "many": 1.0,                                                   # the cap is given up in an update where it would cut more than this share of the columns (1: never given up)
         "single": 0}                                                   # 1: the pair matrices in single precision (not safe, see above)


class Wide2(base.Wide):
    def __init__(self, prob, seed, rec, given=None):
        o = {**EXTRA, **(given or {})}
        if not o.get("b"):
            o["b"] = self.batch(prob, {**base.DEFAULT, **o})
        self.xmax, self.mass, self.met = np.zeros(prob.d), np.zeros(prob.d), 0      # per column: largest entry and sum of squares over the rows met; rows met (each once)
        self.cuts = {"columns": 0, "updates": 0, "given_up": 0}
        super().__init__(prob, seed, rec, o)
        if o["single"]:
            self.H = np.zeros(self.H.shape, dtype=np.float32)

    @staticmethod
    def batch(prob, o):
        """THE BATCH RULE (only here; the same as _ct_adam12)."""
        n, D = prob.n, (prob.K - 1) * prob.d
        return min(n, int(max(prob.b, min(n // o["least"], D // 4))))

    def meet(self, idx):
        """Rows read in the first pass: also the largest entry of each column, and its sum of squares."""
        super().meet(idx)
        X, new = np.abs(self.p._block(idx)), ~self.seen[idx]
        self.xmax = np.maximum(self.xmax, X.max(0))
        self.mass += (X[new] ** 2).sum(0)
        self.met += int(np.count_nonzero(new))

    # ---------------------------------------------------------------- the step (Dense.step; the lines marked WIDE2 differ)
    def step(self, m):
        o, t = self.o, self.t
        eta = max(self.lr, min(1.0, o["first"] / (t + 2.0 * self.D / self.b))) if self.first else self.lr
        N, MN = self.solve(m)                                           # MN: the matrix of the step applied to N, that is m up to the precision of the solve
        cut = np.zeros(0, dtype=np.int64)
        if o["cap"]:                                                    # WIDE2: the cap, column by column
            move = eta * (N.max(0) - N.min(0)) * self.xmax              # per column: the largest change of a difference of two logits, over the rows met
            held = self.xmax ** 2 * self.met >= o["far"] * self.mass    # columns that a few rows hold
            cut = np.flatnonzero((move > o["cap"] * o["radius"]) & held)
            if len(cut) > o["many"] * self.p.d:                         # too many columns at once: the whole step is shortened by the limit on the path, as in _ct_adam12
                self.cuts["given_up"] += 1
                cut = cut[:0]
            if len(cut):
                N = N.copy()
                N[:, cut] *= o["cap"] * o["radius"] / move[cut]
                self.cuts["columns"] += len(cut)
                self.cuts["updates"] += 1
        length = eta * math.sqrt(max(2.0 * float((self.psum / self.nseen) @ ((N @ self.S) * N).sum(1)), 0.0))
        most = min(1.0, max(self.limit, o["start"] / t if self.first else 0.0))
        if length > most:
            eta, length = eta * most / length, most
            self.stats["shortened"] += 1
        self.travel += length
        self.speed = 0.7 * self.speed + 0.3 * length
        self.G = self.G - eta * MN if self.exact and self.G is not None and not len(cut) else None      # WIDE2: after a cut the prediction is computed again
        return eta * N

    # ---------------------------------------------------------------- the pair matrices in single precision (option `single`)
    def pay(self):
        if self.H.dtype != np.float32:
            return super().pay()
        keep, base.add_to = base.add_to, add_any                        # Dense.pay adds to H through add_to, which is written for double precision
        try:
            super().pay()
        finally:
            base.add_to = keep

    def product(self, H, M):
        if H.dtype != np.float32:
            return super().product(H, M)
        Y = (self.E @ M).astype(np.float32)
        if H.shape[1] < base.SMALL:
            Z = np.matmul(H, Y[:, :, None])[:, :, 0]
        else:
            Z = np.array([blas.ssymv(1.0, H[q].T, Y[q]) for q in range(len(H))])
        return self.E.T @ Z.astype(np.float64)

    def report(self):
        return {**super().report(), "b": self.b, "cut_columns_per_update": self.cuts["columns"] / max(self.t, 1), "updates_with_a_cut": self.cuts["updates"], "updates_cap_given_up": self.cuts["given_up"]}


def add_any(A, a, B):
    """A += a B in place, whatever the precision of A."""
    if A.dtype == np.float64:
        blas.daxpy(B.ravel(), A.ravel(), a=a)
    else:
        A += a * B


def shape(prob):
    """The class for this problem: Wide2 above the limit of the direct solve, else the Dense shape of _ct_adam12."""
    return Wide2 if (prob.K - 1) * prob.d > base.D_CHOLESKY else base.Dense


def run(prob, cfg, seed, rec):
    """One run with the loop of _ct_adam12; returns the iterate and the report of the table (a method file needs three lines around this)."""
    table = shape(prob)(prob, seed, rec, cfg)
    W = base.adam(prob, rec, table)
    return W, table.report()
