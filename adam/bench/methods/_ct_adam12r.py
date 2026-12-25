"""CT-Adam, version 12, REGISTERED RULE: the numpy engine (reference code). The registered method is run from its compiled version, adam/recognized/ct12.{c,py}; this program, with the same
rule, checks it. It is _ct_adam12.py with three changes, all chosen on opened data:
  constants   the smallest batch is 64 rows instead of 128; the curvature is paid 3 times per pass instead of 10, for at most max(1/4, 3 D/n) weights per row read
  SECANT      a row whose mean curvature along its last move, between two visits, exceeds its curvature at both ends is paid with the mean (function secant). Without it two nearly equal long
              rows can throw each other back and forth: each visit finds a small curvature, and the step is too long between them
  COLUMN      a row whose largest coordinate is rare (its square is more than 16 times the mean square of the column) is also out of date when the logits have moved by more than its radius
              through this column alone (functions rare, out_of_date). The path travelled is a mean over the rows and does not see a move along the column of a few rows
and details that change no law and are the same in the compiled code: the log-probabilities come from the scores (residual + 1 loses a probability below 1e-16); a weight that vanishes in a
draw is exactly zero; with more than two classes a row whose curvature is below 1e-37 has no speed of its own; the rows out of date are taken in increasing order before they are shuffled, and equal scores at the cut
in the order of the rows.

Adam whose averages over time are replaced by averages over the data. Shape for dense data; the shape for sparse data is in _ct_adam12_sparse.py.

PROBLEM. F(W) = (1/n) sum_i loss_i(W) + (lam/2) |W|^2, softmax regression, W in R^(K x d), start at W = 0. Row i: p_i(W) probabilities, l_i(W) = log p_i(W), residual r_i(W) = p_i(W) - e_y,
gradient r_i(W) x_i^T. For a pair of classes q = (a, c) write e_q = e_a - e_c and c_iq(W) = p_ia p_ic: the curvature of row i is sum_q c_iq(W) e_q e_q^T (x) x_i x_i^T.

ADAM                                                     HERE
g_t : gradient of a batch                                g_t : gradient of all the rows, predicted by a table and corrected by the batch
m_t = beta1 m_(t-1) + (1 - beta1) g_t                    the same (beta1 = 0.3: a light smoothing)
v_t = beta2 v_(t-1) + (1 - beta2) g_t^2                  H_t : curvature of all the rows, from the same table; a matrix, no average over time
W_(t+1) = W_t - lr mh_t / (vh_t^(1/2) + eps)             W_(t+1) = W_t - lr (H_t + lam)^(-1) mh_t,      mh_t = m_t / (1 - beta1^t)

THE TABLE. Row i keeps J_i in R^K, one weight U_iq >= 0 per pair of classes, and l_i, its log-probabilities at its last visit. It predicts, at any W, the residual J_i + U_i[l_i(W)], where
U_i[v] = sum_q U_iq e_q (e_q^T v). The means over the rows are kept:
    J = (1/n) sum_i J_i x_i^T,      H = (1/n) sum_i sum_q U_iq e_q e_q^T (x) x_i x_i^T      (one d x d matrix per pair).
The table predicts the full gradient G(W) = J + H[W] + lam W. Between two changes of H no product with H is needed: (H + lam) N = mh, so a step W - eta N changes G by - eta mh.

ONE UPDATE at W reads b rows, b = max(64, min(n/40, max(128, D/4))), D = (K-1) d: new rows of the pass, in random order; rows read again because their
entry is out of date (at most b/4); long rows, drawn in proportion to |x|^2 and to curvature x |x|^2 (at most b/4, none if all the rows have the same length).
With e_i = r_i(W) - J_i - U_i[l_i(W)], what the table did not predict:
    g_t = G(W) + (u / (n b1)) sum over the b1 new rows of e_i x_i^T + (1/n) sum over the other rows of e_i x_i^T,      u: rows not read yet in this pass;
    then J_i += e_i, J += sum e_i x_i^T / n.
Each new row speaks for the rows not read yet, except those with |x|^2 > `apart` times the mean, which speak for themselves.

THE CURVATURE is paid 3 times per pass, and at updates 1, 2, 4, ... (function pay): for the rows read since, U_iq moves to c_iq(W_i) where it is off by more than `tol`, H follows and J_i absorbs the
difference. This costs one product X^T D X, and at most `share` = min(1, max(1/4, 3 D/n)) weights per row read. During the first pass the payment is a random draw without bias. Later the largest
changes come first, but H must keep `mass` x lr times the curvature of the rows: the draws have left a few weights too large and many at zero, and lowering the former first would make the steps too long.

FIRST PASS. In the step, H is the curvature of the N rows seen, brought to n rows and averaged with a prior worth D rows, of the shape of S, the second moment of the data (from max(b, 2 d) rows, charged, and the
squares of the columns of all rows read). The ridge is at least `guard` x (mean square of a feature) / N. lr is then min(1, 10 / (t + 2 D/b)), and afterwards min(1/2, 5 b/n) x kappa.

VALIDITY OF THE ENTRIES. The path travelled is the sum over the updates of the root mean square change of the logits in the metric of S. The logits of row i move with it at a speed measured at each visit
(speed at its last visit, and upper quartile over the last 1,024 visits, in proportion to |x_i|). The entry is out of date when they have moved by about 1 / (2 k_i)^(1/2), k_i = 1 - |p_i|^2. A step is
shortened so that at most b rows go out of date per update.

COUNTED COST. One gradient per row read, and one matrix pass per n weights paid. Nothing else reads the data.
`solve`: Cholesky factor of the D x D matrix for D <= 1,024, else conjugate gradients (class Wide). Memory: about n (2 K + K(K-1)/2 + 6) + K(K-1)/2 d^2 + min(D^2, K d^2) floats."""
import math
import os
import sys

import numpy as np
import scipy.linalg
import scipy.linalg.blas as blas
import scipy.linalg.lapack as lapack

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEFAULT = {"kappa": 1.0, "c": 5.0, "beta1": 0.3, "b": 0, "least": 40, "small": 64,  # the recurrences; the batch (0: the rule of the docstring), least number of updates per pass, smallest batch
           "prior_rows": 2.0, "guard": 30.0, "first": 10.0, "start": 3.0,           # the first pass
           "again": 0.25, "radius": 1.0, "quantile": 0.75, "check": 50,             # which entries are out of date
           "long": 0.25, "apart": 5.0,                                              # rows of very unequal lengths
           "refresh": 3, "wide": 10, "tol": 0.3, "share": 0.25, "pay": 3.0,  "mass": 4.0,      # the payment of the curvature
           "cg_tol": 0.005, "cg_loose": 0.1, "cg_most": 100}                        # the solve when D is large
D_CHOLESKY = 1024
TINY = 1e-12                                                                        # the logarithm of a smaller probability is not reliable


class Dense:
    def __init__(self, prob, seed, rec, given=None):
        o = self.o = {**DEFAULT, **(given or {})}
        n, K, d = prob.n, prob.K, prob.d
        self.p, self.D, self.t = prob, (K - 1) * d, 0
        b = self.b = min(n, int(o["b"] or max(o["small"], min(n // o["least"], max(128, self.D // 4)))))
        self.rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
        self.lr, self.beta1 = min(0.5, o["kappa"] * min(0.5, o["c"] * b / n)), o["beta1"]
        self.refresh, self.check = max(1, round(n / (o["wide" if self.D > n else "refresh"] * b))), max(1, round(n / (o["check"] * b)))
        # pairs of classes q = (a, c), and the vectors e_q
        self.a, self.c = np.triu_indices(K, 1)
        P = len(self.a)
        self.E = np.zeros((P, K))
        self.E[np.arange(P), self.a], self.E[np.arange(P), self.c] = 1.0, -1.0
        # the table and its means
        self.J, self.U, self.l = np.zeros((n, K)), np.zeros((n, P)), np.zeros((n, K))
        self.Jbar, self.H, self.G = np.zeros((K, d)), np.zeros((P, d, d)), None     # G: the gradient predicted at the current W (None: to compute again)
        self.share = min(1.0, max(o["share"], o["pay"] * self.D / n))
        # what is known of the rows: read at least once, |x|^2, 1 - |p|^2, sum of the probabilities
        self.seen, self.nseen, self.waiting = np.zeros(n, dtype=bool), 0, []
        self.norm2, self.k, self.psum = np.zeros(n), np.zeros(n), np.zeros(K)
        # validity of the entries: path travelled, longest step allowed, speed of the logits of a row (common ratio x base, and own)
        self.travel, self.speed, self.limit, self.ratio, self.ratios = 0.0, 0.0, math.inf, 1.0, np.ones(0)
        self.at, self.base, self.own = np.zeros(n), np.ones(n), np.zeros(n)
        # SECANT: probabilities that give the weights of a row whose curvature between two visits exceeded that at both ends (sum zero: none)
        self.jump = np.zeros((n, K))
        # COLUMN: column and size of the largest coordinate of a row, the size again if it is rare (else 0), path of the logits through each column, its value at the last visit of the row and
        # at the last check
        self.dom, self.size, self.big, self.path, self.at_col, self.path_check = np.zeros(n, dtype=np.int64), np.zeros(n), np.zeros(n), np.zeros(d), np.zeros(n), np.zeros(d)
        # second moment of the data, from a few rows (charged)
        s0 = min(n, max(b, int(round(o["prior_rows"] * d))))
        self.Sigma = prob.weighted_gram(np.sort(self.rng.choice(n, s0, replace=False)), np.full(s0, 1.0 / s0))
        self.sq, self.sq_rows, self.count = s0 * np.diag(self.Sigma), s0, np.zeros(d)
        self.mean2 = float(np.trace(self.Sigma))
        # the order of the rows
        self.order, self.pos, self.first = self.rng.permutation(n), 0, True
        self.todo, self.left = np.ones(n, dtype=bool), n
        self.queue, self.n_again, self.n_long, self.law = np.zeros(0, dtype=np.int64), 0, 0, None
        self.next_refresh = self.next_check = 0
        self.stats = {"shortened": 0, "reread": 0, "paid": 0, "apart": 0, "balanced": 0}
        self.data_moment()
        self.prepare()
        rec.note_memory(n * (2 * K + P + 6) + 5 * K * d + 2 * d * d + P * d * d + self.solver_memory)

    # ---------------------------------------------------------------- which rows are read
    def rows(self):
        """(rows that are new in this pass, other rows: entries out of date, long rows)."""
        n, b, o = self.p.n, self.b, self.o
        while True:
            if self.pos >= n:                                           # a new pass, in a new random order
                if self.first:
                    self.first = False
                    self.data_moment()
                    head = self.order[:256]                             # COLUMN: the first rows met too few others: judged again (visit unknown: path since the start); no row is read
                    head = head[self.big[head] == 0]
                    self.rare(head)
                    self.at_col[head] = 0.0
                    m2, m4 = float(self.norm2.mean()), float((self.norm2 ** 2).mean())
                    self.n_long = int(round(b * o["long"] * (1.0 - m2 ** 2 / m4)))
                self.pos, self.left, self.order = 0, n, self.rng.permutation(n)
                self.todo[:] = True
            if self.t >= self.next_check and self.nseen:
                late = np.sort(self.out_of_date(int(o["again"] * b * self.check)))
                self.queue = self.rng.permutation(late)
                self.n_again, self.next_check = min(int(o["again"] * b), math.ceil(len(late) / self.check)), self.t + self.check
                self.stats["reread"] += len(late)
            other, self.queue = self.queue[:self.n_again], self.queue[self.n_again:]
            if self.n_long:
                if self.law is None or self.t % self.refresh == 0:
                    w = self.k * self.norm2
                    w = w / w.sum() + self.norm2 / self.norm2.sum()
                    self.law = np.cumsum(0.1 / n + 0.45 * w)
                draw = np.searchsorted(self.law, self.rng.random(self.n_long) * self.law[-1], side="right")
                other = np.union1d(other, np.minimum(draw, n - 1))
            self.left -= int(np.count_nonzero(self.todo[other]))
            self.todo[other] = False
            block = self.order[self.pos:self.pos + max(1, b - len(other))]
            self.pos += len(block)
            new = block[self.todo[block]]
            self.todo[new] = False
            if len(new) + len(other):
                return new, other

    def out_of_date(self, most):
        """The rows whose logits will have moved by more than their radius before the next check, the worst first; sets the longest step."""
        rows = np.flatnonzero(self.seen)
        speed = np.maximum(np.maximum(self.ratio * self.base[rows], self.own[rows]), 1e-12)
        r = np.log1p(2.0 * self.o["radius"] / np.sqrt(np.clip(2.0 * self.k[rows], 2e-12, 1.0))) / speed
        self.limit = self.b / float((1.0 / r).sum())
        over = self.travel + self.check * self.speed - self.at[rows] - r
        ahead, self.path_check = 2.0 * self.path - self.path_check, self.path.copy()        # COLUMN: as far ahead as since the last check
        if not self.first:
            over = np.maximum(over, r * (self.big[rows] * (ahead[self.dom[rows]] - self.at_col[rows]) / (r * speed) - 1.0))
        j = np.flatnonzero(over > 0)
        if len(j) > most:
            j = j[np.argsort(-(over[j] / r[j]), kind="stable")[:most]]
        return rows[j]

    def meet(self, idx):
        """Rows read in the first pass: their lengths, and the squares of the columns (the second moment of a sample is blind to rare features).
        A row counts each time it is read: those that had to be read again weigh more in the measure of the steps."""
        X = self.p._block(idx)
        X2 = X * X
        self.norm2[idx] = X2.sum(1)
        self.base[idx] = np.sqrt(self.norm2[idx] / self.mean2)
        self.sq, self.sq_rows, self.count = self.sq + X2.sum(0), self.sq_rows + len(idx), self.count + np.count_nonzero(X2, axis=0)
        self.data_moment()
        fresh, size = np.flatnonzero(~self.seen[idx]), np.abs(X)        # COLUMN
        self.dom[idx[fresh]], self.size[idx[fresh]] = size[fresh].argmax(1), size[fresh].max(1)
        self.rare(idx[fresh])

    def rare(self, idx):
        """COLUMN. A coordinate is rare when its square is more than 16 times the mean square of its column over the rows read so far (16.000001: no tie on one-hot columns)."""
        self.big[idx] = np.where(self.size[idx] ** 2 > 16.000001 * self.sq[self.dom[idx]] / self.sq_rows, self.size[idx], 0.0)

    def data_moment(self):
        """S: the second moment of the sample, with the mean squares of the columns over all rows read. A column met m times only may be larger than it looks: + mean / (1 + m)."""
        rms2 = self.sq / self.sq_rows + (self.mean2 / self.p.d / (1.0 + self.count) if self.first else 0.0)
        self.S = self.Sigma + np.diag(np.maximum(rms2 - np.diag(self.Sigma), 0.0))

    # ---------------------------------------------------------------- first moment
    def gradient(self, W):
        p, n = self.p, self.p.n
        new, other = self.rows()
        fresh = new[~self.seen[new]] if self.first else new[:0]
        if len(fresh):
            self.meet(np.concatenate([new, other]))
            far = self.norm2[new] > self.o["apart"] * self.norm2.sum() / max(1, self.nseen + len(fresh))
            if far.any() and not far.all():                             # a row much longer than the mean speaks for itself only
                other, new = np.concatenate([new[far], other]), new[~far]
                self.left -= int(far.sum())
                self.stats["apart"] += int(far.sum())
        idx, b1 = np.concatenate([new, other]), len(new)
        res = p.residuals(W, idx)                                       # charged: one gradient per row
        l = log_softmax(p._block(idx) @ W.T)                            # the scores of the rows just read
        old = self.seen[idx]
        if old.any():
            self.observe(idx[old], l[old])
            self.secant(idx[old], l[old])                               # SECANT
        e = res - self.J[idx] - ((l @ self.E.T) * self.U[idx]) @ self.E  # what the table did not predict
        none = np.zeros(self.Jbar.shape)
        A = p.backproject(e[:b1], idx[:b1]) if b1 else none
        B = p.backproject(e[b1:], idx[b1:]) if len(other) else none
        if self.G is None:
            self.G = self.Jbar + self.product(self.H, W) + p.lam * W
        g = self.G + A * (self.left / n / max(b1, 1)) + B / n
        self.left -= b1
        # the table
        self.Jbar += (A + B) / n
        self.G += (A + B) / n
        self.J[idx] += e
        P = np.exp(l)
        self.psum += P.sum(0) - np.exp(self.l[idx[old]]).sum(0)
        self.l[idx], self.k[idx], self.at[idx] = l, np.maximum(1.0 - (P ** 2).sum(1), 0.0), self.travel
        self.at_col[idx] = self.path[self.dom[idx]]                     # COLUMN
        self.nseen += int(np.count_nonzero(~old))
        self.seen[idx] = True
        self.waiting.append(idx)
        self.t += 1
        return g

    def product(self, H, M):
        """H[M] = sum over the pairs of e_q e_q^T M H_q."""
        return self.E.T @ products(H, self.E @ M)

    def observe(self, idx, l):
        """Rows read again: how fast their logits have moved with the path (root mean square over the pairs of classes, weighted by p_a p_c)."""
        P = 0.5 * (np.exp(l) + np.exp(self.l[idx]))
        w = np.maximum(P[:, self.a] * P[:, self.c], 1e-300)
        moved = np.sqrt((w * ((l - self.l[idx]) @ self.E.T) ** 2).sum(1) / w.sum(1)) * ((w.sum(1) > 1e-37) | (self.p.K == 2))      # no curvature left: the common speed only
        self.own[idx] = moved / np.maximum(self.travel - self.at[idx], 1e-12)
        self.ratios = np.concatenate([self.ratios, self.own[idx] / np.maximum(self.base[idx], 1e-12)])[-1024:]
        self.ratio = float(np.quantile(self.ratios, self.o["quantile"]))

    def secant(self, idx, l):
        """SECANT. A row whose mean curvature along its last move exceeds its curvature at both ends (by more than 0.1 %) is paid with the mean; this is then forgotten by halves, down to the curvature at the last visit."""
        P1, P0, move = np.exp(l), np.exp(self.l[idx]), l - self.l[idx]
        P = 0.5 * (P0 + P1)
        k1 = np.maximum(1.0 - (P1 ** 2).sum(1), 0.0)
        pairs = 1.0 - (P ** 2).sum(1)                                   # twice the sum over the pairs of P_a P_c
        square = (P * move ** 2).sum(1) - (P * move).sum(1) ** 2        # sum over the pairs of P_a P_c (move_a - move_c)^2
        with np.errstate(all="ignore"):
            f = np.where(square > 0.5e-6 * pairs, ((P1 - P0) * move).sum(1) / square, 0.0)
        mean = pairs * f
        mean[~(mean > 1.001 * np.maximum(k1, self.k[idx]))] = 0.0
        held = 0.5 * (self.jump[idx].sum(1) ** 2 - (self.jump[idx] ** 2).sum(1))
        new, keep = (mean > 0) & (mean >= held), held > 1.001 * k1
        self.jump[idx] = np.where(new[:, None], np.sqrt(np.maximum(f, 0.0))[:, None] * P, np.where(keep[:, None], math.sqrt(0.5) * self.jump[idx], 0.0))

    # ---------------------------------------------------------------- second moment
    def pay(self):
        """H follows the last visits of the rows read since the last call (charged)."""
        idx, p, n = np.unique(np.concatenate(self.waiting)), self.p, self.p.n
        self.waiting = []
        P, n2 = np.exp(self.l[idx]), self.norm2[idx][:, None]
        P = np.where(self.jump[idx].any(1)[:, None], self.jump[idx], P)  # SECANT
        weight = P[:, self.a] * P[:, self.c]
        weight[weight < TINY] = 0.0
        change = weight - self.U[idx]
        size = np.abs(change) * n2
        size[(size <= self.o["tol"] * weight * n2) & (weight > 0)] = 0.0
        change[size == 0.0] = 0.0
        budget = self.share * len(idx)
        if np.count_nonzero(size) > budget:
            if self.first:
                change = thinned(change, self.U[idx], size, budget, self.rng)
            else:
                change = np.where(self.largest(change * n2, size, max(1, int(round(budget)))) | (weight == 0), change, 0.0)
        used = np.flatnonzero(change.any(0))
        for q in used:
            s = np.flatnonzero(change[:, q])
            add_to(self.H[q], 1.0, p.weighted_gram(idx[s], change[s, q] / n))
            self.stats["paid"] += len(s)
        if len(used):
            shift = ((self.l[idx] @ self.E.T) * change) @ self.E        # the prediction at the last visit does not change
            self.Jbar -= p.backproject(shift, idx) / n
            self.J[idx] -= shift
            self.U[idx] += change
            self.G = None

    def largest(self, change, size, most):
        """The `most` largest changes; if H would then keep less than `mass` x lr times the curvature of the rows seen, fewer decreases and more increases."""
        pick = size >= np.partition(size.ravel(), size.size - most)[size.size - most]
        have = float(np.einsum("qii->", self.H)) * self.p.n
        least = min(1.0, self.o["mass"] * self.lr) * 0.5 * float(self.k @ self.norm2)
        if have + float(change[pick].sum()) >= least:
            return pick
        self.stats["balanced"] += 1
        flat, sizes = change.ravel(), size.ravel()
        up, down = np.flatnonzero((flat > 0) & (sizes > 0)), np.flatnonzero((flat < 0) & (sizes > 0))
        up, down = up[np.argsort(-sizes[up])], down[np.argsort(-sizes[down])]
        gain, loss = np.r_[0.0, np.cumsum(flat[up])], np.r_[0.0, np.cumsum(-flat[down])]
        j = np.arange(min(most, len(down)) + 1)
        enough = np.flatnonzero(have + gain[np.minimum(most - j, len(up))] - loss[j] >= least)
        j = int(enough[-1]) if len(enough) else 0
        pick = np.zeros(size.size, dtype=bool)
        pick[up[:most - j]] = pick[down[:j]] = True
        return pick.reshape(size.shape)

    def second_moment(self):
        """10 times per pass: the curvature is paid and factorized. The matrix of the step is M = scale H + prior (I (x) S) + ridge, that is H + lam after the first pass."""
        u, n, N, K = self.t - 1, self.p.n, self.nseen, self.p.K
        if u < self.next_refresh:
            return
        self.pay()
        if self.first:
            w = self.D / (self.D + N)
            self.scale, self.ridge = (1.0 - w) * n / N, max(self.p.lam, self.o["guard"] * self.mean2 / self.p.d / N)
            self.prior = w * n / N * 2.0 * float(np.einsum("qii->", self.H)) / ((K - 1) * float(np.trace(self.S)))
        else:
            self.scale, self.ridge, self.prior = 1.0, self.p.lam, 0.0
        self.exact = not self.first                                     # the matrix of the step is H + lam
        self.factorize()
        self.next_refresh = u + min(self.refresh, max(1, u))

    # ---------------------------------------------------------------- the step
    def step(self, m):
        o, t = self.o, self.t
        eta = max(self.lr, min(1.0, o["first"] / (t + 2.0 * self.D / self.b))) if self.first else self.lr
        N, MN = self.solve(m)                                           # MN: the matrix of the step applied to N, that is m up to the precision of the solve
        length = eta * math.sqrt(max(2.0 * float((self.psum / self.nseen) @ ((N @ self.S) * N).sum(1)), 0.0))
        most = min(1.0, max(self.limit, o["start"] / t if self.first else 0.0))
        if length > most:
            eta, length = eta * most / length, most
            self.stats["shortened"] += 1
        self.travel += length
        self.path += eta * np.ptp(N, axis=0)                            # COLUMN
        self.speed = 0.7 * self.speed + 0.3 * length
        self.G = self.G - eta * MN if self.exact and self.G is not None else None
        return eta * N

    def prepare(self):
        """An orthonormal basis Q of the directions that change the loss (columns of sum zero)."""
        self.Q = core.gauge_basis(self.p.K)
        EQ = self.E @ self.Q
        self.blocks = np.einsum("qa,qc->qac", EQ, EQ).reshape(len(EQ), -1)
        self.solver_memory = self.D ** 2

    def factorize(self):
        K1, d, D = self.p.K - 1, self.p.d, self.D
        M = self.scale * (self.blocks.T @ self.H.reshape(len(self.H), -1)).reshape(K1, K1, d, d)
        if self.prior:
            for i in range(K1):
                M[i, i] += self.prior * self.S
        M = M.transpose(0, 2, 1, 3).reshape(D, D)
        diagonal = np.diag(M).copy()
        for extra in (0.0, 1e-10, 1e-8, 1e-6):                          # rounding can make H slightly indefinite
            M[np.diag_indices(D)] = diagonal + self.ridge + extra * float(diagonal.sum()) / D
            try:
                self.factor = scipy.linalg.cho_factor(M, lower=True, check_finite=False)
                self.exact = self.exact and not extra
                return
            except np.linalg.LinAlgError:
                continue

    def solve(self, m):
        N = self.Q @ scipy.linalg.cho_solve(self.factor, (self.Q.T @ m).ravel(), check_finite=False).reshape(self.p.K - 1, self.p.d)
        return N, m

    def report(self):
        n = self.p.n
        return {"updates": self.t, "ratio": self.ratio, "travel": self.travel, **{k: (v / n if k in ("reread", "paid", "apart") else v) for k, v in self.stats.items()}}


class Wide(Dense):
    """The solve when D is large: conjugate gradients (no data read) from the solution of the previous update, until the error is about `cg_tol` / lr in the metric of V.
    Preconditioner: the K diagonal blocks of V, factorized again when their age has cost as many steps as a factorization."""

    def prepare(self):
        K, d = self.p.K, self.p.d
        self.x, self.Mx, self.inv, self.age_cost, self.fresh_steps = np.zeros((K, d)), None, None, math.inf, None
        self.renew_at, self.solver_memory = d / (6.0 * (K + 1)), K * d * d          # cost of the K factorizations, in steps
        self.cg = {"steps": 0, "solves": 0, "worst": 0, "renewals": 0}

    def factorize(self):
        self.Mx = None

    def apply(self, x):
        """The matrix of the step, without its ridge, applied to x (columns of sum zero)."""
        y = self.scale * self.product(self.H, x)
        return y + self.prior * (x @ self.S) if self.prior else y

    def renew(self):
        K, d = self.p.K, self.p.d
        if self.inv is None:
            self.inv = np.zeros((K, d, d))
        for k in range(K):
            M, extra, info = self.inv[k], 1e-13, 1
            while info:                                                 # `extra` grows only if rounding has made the block indefinite
                M[...] = 0.0
                for q in np.flatnonzero((self.a == k) | (self.c == k)):
                    add_to(M, self.scale, self.H[q])
                if self.prior:
                    add_to(M, self.prior * (K - 1.0) / K, self.S)
                M[np.diag_indices(d)] += self.ridge + extra * np.trace(M)
                c, info = lapack.dpotrf(M.T, lower=1, overwrite_a=1)    # M.T: the same matrix, in the order of the library (no copy)
                extra *= 100.0
            if d < SMALL:                                               # small blocks: the inverses; large ones: the factors, in place
                c, info = lapack.dpotri(c, lower=1, overwrite_c=1)
                M.T[...] = np.tril(c) + np.tril(c, -1).T
        self.age_cost, self.fresh_steps = 0.0, None
        self.cg["renewals"] += 1

    def precondition(self, q):
        if self.p.d < SMALL:
            y = products(self.inv, q)
        else:
            y = np.array([blas.dtrsv(M.T, blas.dtrsv(M.T, r, lower=1), lower=1, trans=1) for M, r in zip(self.inv, q)])
        return y - y.mean(0)

    def solve(self, m):
        o, ridge, rhs = self.o, self.ridge, m - m.mean(0)
        if self.inv is None:
            self.renew()
        x, Mx = self.x, self.apply(self.x) if self.Mx is None else self.Mx
        goal = min(o["cg_loose"], o["cg_tol"] / self.lr) ** 2
        q, steps, done = rhs - Mx - ridge * x, 0, False
        while not done:                                                 # once, and once more each time the blocks are factorized again
            u, before, k = None, 0.0, 0
            while True:
                y = self.precondition(q)
                rz = float(np.vdot(q, y))
                done = rz <= goal * float(np.vdot(rhs, x)) or steps >= o["cg_most"]
                if done or (self.fresh_steps is not None and self.age_cost + k - self.fresh_steps > self.renew_at):
                    break
                u = y + (rz / before) * u if before > 0 else y
                Mu = self.apply(u)
                curvature = float(np.vdot(u, Mu)) + ridge * float(np.vdot(u, u))
                if not curvature > 0:                                   # rounding: the direction cannot be used
                    done = True
                    break
                a = rz / curvature
                x, Mx, q = x + a * u, Mx + a * Mu, q - a * (Mu + ridge * u)
                before, steps, k = rz, steps + 1, k + 1
            if not done:
                self.renew()
        self.fresh_steps = max(k, 1) if self.fresh_steps is None else self.fresh_steps
        self.age_cost += max(k - self.fresh_steps, 0)
        self.x, self.Mx = x - x.mean(0), Mx
        self.cg["steps"], self.cg["solves"], self.cg["worst"] = self.cg["steps"] + steps, self.cg["solves"] + 1, max(self.cg["worst"], steps)
        return self.x, self.Mx + ridge * self.x

    def report(self):
        return {**super().report(), "cg": self.cg["steps"] / max(self.cg["solves"], 1), "cg_worst": self.cg["worst"], "renewals": self.cg["renewals"]}


# -------------------------------------------------------------------- small functions
def log_softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    return np.maximum(Z - np.log(np.exp(Z).sum(1, keepdims=True)), math.log(1e-300))


def thinned(change, old, size, budget, rng):
    """Keeps about `budget` of the changes: change j with probability min(1, size_j / threshold), divided by it (no bias). The probability is raised where needed
    so that old + change stays nonnegative."""
    s = np.sort(size[size > 0])[::-1]
    room, tail = budget - np.arange(len(s)), np.cumsum(s[::-1])[::-1]
    with np.errstate(over="ignore"):
        th = np.where(room > 0, tail / np.maximum(room, 1e-300), np.inf)
    j = np.flatnonzero(s <= th)
    pr = np.minimum(1.0, size / (th[j[0]] if len(j) else s[-1]))
    pr = np.maximum(pr, np.where((change < 0) & (old > 0), -change / np.maximum(old, 1e-300), 0.0))
    new = change / np.maximum(pr, 1e-300)
    new = np.where((change < 0) & (old > 0) & (new <= -old * (1.0 - 1e-6)), -old, new)      # a weight that vanishes is zero, not a rounding
    return np.where(rng.random(size.shape) < pr, new, 0.0)


def add_to(A, a, B):
    """A += a B in place, for contiguous arrays."""
    blas.daxpy(B.ravel(), A.ravel(), a=a)


SMALL = 200                                                             # below this size products of small matrices are made in one call


def products(H, Y):
    """H_q Y_q for symmetric matrices H_q."""
    if H.shape[1] < SMALL:
        return np.matmul(H, Y[:, :, None])[:, :, 0]
    return np.array([blas.dsymv(1.0, H[q].T, Y[q]) for q in range(len(H))])


def adam(prob, rec, table):
    """Adam's loop: only the two moments differ."""
    W, m, t = np.zeros((prob.K, prob.d)), 0.0, 0
    while not rec.stop and rec.room(table.b):
        t += 1
        g = table.gradient(W)                                           # Adam: the gradient of the batch
        m = table.beta1 * m + (1.0 - table.beta1) * g
        table.second_moment()                                           # Adam: v = beta2 v + (1 - beta2) g^2
        W = W - table.step(m / (1.0 - table.beta1 ** t))                # Adam: lr m / (v^(1/2) + eps)
        rec.after_update(W)
    return W


def shape(prob):
    return Wide if (prob.K - 1) * prob.d > D_CHOLESKY else Dense
