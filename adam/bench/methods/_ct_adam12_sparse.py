"""CT-Adam, version 12: the shape for sparse data (class Sparse: the interface of class Dense of _ct_adam12.py, run by the same loop `adam`). Problem and notation: _ct_adam12.py.

WHY ANOTHER SHAPE. With 10^4 to 10^6 columns the matrix H of the dense shape cannot be kept. The curvature is a diagonal, as in Adam, plus the two parts that a diagonal does not
see when the rows are word counts: a few very long rows, and the frequent words shared by the rows of similar length.

ADAM                                                     HERE
g_t : gradient of a batch                                g_t = G + lam W + sum over the batch of w_i (q_i - R_i) x_i^T        (what a table predicts for all the rows, corrected by the batch)
m_t = beta1 m_(t-1) + (1 - beta1) g_t                    the same (beta1 = 0.3, as in the dense shape)
v_t = beta2 v_(t-1) + (1 - beta2) g_t^2                  V_t = beta1 V_(t-1) + (1 - beta1) S,    S = (1/n) sum_i |R_i| o x_i^2  (K x d),    `refresh` = 10 times per pass
W_(t+1) = W_t - lr mh_t / (vh_t^(1/2) + eps)             W_(t+1) = W_t - lr (D_t + lr K/(K-1) C_t)^(-1) mh_t,      D = (V + lam)^(1/2) entry by entry, C below

THE TABLE. Row i keeps R_i in R^K, a residual p - e_y (zero before its first visit). G = (1/n) sum_i R_i x_i^T and S are kept up to date. The weight |R_ik| is at least the curvature
p_ik (1 - p_ik), tends to it when the row is well fitted, and stays large for a badly fitted row, whose curvature vanishes. Before its first visit a row counts in S with the
curvature at W = 0, (K-1)/K^2.

FIRST READ (function survey; charged; the only place that looks at rows before they are read for a gradient). The squares of all the rows are read once: |x_i|^2 and the mean squares
of the columns, hence S and D at W = 0. If the squared norms differ (1 - mean^2 / mean of the squares > `EVEN`), they are read a second time: the length of a row is
a_i = x_i^T D^(-1) x_i (mean over the classes) / pbar, pbar = the mean of 1/D weighted by S; in the same sweep the rows are summed by groups (below). If the norms are equal, a_i = |x_i|^2
and C = 0. The length, not |x_i|^2, decides how far a row moves its own logits: rho_i = lr pbar a_i (pbar follows S). L = the median length, or (the (heavy+1)-th largest) / over if
that is more. A row with a_i > rest^2 L at the first read (ROUNDS reads those more than once a round whatever their fit) has its length recomputed with the current D each time it
is read: D moves most on the columns that few rows use, and with a length that is out of date such a row throws the iterate far away.

NEW ENTRY. q_i solves q = r(z - rho_i w_i (q - R_i)), z the logits of row i at W: its residual once the row has moved its own logits. Newton's method, each step multiplied by
log(1 + s) / s (s: the largest change of a difference of two logits), until s < 1e-3, at most 12 steps.

ROUNDS. A round reads row i f_i times, in random order, by batches of b, each time with the weight w_i = (visits left in the round) / (n b f_i): the batch speaks for the visits to come.
    f_i = clip(e_i / tau, 1, cap) / (1 + max(0, log(mean of e / e_i)) / law),    at least clip((a_i / L)^(1/2), 1, rest cap) / rest,        e_i = 2 rho_i max_k |R_ik| / b,
e_i being how far the entry of the row pushes its own logits between two visits: a row that pushes them by more than tau is read several times, a row that pushes much less than the
others is read less than once per round, and a long row is read often even when it is well fitted. Fractions of a visit are carried to the next round. In the first round |R_ik| is
replaced by (K-1)/K^2, f_i = clip(e_i / tau, 1, cap), and every row is read at least once.

C, WHAT THE DIAGONAL DOES NOT SEE (class by class; only if the norms differ).
    C = sum over the groups of mu_g mu_g^T / s_g  +  (1/b) sum over the long rows of |R_i| x_i x_i^T,        mu_g = (1/n) sum over the group of |R_i| x_i,   s_g = (1/n) sum of |R_i|.
Groups: the rows whose length falls in the same power of 4, counted from that of L: below, the same, 4 times, 16 times and more (at most `groups`). Long rows: those with a_i > over L,
at most `heavy` by the definition of L; their vectors are kept. (D + lr K/(K-1) C)^(-1) is applied by Woodbury's identity: one matrix of size groups + long rows per class,
inverted at each refresh.

THE STEP. lr_0 = kappa c b / (pbar L) at the start: a batch then moves the logits of a row of median length by about c times its residuals. At round r, lr = lr_0 max(1, grow r), but
not above bound b / (pbar a'), a' the largest length outside the long rows (so that rho_i / b stays below `bound`), and never below lr_0.

COUNTED COST. One gradient per row read; the first read, n/(2K) gradients per sweep (the price of a product of the data with one vector: n/(2K) or n/K in all); one gradient per long
row at each update; 1/(2K) gradient each time a length is recomputed. Nothing else reads the data. Memory: about 2 n K + (5 + 2 groups) K d + 4 n floats, and the long rows.
Constants: beta1 and refresh are those of the dense shape; ten of its own, c, grow, bound, tau, cap, law, rest, groups, heavy, over, and the threshold EVEN (what each one is needed for, and a
variant with eight: paper/adam/notes/v3_r3_sparse.md)."""
import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

DEFAULT = {"kappa": 1.0, "beta1": 0.3, "refresh": 10, "b": 0,                       # as in the dense shape; the batch (0: prob.b)
           "c": 3.0, "grow": 0.5, "bound": 3000.0,                                   # the step, from round to round
           "tau": 2.0, "cap": 10.0, "law": 2.0, "rest": 4.0,                         # how many times a row is read in a round
           "groups": 4, "heavy": 16, "over": 200.0}                                  # what the diagonal does not see
EVEN = 0.01                                                                          # below it the rows are treated as rows of equal norms


def own_entry(P, R, Y, rho):
    """softmax(v) for v + rho (softmax(v) - Y - R) = log P, row by row (P: probabilities at W, Y: labels, R: old entries)."""
    z = np.log(np.maximum(P, 1e-300))
    v, live, P = z.copy(), np.arange(len(z)), P.copy()
    for _ in range(12):
        p, r = P[live], rho[live][:, None]
        a = 1.0 / (1.0 + r * p)
        x = a * (v[live] - z[live] + r * (p - Y[live] - R[live]))                    # Newton step: the matrix is diagonal plus rank one
        x += r * a * p * (p * x).sum(1, keepdims=True) / (a * p).sum(1, keepdims=True)
        span = np.maximum(x.max(1) - x.min(1), 1e-300)
        v[live] -= x * (np.log1p(span) / span)[:, None]
        P[live] = core.softmax_rows(v[live])
        live = live[span > 1e-3]
        if not len(live):
            break
    return P


class Sparse:
    def __init__(self, prob, seed, rec, given=None):
        o = self.o = {**DEFAULT, **(given or {})}
        n, K, d = prob.n, prob.K, prob.d
        self.p, self.t, self.beta1 = prob, 0, o["beta1"]
        b = self.b = min(n, int(o["b"] or prob.b))                                   # THE BATCH (one line, to follow the rule of the dense shape)
        self.rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
        self.c0 = (K - 1.0) / (K * K)
        self.R, self.U, self.G = np.zeros((n, K)), np.full((n, K), self.c0), np.zeros((K, d))      # entries, the weights counted in S, the table mean
        sums = self.survey()                                                         # THE FIRST READ: norm2, S, inv, tr, pbar, uneven, a, bin (and the sums of the rows by bin)
        heavy = min(int(o["heavy"]), n - 1) if self.uneven else 0
        self.next = float(np.sort(self.a)[-1 - heavy])                               # the largest length outside the long rows
        self.L = max(float(np.median(self.a)), self.next / o["over"], 1e-300)
        self.lr = self.lr0 = o["kappa"] * o["c"] * b / (self.pbar * self.L)
        self.far = (self.a > o["rest"] ** 2 * self.L) & self.uneven                  # the rows whose length follows D
        long = np.flatnonzero(self.a > o["over"] * self.L) if heavy else np.zeros(0, dtype=np.int64)
        self.long = long[np.argsort(-self.a[long])][:heavy]
        if len(self.long):
            self.X = prob._X[self.long].tocsr()                                      # kept: charged in `step`, one gradient per long row and update
            self.Xt = self.X.T.tocsr()
        self.g = 0
        if o["groups"] and self.uneven:
            at = int(np.round(np.log2(self.L) / 2.0))
            ids, grp = np.unique(np.clip(self.bin - at, -1, int(o["groups"]) - 2), return_inverse=True)
            self.grp, self.g = grp.ravel(), len(ids)
            self.Mu, self.s = np.zeros((K, self.g, d)), np.zeros((K, self.g))
            for q, v in sums.items():                                                # at the start every row has the weight c0
                self.Mu[:, int(np.searchsorted(ids, min(max(q - at, -1), int(o["groups"]) - 2)))] += self.c0 * v / n
            self.s += self.c0 * np.bincount(self.grp, minlength=self.g) / n
        self.V, self.round, self.credit = None, 0, self.rng.random(n)
        self.pos, self.order = 0, np.zeros(0, dtype=np.int64)
        self.every, self.due, self.touched = max(1, round(n / (o["refresh"] * b))), 0, []
        self.survey_cost = prob.grads / n
        rec.note_memory(2 * n * K + (5 + 2 * self.g) * K * d + 4 * n + (2 * self.X.nnz if len(self.long) else 0))

    def survey(self):
        """The first read. Each sweep is charged n / (2K) gradients (the rule of prob.project for one vector); the harness has no primitive for the squares, so the charge is written here."""
        p, K, n = self.p, self.p.K, self.p.n
        X = p._X.tocsr()
        X2 = sp.csr_matrix((X.data * X.data, X.indices, X.indptr), shape=X.shape)
        p.grads += n / (2.0 * K)
        self.norm2 = np.asarray(X2.sum(1)).ravel()
        self.S = np.tile(self.c0 * np.asarray(X2.sum(0)).ravel() / n, (K, 1))
        self.tr = float(self.S.sum())
        self.inv = 1.0 / np.sqrt(self.S + p.lam)
        self.pbar = float((self.S * self.inv).sum()) / self.tr
        m4 = float((self.norm2 ** 2).mean())
        self.uneven = m4 > 0 and 1.0 - float(self.norm2.mean()) ** 2 / m4 > EVEN
        self.a = self.norm2
        if not self.uneven:
            return {}
        p.grads += n / (2.0 * K)                                                     # second sweep: the lengths, and the sums of the rows by power of 4 of their length
        self.a = np.asarray(X2 @ self.inv.mean(0)).ravel() / self.pbar
        self.bin = np.round(np.log2(np.maximum(self.a, 1e-300)) / 2.0).astype(np.int64)
        return {int(q): np.asarray(X[np.flatnonzero(self.bin == q)].sum(0)).ravel() for q in np.unique(self.bin)}

    def rows(self):
        """(rows of the batch, their weights w_i)."""
        n, b, o = self.p.n, self.b, self.o
        if self.pos >= len(self.order):                                              # a new round
            if self.t:
                self.round += 1
                room = o["bound"] * b / (self.lr0 * self.pbar * self.next)
                self.lr = self.lr0 * max(1.0, min(o["grow"] * self.round, room))
                self.due = 0
            e = self.lr * self.pbar / b * self.a * 2.0 * (np.abs(self.R) if self.t else self.U).max(1)
            f = np.clip(e / o["tau"], 1.0, o["cap"])
            if self.t:
                f = f / (1.0 + np.maximum(0.0, -np.log(np.maximum(e / e.mean(), 1e-300))) / o["law"])
                f = np.maximum(f, np.clip(np.sqrt(self.a / self.L), 1.0, o["rest"] * o["cap"]) / o["rest"])
            self.credit += f
            self.copies = self.credit.astype(np.int64)
            self.credit -= self.copies
            if not self.t:
                self.copies = np.maximum(1, self.copies)
            self.pos, self.order = 0, self.rng.permutation(np.repeat(np.arange(n), self.copies))
        idx = self.order[self.pos:self.pos + b]
        w = (len(self.order) - self.pos) / n / len(idx)
        self.pos += len(idx)
        idx, cnt = np.unique(idx, return_counts=True)
        return idx, w * cnt / self.copies[idx]

    # ---------------------------------------------------------------- first moment
    def gradient(self, W):
        p, n, K = self.p, self.p.n, self.p.K
        idx, w = self.rows()
        res = p.residuals(W, idx)                                                    # charged: one gradient per row
        P, old = p.probabilities(res, idx), self.R[idx]
        Y = P - res
        z = np.flatnonzero(self.far[idx])
        if len(z):                                                                   # their length with the current D (one product with the squares of the row: 1/(2K) gradient)
            self.a[idx[z]] = np.asarray(p._block2(idx)[z] @ self.inv.mean(0)).ravel() / self.pbar
            p.grads += len(z) / (2.0 * K)
        new = own_entry(P, old, Y, self.lr * self.pbar * w * self.a[idx]) - Y
        B = p.backproject(np.hstack([new - old, w[:, None] * (new - old)]), idx)
        g = self.G + p.lam * W + B[K:]
        self.G += B[:K] / n
        self.R[idx] = new
        self.touched.append(idx)
        self.t += 1
        return g

    # ---------------------------------------------------------------- second moment
    def second_moment(self):
        """`refresh` times per pass, and at updates 1, 2, 4, ...: S follows the entries of the rows read since, V is averaged, the small matrices of Woodbury's identity are inverted."""
        u, p, K, n, beta = self.t - 1, self.p, self.p.K, self.p.n, self.beta1
        if u < self.due:
            return
        self.due = u + min(self.every, max(1, u))
        idx, self.touched = np.unique(np.concatenate(self.touched)), []
        dw = np.abs(self.R[idx]) - self.U[idx]
        self.S = np.maximum(self.S + p.backproject(dw, idx, squared=True) / n, 0.0)
        self.tr += float(dw.sum(1) @ self.norm2[idx]) / n
        self.U[idx] += dw
        self.V = self.S if self.V is None else beta * self.V + (1.0 - beta) * self.S
        self.inv = 1.0 / np.sqrt(self.V + p.lam)
        self.pbar = float((self.S * self.inv).sum()) / max(self.tr, 1e-300)
        g, h, f = self.g, len(self.long), K / (K - 1.0)
        if g:
            for j in np.unique(self.grp[idx]):                                       # the sums of the groups follow (rows just read)
                z = np.flatnonzero(self.grp[idx] == j)
                self.Mu[:, j] += p.backproject(dw[z], idx[z]) / n
                self.s[:, j] += dw[z].sum(0) / n
            self.A = self.Mu * self.inv[:, None]
        self.T = []
        for k in range(K if g + h else 0):
            T = np.zeros((g + h, g + h))
            if g:
                T[:g, :g] = np.diag(np.maximum(self.s[k], 1e-300) / (f * self.lr)) + self.A[k] @ self.Mu[k].T
            if h:
                T[g:, g:] = np.diag(self.b / (np.maximum(self.U[self.long, k], 1e-12) * f * self.lr)) + (self.X.multiply(self.inv[k]) @ self.Xt).toarray()
            if g and h:
                T[g:, :g] = self.X @ self.A[k].T
                T[:g, g:] = T[g:, :g].T
            self.T.append(np.linalg.inv(T))

    # ---------------------------------------------------------------- the step
    def step(self, m):
        s, g, h = self.lr * m * self.inv, self.g, len(self.long)
        if g + h:
            self.p.grads += h                                                        # one gradient per long row (written here: the rows are kept, the harness does not see them)
            z = self.X @ s.T if h else np.zeros((0, len(s)))
            c = np.stack([self.T[k] @ np.r_[self.Mu[k] @ s[k] if g else np.zeros(0), z[:, k]] for k in range(len(s))], 1)
            if h:
                s -= self.inv * (self.Xt @ c[g:]).T
            for k in range(len(s)) if g else ():
                s[k] -= c[:g, k] @ self.A[k]
        return core.gauge(s)

    def report(self):
        return {"updates": self.t, "rounds": self.round, "lr": self.lr / self.lr0, "long": len(self.long), "groups": self.g, "survey": self.survey_cost}
