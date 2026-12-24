"""Engine of CT-Adam ("curvature-table Adam"): Adam whose two averages are read off a table with one entry per training row.

Notation. n rows x_i in R^d, K classes, W in R^(K x d), p_i = softmax(W x_i), r_i(W) = p_i - e_{y_i}, ridge lam/2 |W|^2,
batches of b rows, D = (K-1) d. The curvature of the loss of row i in its logits is diag(p_i) - p_i p_i^T, that is the sum over the
pairs of classes a < c of p_ia p_ic (e_a - e_c)(e_a - e_c)^T.

THE TABLE. Row i keeps what its last visit gave: the residual R_i, the log-probabilities l_i and the curvature C_i (one weight U_i,ac per
pair of classes). Its means over the n rows are kept up to date, and nothing else about the past is remembered:
    G = mean of R_i x_i^T,      H = mean of C_i (x) x_i x_i^T,      h = mean of (C_i l_i) x_i^T.
To first order in the moves of the rows, the full gradient at any W is G + H[W] - h + lam W; it costs no data access.

ONE UPDATE (function run_dense; dense data, D <= D_MAX).
    g = G + lam W + theta (H[W] - h) + (u/n) mean over the new rows of ( r_i(W) - R_i - theta C_i (l_i(W) - l_i) ) x_i^T
                                     + (1/n) sum over the rows read again of the same expression
    m = beta1 m + (1 - beta1) g,          V = beta2 V + (1 - beta2) H          (Adam's two recurrences; V is averaged at each refresh)
    W = W - lr (V + lam I)^(-p) m / (1 - beta1^t)
The new rows are the next ones of a fresh random order per pass, u is the number of rows not visited before in this pass, theta in [0, 1] is
the regression coefficient of the observed on the predicted changes of the residuals.
  Learning rate   lr = kappa min(1/2, c b / n), at most 1/2: a constant step per pass. kappa (default 1) is the tuned hyperparameter.
  First pass      V is the curvature of the rows seen so far (scaled to n rows), averaged with a prior worth D rows: the second moment of the
                  data, scaled to the same trace; exponent p = 1 - 1/2 / (1 + rows seen / (ramp D)), from Adam's 1/2 to 1; step
                  max(lr, first / (t + 2 D / b)), at most 1. Afterwards p = 1.
  Validity        The logits of row i have moved by about s_i = q_i (T - T_i) since its last visit: T is the length of the path of W (root mean square change of
                  the logits, classes weighted by their mean probability), T_i its value at the visit, q_i the ratio measured at the rows that
                  are read twice. The row is read again as soon as s_i exceeds radius (1 + log(1 / (2 k_i))), k_i = 1 - |p_i|^2: a confident row
                  may move further. At most half of a batch is used for this, and one update may not travel so far that more than b rows expire.
  Curvature paid  A stored weight U_i,ac is replaced when it has changed by more than tol (relative; changes below tol times the ridge n lam or
                  below tol/10 times the mean curvature are ignored), at most max(1/4, 25 D / n) weights per row read, by unbiased sampling beyond.
  Long rows       A share psi/4 of the batch re-reads rows drawn by curvature x squared norm; psi in [0, 1] is the dispersion of the squared norms.

ONE UPDATE (function run_diagonal; sparse data, or D > D_MAX). The same table without C_i, a diagonal second moment and p = 1/2:
    q_i = r_i after the row's own correction (one Newton step of the implicit equation: what dual coordinate methods do), written in the table
    g = G + lam W + (u/n') mean over the batch of (q_i - R_i) x_i^T,      S = diagonal of the mean curvature at the table points (exact, free)
    m = beta1 m + (1 - beta1) g,   V = beta2 V + (1 - beta2) S,   W = W - lr m / (1 - beta1^t) / (V / (1 - beta2^t) + lam)^(1/2)
From the second round on, row i takes part in one round out of 1 + log(mean a / a_i) / 2, a_i = k_i |x_i|^2 (every round when a_i is above the mean).

PLAIN ADAM. In both functions the option {"plain": True} gives the iterates of adam.py (minibatch gradient, V = average of g^2, p = 1/2,
beta1 = 0.9, beta2 = 0.999, eps = 1e-8, step lr / (1 + passes)).

CHARGES (protocol, Section 3). One gradient per row read (prob.residuals); 1/n matrix pass per weight paid (prob.weighted_gram) and for the 2 d rows
of the prior. Back-projections are the second half of these gradients and are not charged: two per row in run_dense, two in run_diagonal.
Not a published method. Development code of the study."""
import math
import os
import sys

import numpy as np
import scipy.linalg

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

D_MAX = 1024
DENSE = {"kappa": 1.0, "c": 5.0, "beta1": 0.5, "beta2": 0.5, "plain": False, "lr": 0.0,
         "prior_rows": 2.0, "prior": 1.0, "ramp": 100.0, "first": 5.0, "start": 3.0,
         "tol": 0.3, "floor": 0.1, "pay": 25.0, "radius": 0.5, "again": 0.5, "long": 0.25, "refresh": 20, "check": 50, "slope": 1.0, "at_once": 0.0,
         "eta": 0.0, "guard": 0.0, "floor_ridge": False}
DIAGONAL = {"kappa": 1.0, "c": 1.5, "beta1": 0.9, "beta2": 0.5, "plain": False, "lr": 0.0, "implicit": 1.0, "law": 2.0}
LAST = {}


def options(default, given):
    unknown = set(given) - set(default)
    if unknown:
        raise KeyError(f"_ctadam: unknown option {sorted(unknown)}")
    return {**default, **given}


def dispersion(norm2):
    """psi = 1 - (mean)^2 / mean of squares of the squared row norms: 0 when all rows have the same norm."""
    m4 = float((norm2 * norm2).mean())
    return 1.0 - float(norm2.mean()) ** 2 / m4 if m4 > 0 else 0.0


def thinned(change, old, size, budget, rng):
    """Keeps about `budget` of the changes: change j with probability min(1, size_j / threshold), divided by it (unbiased). The probability is
    raised where needed so that old + change stays nonnegative."""
    s = np.sort(size[size > 0])[::-1]
    room, tail = budget - np.arange(len(s)), np.cumsum(s[::-1])[::-1]
    th = np.where(room > 0, tail / np.maximum(room, 1e-300), np.inf)
    j = np.flatnonzero(s <= th)
    pr = np.minimum(1.0, size / (th[j[0]] if len(j) else s[-1]))
    pr = np.maximum(pr, np.where((change < 0) & (old > 0), -change / np.maximum(old, 1e-300), 0.0))
    return np.where(rng.random(size.shape) < pr, change / np.maximum(pr, 1e-300), 0.0)


def plain_adam(prob, seed, rec, lr):
    """The setting {"plain": True}: Adam, as adam.py."""
    n, K, d, b = prob.n, prob.K, prob.d, prob.b
    W, m, v, t = np.zeros((K, d)), np.zeros((K, d)), np.zeros((K, d)), 0
    rec.note_memory(3 * K * d)
    stream = core.batches(prob, seed, b, "iid")
    while not rec.stop and rec.room(b):
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + prob.lam * W
        eta = lr / (1.0 + t * b / n)
        t += 1
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        W = W - eta * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)
        rec.after_update(W)
    return W


class Table:
    """The entries (R, l, U) of the n rows and the three means G, H, h."""

    def __init__(self, prob, norm2, o, rng):
        n, K, d = prob.n, prob.K, prob.d
        self.p, self.norm2, self.o, self.rng = prob, norm2, o, rng
        self.Q = core.gauge_basis(K)                                    # orthonormal basis of the class directions that change the loss
        self.a, self.c = np.triu_indices(K, 1)
        self.E = np.zeros((len(self.a), K))
        self.E[np.arange(len(self.a)), self.a], self.E[np.arange(len(self.a)), self.c] = 1.0, -1.0
        self.EQ = self.E @ self.Q
        self.R, self.l, self.U = np.zeros((n, K)), np.full((n, K), -math.log(K)), np.zeros((n, len(self.a)))
        self.G, self.h, self.H = np.zeros((K, d)), np.zeros((K, d)), np.zeros(((K - 1) * d,) * 2)
        self.k = np.full(n, 1.0 - 1.0 / K)                              # 1 - |p_i|^2
        self.weight = norm2 / (2.0 * K)                                 # curvature x squared norm of a row, per class direction
        self.weight_sum = float(self.weight.sum())
        self.psum = np.zeros(K)                                         # sum of the stored probabilities of the rows seen
        self.seen, self.nseen = np.zeros(n, dtype=bool), 0
        self.waiting, self.paid = [], 0
        self.share = min(1.0, max(0.25, o["pay"] * (K - 1) * d / n))

    def predicted(self, dl, idx):
        """C_i (l_i(W) - l_i) for the rows idx."""
        return ((dl @ self.E.T) * self.U[idx]) @ self.E

    def model(self, W):
        """H[W] - h."""
        K1, d = self.p.K - 1, self.p.d
        return self.Q @ (self.H @ (self.Q.T @ W).ravel()).reshape(K1, d) - self.h

    def write(self, idx, res, lp, dG, dh):
        P, n = np.exp(lp), self.p.n
        self.psum += P.sum(0) - np.exp(self.l[idx[self.seen[idx]]]).sum(0)
        self.G += dG / n
        self.h += dh / n
        self.R[idx], self.l[idx] = res, lp
        self.k[idx] = np.maximum(1.0 - (P ** 2).sum(1), 0.0)
        new = self.norm2[idx] * 0.5 * self.k[idx] / (self.p.K - 1)
        self.weight_sum += float((new - self.weight[idx]).sum())
        self.weight[idx] = new
        self.nseen += int(np.count_nonzero(~self.seen[idx]))
        self.seen[idx] = True
        self.waiting.append(idx)

    def pay(self):
        """The curvature counted in H follows the stored one on the rows read since the last call (charged)."""
        if not self.waiting:
            return
        p, o, idx = self.p, self.o, np.unique(np.concatenate(self.waiting))
        self.waiting = []
        P, n2 = np.exp(self.l[idx]), self.norm2[idx][:, None]
        new = P[:, self.a] * P[:, self.c]
        change = new - self.U[idx]
        size = np.abs(change) * n2
        floor = p.n * p.lam if o["floor_ridge"] else min(o["floor"] * self.weight_sum / p.n, p.n * p.lam)
        small = size <= o["tol"] * np.maximum(new * n2, floor)
        change[small], size[small] = 0.0, 0.0
        budget = self.share * len(idx)
        if np.count_nonzero(size) > budget:
            change = thinned(change, self.U[idx], size, budget, self.rng)
        K1, d = p.K - 1, p.d
        used = [j for j in range(len(self.a)) if change[:, j].any()]
        if used:
            grams = []
            for j in used:
                s = np.flatnonzero(change[:, j])
                grams.append(p.weighted_gram(idx[s], change[s, j] / p.n).ravel())
                self.paid += len(s)
            blocks = np.einsum("la,lc->lac", self.EQ[used], self.EQ[used]).reshape(len(used), -1).T @ np.array(grams)
            self.H += blocks.reshape(K1, K1, d, d).transpose(0, 2, 1, 3).reshape(K1 * d, K1 * d)
            self.h += p.backproject(((self.l[idx] @ self.E.T) * change) @ self.E, idx) / p.n
            self.U[idx] += change


class Validity:
    """Which stored rows are too old to be trusted, in terms of the distance travelled by their logits."""

    def __init__(self, n, norm2, radius, slope=1.0, eta=0.0):
        self.slope, self.eta = slope, eta
        self.radius, self.travel, self.speed, self.limit = radius, 0.0, 0.0, math.inf
        self.base = np.sqrt(norm2 / norm2.mean())                       # relative length of a row
        self.own, self.at, self.twice = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
        self.num = self.den = 0.0
        self.ratio = 1.0

    def observe(self, idx, moved):
        """Rows read for the second time or more: their logits have moved by `moved` while the path grew by travel - at."""
        dist = self.travel - self.at[idx]
        self.own[idx] = moved / np.maximum(dist, 1e-12)
        self.twice[idx] = True
        self.num = 0.95 * self.num + 0.05 * float((moved ** 2).mean())
        self.den = 0.95 * self.den + 0.05 * float(((self.base[idx] * dist) ** 2).mean())
        if self.den > 0:
            self.ratio = math.sqrt(self.num / self.den)

    def expired(self, k, seen, b, ahead, most):
        """The rows that will have left their radius within `ahead` updates (at most `most`, the worst first); sets the longest step allowed."""
        rows = np.flatnonzero(seen)
        q = np.maximum(self.ratio * self.base[rows], np.where(self.twice[rows], self.own[rows], 0.0))
        kr = np.maximum(k[rows], 1e-12)
        if self.eta > 0:                                                # the radius of the theorem: relative error at most eta
            r = np.log1p(2.0 * self.eta / np.sqrt(np.minimum(2.0 * kr, 1.0))) / np.maximum(q, 1e-12)
        else:
            r = self.radius * (1.0 + self.slope * np.maximum(0.0, np.log(0.5 / kr))) / np.maximum(q, 1e-12)
        self.limit = b / max(float((1.0 / r).sum()), 1e-300)
        over = self.travel + ahead * self.speed - self.at[rows] - r
        j = np.flatnonzero(over > 0)
        if len(j) > most:
            j = j[np.argpartition(-(over[j] / r[j]), most)[:most]]
        return rows[j]


def run_dense(prob, seed, rec, given=None):
    o = options(DENSE, given or {})
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    if o["plain"]:
        return plain_adam(prob, seed, rec, o["lr"])
    K1, D = K - 1, (K - 1) * d
    lr = min(0.5, o["lr"] or o["kappa"] * min(0.5, o["c"] * b / n))
    b1, b2 = o["beta1"], o["beta2"]
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    norm2, rms = prob.feature_stats()                                   # |x_i|^2 and the root mean squares of the features: free
    T, val = Table(prob, norm2, o, rng), Validity(n, norm2, o["radius"], o["slope"], o["eta"])
    W, m = np.zeros((K, d)), np.zeros((K, d))
    rec.note_memory(2 * n * K + n * len(T.a) + 6 * n + 4 * K * d + 4 * D * D + d * d)

    # the prior: the second moment of the data, from about prior_rows * d rows (charged), with its exact diagonal (free)
    s0 = min(n, max(b, int(round(o["prior_rows"] * d))))
    pr = np.minimum(1.0, s0 * (0.5 / n + 0.5 * norm2 / norm2.sum())) if s0 < n else np.ones(n)
    rows = np.flatnonzero(rng.random(n) < pr)
    Sigma = prob.weighted_gram(rows, 1.0 / (n * pr[rows]))
    Sigma = Sigma + np.diag(np.maximum(rms ** 2 - np.diag(Sigma), 0.0))
    V0 = np.kron(np.eye(K1) / K, Sigma)
    V = V0

    per_pass = max(1, round(n / b))
    refresh, check = max(1, round(n / (o["refresh"] * b))), max(1, round(n / (o["check"] * b)))
    n_long = int(round(b * o["long"] * dispersion(norm2)))
    order, todo, left, pos, passes = rng.permutation(n), np.ones(n, dtype=bool), n, 0, 0
    queue, n_again = np.zeros(0, dtype=np.int64), 0
    theta, tn, td = 1.0, 0.0, 0.0
    t = next_refresh = next_check = shortened = reread = 0
    solve = root = None
    p = 1.0
    while not rec.stop and rec.room(b):
        if pos >= n:
            pos, left, passes, order = 0, n, passes + 1, rng.permutation(n)
            todo[:] = True
        first = passes == 0

        # ---- the rows of this update: expired rows, long rows, then the next rows of the pass
        if t >= next_check and T.nseen:
            queue = rng.permutation(val.expired(T.k, T.seen, b, check, int(o["again"] * b * check)))
            n_again, next_check = min(int(o["again"] * b), math.ceil(len(queue) / check)), t + check
            reread += len(queue)
        extra, queue = queue[:n_again], queue[n_again:]
        if n_long:
            if t % refresh == 0:
                law = T.weight + T.weight_sum / norm2.sum() * norm2
                law = np.cumsum(0.1 / n + 0.9 * law / law.sum())
            extra = np.union1d(extra, np.minimum(np.searchsorted(law, rng.random(n_long) * law[-1], side="right"), n - 1))
        left -= int(np.count_nonzero(todo[extra]))
        todo[extra] = False
        block = order[pos:pos + max(1, b - len(extra))]
        pos += len(block)
        new = block[todo[block]]
        todo[new] = False
        idx, nb = np.concatenate([new, extra]), len(new)
        if len(idx) == 0:
            continue

        # ---- what these rows say, compared with what the table predicts
        res = prob.residuals(W, idx)                                    # charged: one gradient per row
        lp = np.log(np.maximum(prob.probabilities(res, idx), 1e-300))
        dr, dl, old = res - T.R[idx], lp - T.l[idx], T.seen[idx]
        pred = T.predicted(dl, idx)
        if old.any():
            i = idx[old]
            P = 0.5 * (np.exp(lp[old]) + np.exp(T.l[i]))
            w2 = np.maximum(P[:, T.a] * P[:, T.c], 1e-300)              # moves of the pairs of classes that share the probability of the row
            val.observe(i, np.sqrt((w2 * (dl[old] @ T.E.T) ** 2).sum(1) / w2.sum(1)))
            wt = norm2[i][:, None]
            tn = 0.8 * tn + 0.2 * float((dr[old] * pred[old] * wt).sum())
            td = 0.8 * td + 0.2 * float((pred[old] ** 2 * wt).sum())
            theta = min(1.0, max(0.0, tn / td)) if td > 0 else theta

        # ---- the gradient estimate, then the table
        g = T.G + lam * W + theta * T.model(W)
        both = np.hstack([dr, pred])
        B = prob.backproject(both[:nb], idx[:nb]) if nb else np.zeros((2 * K, d))
        A = prob.backproject(both[nb:], idx[nb:]) if len(extra) else np.zeros((2 * K, d))
        if nb:
            g += (B[:K] - theta * B[K:]) * (left / n / nb)
            left -= nb
        g += (A[:K] - theta * A[K:]) / n
        T.write(idx, res, lp, A[:K] + B[:K], A[K:] + B[K:])
        val.at[idx] = val.travel

        # ---- Adam's second moment, 20 times per pass (and at updates 1, 2, 4, ...)
        surge = False
        if o["at_once"] > 0:                                            # a row whose curvature exceeds what V holds in a mean direction
            Pn = np.exp(lp)
            gain = float(((Pn[:, T.a] * Pn[:, T.c] - T.U[idx]).max(1) * norm2[idx]).max()) / (T.nseen if first else n)
            surge = gain > o["at_once"] * (float(np.trace(V)) / D + lam)
        if t >= next_refresh or surge or (root is not None and not first):
            T.pay()
            if first:
                w0 = o["prior"] * D / (o["prior"] * D + T.nseen)
                V = T.H * (n / T.nseen)
                V = (1.0 - w0) * V + (w0 * float(np.trace(V)) / float(np.trace(V0))) * V0
                p = 1.0 - 0.5 / (1.0 + (t + 1) * b / (o["ramp"] * D)) if o["ramp"] > 0 else 1.0
            else:
                V = b2 * V + (1.0 - b2) * T.H
                p = 1.0
            ridge = max(lam, o["guard"] / T.nseen) if first else lam
            solve = root = None
            if p == 1.0:
                try:
                    M = V.copy()
                    M[np.diag_indices(D)] += ridge
                    solve = scipy.linalg.cho_factor(M, lower=True, overwrite_a=True, check_finite=False)
                except np.linalg.LinAlgError:
                    pass
            if solve is None:
                e, X = np.linalg.eigh(0.5 * (V + V.T))
                e = np.maximum(e, 0.0) + ridge
                root = (X * (e ** -p * float(e.mean()) ** (p - 1.0))) @ X.T
            next_refresh = t + min(refresh, max(1, t))

        # ---- Adam's step
        eta = max(lr, min(1.0, o["first"] / (t + 1 + 2.0 * D / b))) if first and o["first"] > 0 else lr
        t += 1
        m = b1 * m + (1.0 - b1) * g
        mh = (T.Q.T @ m).ravel() / (1.0 - b1 ** t)
        N = T.Q @ (root @ mh if solve is None else scipy.linalg.cho_solve(solve, mh, check_finite=False)).reshape(K1, d)
        length = eta * math.sqrt(max(2.0 * float((T.psum / T.nseen) @ ((N @ Sigma) * N).sum(1)), 0.0))
        most = min(1.0, max(val.limit, o["start"] / t if first else 0.0))
        if length > most:
            eta, length, shortened = eta * most / length, most, shortened + 1
        W -= eta * N
        val.travel += length
        val.speed = 0.7 * val.speed + 0.3 * length
        if t % (per_pass * core.REMEAN_PASSES) == 0:
            T.G[...] = prob.full_backproject(T.R) / n                   # rounding control, as core.saga_run
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "shortened": shortened, "theta": theta, "reread": reread / n, "paid": T.paid / n, "travel": val.travel,
                 "ratio": val.ratio, "clipped": shortened, "paid_per_row": reread / n})
    return W


def own_correction(P, T, rho):
    """(I + rho (diag p - p p^T))^(-1) (p - t), row by row: the change of the residual once the row has moved its own logits (one Newton step)."""
    r = rho[:, None]
    a = 1.0 / (1.0 + r * P)
    x = a * (P - T)
    return x + r * a * P * (P * x).sum(1, keepdims=True) / (a * P).sum(1, keepdims=True)


def run_diagonal(prob, seed, rec, given=None):
    o = options(DIAGONAL, given or {})
    n, K, d, lam, b = prob.n, prob.K, prob.d, prob.lam, prob.b
    if o["plain"]:
        return plain_adam(prob, seed, rec, o["lr"])
    b1, b2 = o["beta1"], o["beta2"]
    norm2, rms = prob.feature_stats()
    c0 = (K - 1.0) / (K * K)
    R, G, W, m, v = np.zeros((n, K)), np.zeros((K, d)), np.zeros((K, d)), np.zeros((K, d)), np.zeros((K, d))
    C, S = np.full((n, K), c0), np.tile(rms ** 2 * c0, (K, 1))          # p (1 - p) of every row and its mean against x^2: the diagonal curvature
    tr = float(S.sum())
    pbar = float((S / np.sqrt(S + lam)).sum()) / tr                     # mean of x_i^T P x_i / |x_i|^2 in the metric P of the step
    lr = o["lr"] or o["kappa"] * o["c"] * b / (pbar * float(norm2.mean()))   # a row of mean length moves its own logits by c times its residual
    rec.note_memory(2 * n * K + 5 * K * d + 2 * n)
    rng, credit = np.random.default_rng([seed, 77]), None
    order, pos, rounds, t = rng.permutation(n), 0, 0, 0
    per_pass = max(1, round(n / b))
    while not rec.stop and rec.room(b):
        if pos >= len(order):
            pos, rounds, order = 0, rounds + 1, rng.permutation(n)
            if o["law"] > 0:                                            # a row of small curvature takes part in fewer rounds
                a = C.sum(1) * norm2
                freq = 1.0 / (1.0 + np.maximum(0.0, -np.log(np.maximum(a / a.mean(), 1e-300))) / o["law"])
                credit = (rng.random(n) if credit is None else credit) + freq
                take = credit >= 1.0
                credit -= take
                order = order[take[order]]
        idx = order[pos:pos + b]
        nb = len(idx)
        res = prob.residuals(W, idx)
        weight = (len(order) - pos) / n / nb                            # (rows of this round not yet visited) / n
        P, old = prob.probabilities(res, idx), R[idx]
        new = old + own_correction(P, P - (res - old), (o["implicit"] * lr * weight * pbar) * norm2[idx])
        dG = prob.backproject(new - old, idx)
        g = G + lam * W + weight * dG
        G += dG / n
        R[idx] = new
        Pn = prob.probabilities(new, idx)
        cn = Pn * (1.0 - Pn)
        S += prob.backproject(cn - C[idx], idx, squared=True) / n
        tr += float((cn - C[idx]).sum(1) @ norm2[idx]) / n
        C[idx] = cn
        pos += nb
        t += 1
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * np.maximum(S, 0.0)
        den = np.sqrt(v / (1.0 - b2 ** t) + lam)
        step = (lr / (1.0 - b1 ** t)) * m / den
        core.gauge(step)
        W -= step
        pbar = float((S / den).sum()) / max(tr, 1e-300)
        if t % (per_pass * core.REMEAN_PASSES) == 0:
            G[...] = prob.full_backproject(R) / n
        rec.after_update(W)
    LAST.clear()
    LAST.update({"updates": t, "rounds": rounds})
    return W


def run_mc(prob, cfg, seed, rec, opt):
    """Entry of the development driver."""
    given = {k: v for k, v in opt.items() if k != "dbg"}
    dense = not prob.sparse and (prob.K - 1) * prob.d <= D_MAX
    return (run_dense if dense else run_diagonal)(prob, seed, rec, given)
