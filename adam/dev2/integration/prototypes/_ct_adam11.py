"""Engine of CT-Adam ("curvature-table Adam"): Adam whose two averages are fed by a table with one entry per training row.

Notation. n rows x_i in R^d, K classes, W in R^(K x d), p_i = softmax(W x_i), r_i(W) = p_i - e_{y_i}, ridge lam/2 |W|^2,
batches of b rows, D = (K-1) d. The curvature of the loss of row i in its logits is diag(p_i) - p_i p_i^T, that is the sum over the
pairs of classes a < c of p_ia p_ic (e_a - e_c)(e_a - e_c)^T.

THE LOOP (function adam). Adam's three recurrences:
    m_t = beta1 m_{t-1} + (1 - beta1) g_t,     V_t = beta2 V_{t-1} + (1 - beta2) S_t,     W_t = W_{t-1} - eta_t (V_t + ...)^(-p) m_t / (1 - beta1^t)
A "feed" gives g_t, S_t, eta_t and p. With the feed Minibatch (g_t = gradient of a batch, S_t = g_t^2, p = 1/2, bias correction of V, eps) this is
Adam itself, bit for bit. With a table, six things differ from Adam: beta1 = beta2 = 1/2 (0.9 and 0.999 in Adam) in the dense shapes; g_t and S_t are read off the table; V is a matrix for dense data; p = 1 after the
first pass (dense shape), so that the step is a damped Newton step; V is recomputed, not averaged, during the first pass and is then refreshed about 20 times per pass
(dense shape), without bias correction; the learning rate follows the sizes and a limit on the distance travelled.
The shape of V depends on the sizes only (function feed).

THE TABLE. Row i keeps what its last visit gave: the residual R_i, the log-probabilities l_i and the curvature C_i (one weight U_i,ac per
pair of classes; it may lag behind the last visit, see "Curvature paid"). Its means over the n rows are kept up to date (the other quantities kept are the path length, the time and the measured ratio of the
last visit of each row, the two sums of theta and the mean probabilities):
    G = mean of R_i x_i^T,      H = mean of C_i (x) x_i x_i^T,      h = mean of (C_i l_i) x_i^T.
To first order in the moves of the rows, the full gradient at any W is G + H[W] - h + lam W; it costs no data access.

DENSE DATA, D <= D_MAX (class DenseTable). V is a D x D matrix, S_t = H (what the second moment of Adam estimates, for a table), and
    g_t = G + lam W + theta (H[W] - h) + (u/n) mean over the new rows of ( r_i(W) - R_i - theta C_i (l_i(W) - l_i) ) x_i^T
                                       + (1/n) sum over the rows read again of the same expression.
The new rows are the next ones of a fresh random order per pass, u is the number of rows not visited before in this pass, theta in [0, 1] is
the regression coefficient of the observed on the predicted changes of the residuals.
  Learning rate   eta = kappa min(1/2, c b / n), at most 1/2: a constant step per pass. kappa (default 1) is the tuned hyperparameter.
  First pass      V is the curvature of the rows seen so far (scaled to n rows), averaged with a prior worth D rows: the second moment of the
                  data, scaled to the same trace; at least s/(rows seen) is added to V instead of lam, s the mean square of a feature (1 for scaled data);
                  V^(-p) is multiplied by (mean eigenvalue)^(p-1), and p = 1 - 1/2 / (1 + rows seen / (ramp D)) starts at Adam's 1/2 and grows (at the end of the pass it is between 0.5 and 1, according to n / D); step
                  max(eta, first / (t + 2 D / b)), at most 1. Afterwards p = 1.
  Validity        T is the length of the path of W: the sum over the updates of sqrt(2 sum_a pbar_a |N_a|^2_Sigma), N the step, pbar the mean probabilities, Sigma nine
                  tenths of the sampled second moment of the data plus one tenth of its exact diagonal (alone, the sampled one can be blind to a direction of rare
                  features: the length of the steps is then underestimated and the run can diverge). The logits of row i are taken to have moved by s_i = q_i (T - T_i) since its last visit T_i; q_i is |x_i| (relative)
                  times a ratio fitted on the rows that are read twice, or the ratio seen at the last visit of the row if larger; the move of a row read twice is the root mean square over the
                  pairs of classes, weighted by p_a p_c. The row is read again as soon as s_i exceeds log(1 + 2 tol_r / sqrt(min(1, 2 k_i))), k_i = 1 - |p_i|^2,
                  tol_r = eta (option). For K = 2 this is the radius within which a stored residual is wrong by at most tol_r in the metric of the step (theory note
                  T9); for K > 2 the theorem speaks of the largest move over the pairs, and the rule is a heuristic. At most half of a batch is used for this,
                  and one update may not travel so far that more than b rows expire.
  Curvature paid  A stored weight U_i,ac is replaced when it has changed by more than tol relative to its new value; changes below tol times the smaller of
                  the ridge n lam and a tenth of the mean curvature are ignored too (mean curvature: the mean over the rows of |x_i|^2 sum over the pairs of p_a p_c, divided by K - 1); a weight below 1e-12 is always set to zero (its logarithm is not
                  reliable). The number of weights paid per row read is at most min(1, max(1/4, 25 D / n)). Beyond, the largest changes (times |x_i|^2) are
                  paid, in full, and the weights that must become zero come on top. While the table is being filled (some row not read yet, or nothing paid yet) the changes
                  are drawn at random without bias instead, so that V has the right size from the start; a weight may then exceed its largest true value, 1/4, until it is
                  paid again. (At lam = 1e-2/n a draw throughout is better on two problems, shuttle and synthetic data with 26 classes; elsewhere it is equal or worse.)
  Long rows       A share psi/4 of the batch re-reads rows drawn by curvature x squared norm; psi in [0, 1] is the dispersion of the squared norms.

DENSE DATA, D > D_MAX (class WideTable). The same method with the same H, kept as one d x d matrix H_l per pair of classes l = (a, c), e_l = e_a - e_c:
    H[M] = sum over l of e_l e_l^T M H_l,      V_l = beta2 V_l + (1 - beta2) H_l,      W = W - eta x,   V[x] + lam x = m / (1 - beta1^t).
What differs from the shape above:
  The step        x is carried from one update to the next and improved by 3 conjugate-gradient steps on V, which read no data. Preconditioner: S (x) (A + lam I), A = (2 / (K-1)) sum of
                  the V_l, S the class factor made of their traces (plus 0.02 I). x is therefore an approximate solution.
  First pass      No curvature is paid: V is the second moment of the data, scaled to the mean curvature of the rows seen, with p = 1 - 1/2 / (1 + rows seen / (10 d)); steps
                  max(eta, first / (t + 2 d / b)).
  Curvature paid  Changes below tol times the mean curvature are ignored (a tenth of it above).
  Rows read again At most a fifth of a batch in the first pass (`again_first`): with a half, only half of the rows are seen after n gradients. The path of a pass is at most 5.
                  The first pass ends after n gradients even if some rows have not been read. Long rows: a share psi/2 of the batch instead of psi/4.
  Own-row step    After the first pass the entry written is the one that the row has after its own move, as in the diagonal shape: l_i(W) - rho_i q, q = (I + rho_i (C_i(W) - theta C_i)_+)^(-1)
                  (observed minus predicted change of the residual), rho_i = eta w_i |x_i|^2 pbar, w_i the weight of the row in g, pbar the mean of x^T P x / |x|^2 (four random probes).

SPARSE DATA (class DiagonalTable). The same table without C_i, S_t = the exact diagonal of the mean curvature at the table points (free), p = 1/2:
    q_i = r_i after the row's own correction (one Newton step of the implicit equation: what dual coordinate methods do), written in the table
    g_t = G + lam W + (u/n) mean over the batch of (q_i - R_i) x_i^T,      u = the rows of this round not visited yet
From the second round on, row i takes part in one round out of 1 + log(mean a / a_i) / 2, a_i = k_i |x_i|^2 (every round when a_i is above the mean).
eta = kappa c b / (pbar mean |x_i|^2), pbar = the mean of x^T P x / |x|^2 at the start, P the metric of the step: a row of mean length moves its logits by c residuals.

CHARGES (protocol, Section 3). One gradient per row read (prob.residuals); 1/n matrix pass per weight paid (prob.weighted_gram) and per row of the prior
(max(b, 2 d) in expectation). The products with matrices in memory (V, conjugate gradients) read no data. Back-projections are the second half of these gradients and are not charged. A row read uses up to three
of them in both dense shapes (residual, prediction, and the correction of h when its curvature is paid) and two in the diagonal shape. Not a published method. Development code of the study."""
import math
import os
import sys

import numpy as np
import scipy.linalg
import scipy.linalg.blas as blas

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

D_MAX = 1024
TINY = 1e-12
PLAIN = {"lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8}
DENSE = {"kappa": 1.0, "c": 5.0, "beta1": 0.5, "beta2": 0.5,
         "prior_rows": 2.0, "prior": 1.0, "ramp": 100.0, "first": 5.0, "start": 3.0, "guard": 1.0,
         "tol": 0.3, "floor": 0.1, "floor_ridge": 1.0, "pay": 25.0, "eta": 0.5, "again": 0.5, "again_first": 0.5, "travel": math.inf, "mix": 0.1, "long": 0.25, "count": False, "refresh": 20, "check": 50}
WIDE = {**DENSE, "floor": 1.0, "floor_ridge": math.inf, "ramp": 10.0, "again_first": 0.2, "travel": 5.0, "cg": 3, "own": 1.0, "own_first": True, "long": 0.5, "count": True}
DIAGONAL = {"kappa": 1.0, "c": 1.5, "beta1": 0.9, "beta2": 0.5, "implicit": 1.0, "law": 2.0}
LAST = {}


def options(default, given):
    unknown = set(given or {}) - set(default)
    if unknown:
        raise KeyError(f"ct_adam: unknown option {sorted(unknown)}")
    return {**default, **(given or {})}


def adam(prob, rec, feed):
    """Adam (Kingma and Ba, Algorithm 1). The feed gives the two quantities that are averaged, g_t and S_t, and the length of the step."""
    W, m, V, t = np.zeros((prob.K, prob.d)), np.zeros((prob.K, prob.d)), None, 0
    while not rec.stop and rec.room(prob.b):
        g = feed.gradient(W)
        t += 1
        m = feed.beta1 * m + (1.0 - feed.beta1) * g
        V = feed.second_moment(V, g)                                    # beta2 V + (1 - beta2) S_t
        W = W - feed.step(m / (1.0 - feed.beta1 ** t), V)
        rec.after_update(W)
    return W


class Minibatch:
    """Plain Adam: g_t is the gradient of a batch, S_t its square."""

    def __init__(self, prob, seed, rec, given=None):
        self.p, self.o, self.t = prob, options(PLAIN, given), 0
        self.beta1, self.stream = self.o["beta1"], core.batches(prob, seed, prob.b, "iid")
        rec.note_memory(3 * prob.K * prob.d)

    def gradient(self, W):
        idx = next(self.stream)
        self.t += 1
        return self.p.backproject(self.p.residuals(W, idx), idx) / len(idx) + self.p.lam * W

    def second_moment(self, V, g):
        b2 = self.o["beta2"]
        return b2 * (0.0 if V is None else V) + (1.0 - b2) * g * g

    def step(self, m, V):
        lr = self.o["lr"] / (1.0 + (self.t - 1) * self.p.b / self.p.n)
        return lr * m / (np.sqrt(V / (1.0 - self.o["beta2"] ** self.t)) + self.o["eps"])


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
        new[new < TINY] = 0.0                                           # the logarithm of such a probability is not reliable (rounding, underflow)
        change = new - self.U[idx]
        size = np.abs(change) * n2
        floor = min(o["floor"] * self.weight_sum / p.n, o["floor_ridge"] * p.n * p.lam)
        small = (size <= o["tol"] * np.maximum(new * n2, floor)) & ((new > 0) | (change == 0))
        change[small], size[small] = 0.0, 0.0
        budget, count = self.share * len(idx), np.count_nonzero(size)
        if count > budget:
            if self.nseen < p.n or not self.paid:                       # the table is being filled: a draw without bias
                change = thinned(change, self.U[idx], size, budget, self.rng)
            else:                                                       # the largest changes, in full, and every weight that must become zero
                k = max(1, int(round(budget)))
                cut = np.partition(size.ravel(), size.size - k)[size.size - k]
                change = np.where((size >= max(cut, 1e-300)) | (new == 0), change, 0.0)
        used = [j for j in range(len(self.a)) if change[:, j].any()]
        if used:
            grams = []
            for j in used:
                s = np.flatnonzero(change[:, j])
                grams.append(p.weighted_gram(idx[s], change[s, j] / p.n))
                self.paid += len(s)
            self.add(used, np.array(grams))
            self.h += p.backproject(((self.l[idx] @ self.E.T) * change) @ self.E, idx) / p.n
            self.U[idx] += change

    def add(self, used, grams):
        """Adds one d x d matrix per pair of classes to H."""
        K1, d = self.p.K - 1, self.p.d
        blocks = np.einsum("la,lc->lac", self.EQ[used], self.EQ[used]).reshape(len(used), -1).T @ grams.reshape(len(used), -1)
        self.H += blocks.reshape(K1, K1, d, d).transpose(0, 2, 1, 3).reshape(K1 * d, K1 * d)


class PairTable(Table):
    """The same table, H kept as one d x d matrix per pair of classes: H[M] = sum over the pairs of e_l e_l^T M H_l, e_l = e_a - e_c."""

    def __init__(self, prob, norm2, o, rng):
        super().__init__(prob, norm2, o, rng)
        self.H = np.zeros((len(self.a), prob.d, prob.d))                # replaces the D x D array, which was never touched

    def add(self, used, grams):
        for j, M in zip(used, grams):
            self.H[j] += M

    def apply(self, H, M):
        E, symv = self.E.astype(M.dtype), blas.ssymv if M.dtype == np.float32 else blas.dsymv
        Y = E @ M
        return E.T @ np.array([symv(1.0, H[j].T, Y[j]) for j in range(len(H))])

    def model(self, W):
        return self.apply(self.H, W) - self.h

    def own_move(self, idx, lp, res, rest, theta, rho):
        """Log-probabilities and residuals of the rows idx after their own move: rest = observed - predicted change of the residual."""
        P, K = np.exp(lp), self.p.K
        u = np.maximum(P[:, self.a] * P[:, self.c] - theta * self.U[idx], 0.0)
        M = np.eye(K) + (self.E.T[None] * (u * rho[:, None])[:, None, :]) @ self.E
        z = lp - rho[:, None] * np.linalg.solve(M, rest[:, :, None])[:, :, 0]
        z -= z.max(1, keepdims=True)
        z = np.maximum(z - np.log(np.exp(z).sum(1, keepdims=True)), math.log(1e-300))
        return z, np.exp(z) - (P - res)                                 # P - res is the indicator of the label


class Validity:
    """Which stored rows are too old to be trusted, in terms of the distance travelled by their logits."""

    def __init__(self, n, norm2, eta):
        self.eta, self.travel, self.speed, self.limit = eta, 0.0, 0.0, math.inf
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
        r = np.log1p(2.0 * self.eta / np.sqrt(np.clip(2.0 * k[rows], 2e-12, 1.0))) / np.maximum(q, 1e-12)
        self.limit = b / max(float((1.0 / r).sum()), 1e-300)
        over = self.travel + ahead * self.speed - self.at[rows] - r
        j = np.flatnonzero(over > 0)
        if len(j) > most:
            j = j[np.argpartition(-(over[j] / r[j]), most)[:most]]
        return rows[j]


class DenseTable:
    """Dense data, D = (K-1) d <= D_MAX: g_t and S_t = H (a D x D matrix) read off the table."""
    default, table = DENSE, Table

    def __init__(self, prob, seed, rec, given=None):
        o = self.o = options(self.default, given)
        n, K, d, b = prob.n, prob.K, prob.d, prob.b
        self.p, self.D, self.t = prob, (K - 1) * d, 0
        self.lr = min(0.5, o["kappa"] * min(0.5, o["c"] * b / n))
        self.beta1, self.rng = o["beta1"], np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
        self.norm2, rms = prob.feature_stats()                          # |x_i|^2 and the root mean squares of the features: free
        self.unit = float((rms ** 2).mean())
        self.T, self.val = self.table(prob, self.norm2, o, self.rng), Validity(n, self.norm2, o["eta"])
        # the prior: the second moment of the data, from about prior_rows * d rows, at least b (charged), with its exact diagonal (free)
        s0 = min(n, max(b, int(round(o["prior_rows"] * d))))
        pr = np.minimum(1.0, s0 * (0.5 / n + 0.5 * self.norm2 / self.norm2.sum())) if s0 < n else np.ones(n)
        rows = np.flatnonzero(self.rng.random(n) < pr)
        Sigma = prob.weighted_gram(rows, 1.0 / (n * pr[rows]))
        self.Sigma = Sigma + np.diag(np.maximum(rms ** 2 - np.diag(Sigma), 0.0))
        self.Path = (1.0 - o["mix"]) * self.Sigma + o["mix"] * np.diag(rms ** 2)    # measures the steps: a sampled matrix may be blind to rare features
        self.per_pass = max(1, round(n / b))
        self.refresh, self.check = max(1, round(n / (o["refresh"] * b))), max(1, round(n / (o["check"] * b)))
        self.n_long = int(round(b * o["long"] * dispersion(self.norm2)))
        self.order, self.todo, self.left, self.pos, self.first = self.rng.permutation(n), np.ones(n, dtype=bool), n, 0, True
        self.queue, self.n_again = np.zeros(0, dtype=np.int64), 0
        self.theta, self.tn, self.td = 1.0, 0.0, 0.0
        self.next_refresh = self.next_check = self.shortened = self.reread = 0
        self.solve, self.root, self.pbar, self.eta = None, None, 0.0, 0.0
        self.start(rec)

    def start(self, rec):
        n, K, d = self.p.n, self.p.K, self.p.d
        self.V0 = np.kron(np.eye(K - 1) / K, self.Sigma)
        rec.note_memory(2 * n * K + n * len(self.T.a) + 6 * n + 4 * K * d + 4 * self.D ** 2 + d * d)

    def rows(self):
        """The rows of this update: (new rows of the pass, rows read again: expired ones and long ones)."""
        n, b, o, T, t = self.p.n, self.p.b, self.o, self.T, self.t
        if o["count"] and self.p.grads >= n:                            # wide shape: the first pass ends after n gradients, whatever was read again
            self.first = False
        while True:
            if self.pos >= n:
                self.pos, self.left, self.first, self.order = 0, n, False, self.rng.permutation(n)
                self.todo[:] = True
            if t >= self.next_check and T.nseen:
                share = min(o["again"], o["again_first"]) if self.first else o["again"]
                self.queue = self.rng.permutation(self.val.expired(T.k, T.seen, b, self.check, int(share * b * self.check)))
                self.n_again, self.next_check = min(int(share * b), math.ceil(len(self.queue) / self.check)), t + self.check
                self.reread += len(self.queue)
            extra, self.queue = self.queue[:self.n_again], self.queue[self.n_again:]
            if self.n_long:
                if t % self.refresh == 0:
                    law = T.weight + T.weight_sum / self.norm2.sum() * self.norm2
                    self.law = np.cumsum(0.1 / n + 0.9 * law / law.sum())
                draw = np.searchsorted(self.law, self.rng.random(self.n_long) * self.law[-1], side="right")
                extra = np.union1d(extra, np.minimum(draw, n - 1))
            self.left -= int(np.count_nonzero(self.todo[extra]))
            self.todo[extra] = False
            block = self.order[self.pos:self.pos + max(1, b - len(extra))]
            self.pos += len(block)
            new = block[self.todo[block]]
            self.todo[new] = False
            if len(new) + len(extra):
                return new, extra

    def gradient(self, W):
        prob, T, n, K, d = self.p, self.T, self.p.n, self.p.K, self.p.d
        if self.t and self.t % (self.per_pass * core.REMEAN_PASSES) == 0:
            T.G[...] = prob.full_backproject(T.R) / n                   # rounding control, as core.saga_run
        new, extra = self.rows()
        idx, nb = np.concatenate([new, extra]), len(new)
        # what these rows say, compared with what the table predicts
        res = prob.residuals(W, idx)                                    # charged: one gradient per row
        lp = np.log(np.maximum(prob.probabilities(res, idx), 1e-300))
        dr, dl, old = res - T.R[idx], lp - T.l[idx], T.seen[idx]
        pred = T.predicted(dl, idx)
        if old.any():
            i = idx[old]
            P = 0.5 * (np.exp(lp[old]) + np.exp(T.l[i]))
            w2 = np.maximum(P[:, T.a] * P[:, T.c], 1e-300)              # moves of the pairs of classes that share the probability of the row
            self.val.observe(i, np.sqrt((w2 * (dl[old] @ T.E.T) ** 2).sum(1) / w2.sum(1)))
            wt = self.norm2[i][:, None]
            self.tn = 0.8 * self.tn + 0.2 * float((dr[old] * pred[old] * wt).sum())
            self.td = 0.8 * self.td + 0.2 * float((pred[old] ** 2 * wt).sum())
            self.theta = min(1.0, max(0.0, self.tn / self.td)) if self.td > 0 else self.theta
        if self.pbar > 0:                                               # wide shape: the entry is taken after the row's own move
            w = np.r_[np.full(nb, self.left / n / max(nb, 1)), np.full(len(extra), 1.0 / n)]
            lp, res = T.own_move(idx, lp, res, dr - self.theta * pred, self.theta, self.o["own"] * self.eta * self.pbar * w * self.norm2[idx])
            dr, dl = res - T.R[idx], lp - T.l[idx]
            pred = T.predicted(dl, idx)
        # the estimate, then the table
        g = T.G + prob.lam * W + (self.theta * T.model(W) if T.paid else 0.0)
        both = np.hstack([dr, pred])
        B = prob.backproject(both[:nb], idx[:nb]) if nb else np.zeros((2 * K, d))
        A = prob.backproject(both[nb:], idx[nb:]) if len(extra) else np.zeros((2 * K, d))
        if nb:
            g += (B[:K] - self.theta * B[K:]) * (self.left / n / nb)
            self.left -= nb
        g += (A[:K] - self.theta * A[K:]) / n
        T.write(idx, res, lp, A[:K] + B[:K], A[K:] + B[K:])
        self.val.at[idx] = self.val.travel
        self.t += 1
        return g

    def second_moment(self, V, g):
        """20 times per pass, and at updates 1, 2, 4, ...: V = beta2 V + (1 - beta2) H; in the first pass, H of the rows seen and the prior."""
        o, T, D, lam, u = self.o, self.T, self.D, self.p.lam, self.t - 1
        if u < self.next_refresh and not (self.root is not None and not self.first):
            return V
        T.pay()
        p, ridge = 1.0, lam
        if self.first:
            w0 = o["prior"] * D / (o["prior"] * D + T.nseen)
            V = T.H * (self.p.n / T.nseen)
            V = (1.0 - w0) * V + (w0 * float(np.trace(V)) / float(np.trace(self.V0))) * self.V0
            p = 1.0 - 0.5 / (1.0 + (u + 1) * self.p.b / (o["ramp"] * D)) if o["ramp"] > 0 else 1.0
            ridge = max(lam, o["guard"] * self.unit / T.nseen)
        else:
            V = o["beta2"] * V + (1.0 - o["beta2"]) * T.H
        self.solve = self.root = None
        if p == 1.0:
            try:
                M = V.copy()
                M[np.diag_indices(D)] += ridge
                self.solve = scipy.linalg.cho_factor(M, lower=True, overwrite_a=True, check_finite=False)
            except np.linalg.LinAlgError:
                pass
        if self.solve is None:
            e, X = np.linalg.eigh(0.5 * (V + V.T))
            e = np.maximum(e, 0.0) + ridge
            self.root = (X * (e ** -p * float(e.mean()) ** (p - 1.0))) @ X.T
        self.next_refresh = u + min(self.refresh, max(1, u))
        return V

    def step(self, m, V):
        o, T, t = self.o, self.T, self.t
        eta = max(self.lr, min(1.0, o["first"] / (t + 2.0 * self.D / self.p.b))) if self.first and o["first"] > 0 else self.lr
        mh = (T.Q.T @ m).ravel()
        N = self.root @ mh if self.solve is None else scipy.linalg.cho_solve(self.solve, mh, check_finite=False)
        return self.travelled(eta, T.Q @ N.reshape(self.p.K - 1, self.p.d))

    def travelled(self, eta, N):
        """The step eta N, shortened to the longest move allowed; the path grows by its length."""
        o, T, val, t = self.o, self.T, self.val, self.t
        length = eta * math.sqrt(max(2.0 * float((T.psum / T.nseen) @ ((N @ self.Path) * N).sum(1)), 0.0))
        most = min(1.0, max(min(val.limit, o["travel"] * self.p.b / self.p.n), o["start"] / t if self.first else 0.0))
        if length > most:
            eta, length, self.shortened = eta * most / length, most, self.shortened + 1
        val.travel += length
        val.speed = 0.7 * val.speed + 0.3 * length
        self.eta = eta
        return eta * N

    def report(self):
        return {"updates": self.t, "shortened": self.shortened, "theta": self.theta, "reread": self.reread / self.p.n, "paid": self.T.paid / self.p.n,
                "travel": self.val.travel, "ratio": self.val.ratio, "clipped": self.shortened, "paid_per_row": self.reread / self.p.n}


class WideTable(DenseTable):
    """Dense data, D > D_MAX: the same method; V is one d x d matrix per pair of classes and the step is found by a few conjugate-gradient steps on it."""
    default, table = WIDE, PairTable

    def start(self, rec):
        n, K, d, L = self.p.n, self.p.K, self.p.d, len(self.T.a)
        self.spec, self.X = scipy.linalg.eigh(self.Sigma, driver="evd", check_finite=False)
        self.spec, self.trace = np.maximum(self.spec, 0.0), float(np.trace(self.Sigma))
        self.x = np.zeros((K, d), dtype=np.float32)                     # the solution carried by the conjugate gradients
        rec.note_memory(2 * n * K + n * L + 6 * n + 6 * K * d + (3 * L // 2 + 4) * d * d)

    def second_moment(self, V, g):
        """First pass: a multiple of the second moment of the data (nothing is paid). Afterwards V = beta2 V + (1 - beta2) H, 20 times per pass."""
        o, T, lam, u, n, d, K1, L = self.o, self.T, self.p.lam, self.t - 1, self.p.n, self.p.d, self.p.K - 1, len(self.T.a)
        if self.first:
            if u >= self.next_refresh:
                self.scale = 2.0 * float(T.weight[T.seen].sum()) / T.nseen / self.trace
                p = 1.0 - 0.5 / (1.0 + (u + 1) * self.p.b / (o["ramp"] * d))
                e = self.scale * self.spec + lam
                self.e = e ** -p * float(e.mean()) ** (p - 1.0)
                self.pbar = float(self.e @ self.spec) / self.trace if o["own"] > 0 and o["own_first"] else 0.0
                self.next_refresh = u + min(self.refresh, max(1, u))
            return V
        if V is not None and u < self.next_refresh:
            return V
        T.pay()
        b2 = np.float32(o["beta2"])
        if V is None:
            V = np.repeat((self.scale / self.p.K * self.Sigma).astype(np.float32)[None], L, 0)
        V *= b2
        for j in range(L):
            V[j] += ((np.float32(1.0) - b2) * np.float32(n / T.nseen)) * T.H[j].astype(np.float32)
        # the preconditioner S (x) (A + lam I): one factor of size d, one of size K - 1
        tr = np.einsum("jii->j", V).astype(float)
        S = T.EQ.T @ (tr[:, None] * T.EQ) * (K1 / (2.0 * tr.sum())) + 0.02 * np.eye(K1)
        Sinv = T.Q @ np.linalg.inv(S) @ T.Q.T
        M = (2.0 / K1) * V.sum(0).astype(float)
        trA, probes = float(np.trace(M)), self.rng.choice([-1.0, 1.0], (4, d))
        AZ = probes @ M
        M[np.diag_indices(d)] += lam + 1e-7 * trA / d
        fac = scipy.linalg.cho_factor(M, lower=True, overwrite_a=True, check_finite=False)
        if o["own"] > 0:                                                # mean of x^T P x / |x|^2 in the metric P of the step (four random probes, no data)
            self.pbar = float((probes * scipy.linalg.cho_solve(fac, AZ.T, check_finite=False).T).sum()) / (4.0 * trA) * float(np.trace(Sinv)) / K1
        self.fac, self.Sinv = (fac[0].astype(np.float32), True), Sinv.astype(np.float32)
        self.Vx = T.apply(V, self.x)
        self.next_refresh = u + self.refresh
        return V

    def step(self, m, V):
        o, T, t, lam = self.o, self.T, self.t, self.p.lam
        mh = T.Q @ (T.Q.T @ m)
        if self.first:
            return self.travelled(max(self.lr, min(1.0, o["first"] / (t + 2.0 * self.p.d / self.p.b))), ((mh @ self.X) * self.e) @ self.X.T)

        def solve(q):
            return self.Sinv @ scipy.linalg.cho_solve(self.fac, q.T, check_finite=False).T
        x, Vx = self.x, self.Vx
        q, rz, u = (mh - Vx - lam * x).astype(np.float32), 0.0, None    # what the solution of the previous update leaves
        for _ in range(o["cg"]):
            y = solve(q)
            before, rz = rz, float(np.vdot(q, y))
            u = y + np.float32(rz / before) * u if before > 0 else y
            Vu = T.apply(V, u)
            a = np.float32(rz / max(float(np.vdot(u, Vu)) + lam * float(np.vdot(u, u)), 1e-300))
            x, Vx, q = x + a * u, Vx + a * Vu, q - a * (Vu + np.float32(lam) * u)
        x = x - x.mean(0)                                               # rounding puts a part of x along (1, ..., 1) in the classes, which V does not see
        self.x, self.Vx = x, Vx
        return self.travelled(self.lr, (x if o["cg"] else solve(mh.astype(np.float32))).astype(float))


def own_correction(P, T, rho):
    """(I + rho (diag p - p p^T))^(-1) (p - t), row by row: the change of the residual once the row has moved its own logits (one Newton step)."""
    r = rho[:, None]
    a = 1.0 / (1.0 + r * P)
    x = a * (P - T)
    return x + r * a * P * (P * x).sum(1, keepdims=True) / (a * P).sum(1, keepdims=True)


class DiagonalTable:
    """Sparse data: the table keeps no curvature of the rows; S_t is the exact diagonal of the mean curvature at the table points."""

    def __init__(self, prob, seed, rec, given=None):
        o = self.o = options(DIAGONAL, given)
        n, K, d, b = prob.n, prob.K, prob.d, prob.b
        self.p, self.t, self.beta1 = prob, 0, o["beta1"]
        self.norm2, rms = prob.feature_stats()
        c0 = (K - 1.0) / (K * K)
        self.R, self.G = np.zeros((n, K)), np.zeros((K, d))
        self.C, self.S = np.full((n, K), c0), np.tile(rms ** 2 * c0, (K, 1))     # p (1 - p) of every row, and its mean against x^2
        self.tr = float(self.S.sum())
        self.pbar = float((self.S / np.sqrt(self.S + prob.lam)).sum()) / self.tr  # mean of x_i^T P x_i / |x_i|^2 in the metric P of the step
        self.lr = o["kappa"] * o["c"] * b / (self.pbar * float(self.norm2.mean()))   # a row of mean length moves its own logits by c times its residual
        rec.note_memory(2 * n * K + 5 * K * d + 2 * n)
        self.rng, self.credit = np.random.default_rng([seed, 77]), None
        self.order, self.pos, self.per_pass = self.rng.permutation(n), 0, max(1, round(n / b))

    def rows(self):
        n, b, o = self.p.n, self.p.b, self.o
        if self.pos >= len(self.order):
            self.pos, self.order = 0, self.rng.permutation(n)
            if o["law"] > 0:                                            # a row of small curvature takes part in fewer rounds
                a = self.C.sum(1) * self.norm2
                freq = 1.0 / (1.0 + np.maximum(0.0, -np.log(np.maximum(a / a.mean(), 1e-300))) / o["law"])
                self.credit = (self.rng.random(n) if self.credit is None else self.credit) + freq
                take = self.credit >= 1.0
                self.credit -= take
                self.order = self.order[take[self.order]]
        idx = self.order[self.pos:self.pos + b]
        weight = (len(self.order) - self.pos) / n / len(idx)            # (rows of this round not yet visited) / n
        self.pos += len(idx)
        return idx, weight

    def gradient(self, W):
        prob, n = self.p, self.p.n
        if self.t and self.t % (self.per_pass * core.REMEAN_PASSES) == 0:
            self.G[...] = prob.full_backproject(self.R) / n
        idx, weight = self.rows()
        res = prob.residuals(W, idx)
        P, old = prob.probabilities(res, idx), self.R[idx]
        new = old + own_correction(P, P - (res - old), (self.o["implicit"] * self.lr * weight * self.pbar) * self.norm2[idx])
        dG = prob.backproject(new - old, idx)
        g = self.G + prob.lam * W + weight * dG
        self.G += dG / n
        self.R[idx] = new
        Pn = prob.probabilities(new, idx)
        cn = Pn * (1.0 - Pn)
        self.S += prob.backproject(cn - self.C[idx], idx, squared=True) / n
        self.tr += float((cn - self.C[idx]).sum(1) @ self.norm2[idx]) / n
        self.C[idx] = cn
        self.t += 1
        return g

    def second_moment(self, V, g):
        b2 = self.o["beta2"]
        return b2 * (0.0 if V is None else V) + (1.0 - b2) * np.maximum(self.S, 0.0)

    def step(self, m, V):
        den = np.sqrt(V / (1.0 - self.o["beta2"] ** self.t) + self.p.lam)
        s = self.lr * m / den
        core.gauge(s)
        self.pbar = float((self.S / den).sum()) / max(self.tr, 1e-300)
        return s

    def report(self):
        return {"updates": self.t}


def feed(prob, seed, rec, given=None):
    """The shape of the second moment depends on the sizes only."""
    shape = DiagonalTable if prob.sparse else DenseTable if (prob.K - 1) * prob.d <= D_MAX else WideTable
    return shape(prob, seed, rec, given)


def run(prob, seed, rec, given=None):
    f = feed(prob, seed, rec, given)
    W = adam(prob, rec, f)
    LAST.clear()
    LAST.update(f.report())
    return W


def run_mc(prob, cfg, seed, rec, opt):
    """Entry of the development driver."""
    return run(prob, seed, rec, {k: v for k, v in opt.items() if k != "dbg"})
