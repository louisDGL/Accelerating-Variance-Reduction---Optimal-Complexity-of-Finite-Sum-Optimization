"""latephase_v2fm: ramp_v2 plus, on its RampSAGA part when d <= full (dense rows), the full d x d metric of latephase_fm (built from the curvatures met in passes 1, 2, 4, 8, ...; no extra read, d^2 arithmetic per visit), the inner products of the extrapolation in that metric; knob mu as in latephase_fm.
ramp_v2 was: Ramp with one change, an end-of-pass extrapolation and a restart of the step's growth on its RampSAGA part (candidate of 29 December 2026, development results only).

The rule in plain words.
  * Which form runs: Ramp's own switch, unchanged (grit_rules.md Section 10). Two classes, full rows, n >= d^2 and d <= 100: RampNewton, verbatim
    (harness/methods/ramp_newton.py). Everywhere else: RampSAGA (harness/methods/ramp_plain.py with its frozen settings) plus the two lines below.
  * At the end of each pass T >= 3 of RampSAGA, let D_T = W_T - W_{T-1} be the displacement of the pass (no read) and <., .> the inner product in diag(M)^-1, the diagonal of the
    metric's inverse.
      - Restart: if <D_T, D_{T-1}> < 0 (the pass turned back), the pass count Te that sets the step's growth is halved, but never below max(1, rfloor (T - 1)), with rfloor = 0.5.
      - Extrapolation: if <D_T, D_{T-1}> > 0 (the pass went on in the same direction), W += mom D_T with mom = 0.5. The table and the average are left as they are.
    Both tests are written below as the sign of the cosine, as in the file they come from; the cosine has the sign of the inner product (unless its denominator under- or overflows).
This is harness/ideas/simp_mr.py at rfloor=0.5, desc=0 with every setting and branch that does not run at these values removed (the descent test on the table's slope, the other
restart rules and safeguards, the adaptive extrapolation, Catalyst); the code that runs is copied unchanged, so the reads equal those of simp_mr[rfloor=0.5,desc=0]. One leftover kept
for that reason: the longest step uses P.mu * lam / lam, equal to P.mu up to rounding. Closest published idea: adaptive restart of accelerated methods (O'Donoghue and Candes 2015),
here a restart of a step schedule tested on successive displacements, with a guarded extrapolation instead of a momentum sequence."""
import numpy as np
from scipy.special import wrightomega                       # w with w + log w = z

KNOBS = {"growth": 1 / 3,       # growth of the step per pass, in units of 1/(mean curvature of the rows)
         "cut": 0.6,            # a row corrects its own entry with its share of the step less cut/(its curvature); 0: with its whole share
         "even": 1,             # 1: from the second pass on, curved rows come more often and each at regular times; 0: every row once a pass, in a new random order
         "jitter": 0.5,         # part of the interval between two visits of a row that is random
         "average": 0.3,        # length of the average that is returned, in passes; 0: the last point
         "share": 1 / 16,       # part of the energy left to the mean direction of the rows by the metric; 1: a diagonal metric
         "columns": 1,          # 1: each column divided by its size; 0: one scale for all of them
         "block": 0,            # visits between two uses of the stored gradients; 0: 8 for two classes, 16 for more
         "group": 8,            # rows treated side by side, at the same point
         "mom": 0.5,            # end of pass: W += mom * (W_T - W_{T-1}) when <D_T, D_{T-1}> > 0 in the norm of diag(M)^-1
         "rfloor": 0.5,         # restart when <D_T, D_{T-1}> < 0: the effective pass count is halved, never below rfloor * (T - 1)
         "full": 64,            # full d x d metric from the end of pass 1 when d <= full; 0: never (ramp_v2)
         "mu": 2}               # with the full metric, longest step: 1 the measured strong convexity s; 0 the ridge alone; 2: 1 for two classes, 0 for more;
                                # 3: for more than two classes, the smallest eigenvalue of the multinomial Hessian model (K blocks, accumulated) in the metric


# ------------------------------------------------------------------ ingredients
class Metric:
    """P = diag(M) - c (Ma)(Ma)': steps are longer in small columns, shorter along the mean row. a, q: means of x and x^2 over the m rows read so far; ahead: a few rows kept in memory."""

    def __init__(self, a, q, m, n, lam, ahead, o, along):
        s = q if m == n else (m * q + 200 * q.mean()) / (m + 200)                       # 200 imaginary rows of usual size, while few are known
        if not o["columns"]:
            s = np.full_like(q, s.mean())
        self.a, self.M, self.along = a, 1 / (s + 4 * lam), along
        e, share = (self.M * a * a).sum(), o["share"]
        rest = (self.M * q).sum() - e + n * lam / (1 / self.M).mean()
        b = max(0.0, 1 - share / (1 - share) * rest / e) if e > 0 and share < 1 else 0.0
        self.Ma, self.c, self.rho, self.mu = self.M * a, b / e if b else 0.0, b / ((1 - b) * e) if b else 0.0, lam * self.M.min()
        plain = (ahead ** 2 @ self.M).sum()
        self.kap = (self.times(ahead) * ahead).sum() / plain if plain > 0 else 1.0

    def times(self, X):                                                                 # rows times P. The direction Ma comes from the data alone: X @ Ma is no evaluation, `along` says so
        return X * self.M - self.c * np.outer(self.along(X, self.Ma), self.Ma)

    def length(self, q):                                                                # mean of |x|_P^2 over rows whose columns have the mean squares q
        return self.kap * (self.M * q).sum()

    def distance(self, W):                                                              # |W| in the norm of P^-1
        return np.sqrt((W * W / self.M).sum() + self.rho * ((W @ self.a) ** 2).sum())

    def stored_gradients(self, W, J, g, lam):
        """Move of length g along the stored gradients J, then the implicit step of the ridge: g (J + lam W)(P^-1 + g lam I)^-1."""
        E = 1 / (1 / self.M + g * lam)
        Y, v = (J + lam * W) * E, self.a * E
        return g * (Y - (self.rho / (1 + self.rho * (self.a * v).sum())) * np.outer(Y @ self.a, v))


class FullMetric:
    """P = (Gc + lam I)^-1 s, s = mean curvature of the rows, Gc = X' diag(c) X / n estimated from the visited rows; then P^1/2 (Gc + lam I) P^1/2 = s I.
    mu (longest step): s, the strong convexity of this quadratic model in the metric (use_mu = 1), or the ridge alone lam * min eig P (use_mu = 0, Ramp's rule)."""

    def __init__(self, Gc, cmean, lam, use_mu):
        d = len(Gc)
        H = (Gc + Gc.T) / 2 / cmean + (lam / cmean) * np.eye(d)
        e, U = np.linalg.eigh(H)
        e = np.maximum(e, lam / cmean)
        self.U, self.e = U, e * cmean                                                     # P^-1 = U diag(self.e) U' / s ... kept as: P = U diag(s / self.e) U'
        self.s = cmean
        self.P = (U * (cmean / self.e)) @ U.T
        self.mu_fit, self.mu_ridge = cmean, lam * cmean / self.e.max()
        self.mu = self.mu_fit if use_mu else self.mu_ridge
        self.a = np.zeros(d)

    def times(self, X):                                                                  # rows times P: arithmetic d^2 per row, on rows already read (module docstring)
        return np.asarray(X) @ self.P

    def distance(self, W):
        Z = W @ self.U
        return np.sqrt((Z * Z * self.e).sum() / self.s)

    def ip(self, X, Y):                                                                  # <X, Y> in the norm of P^-1
        return float(((X @ self.U) * (Y @ self.U) * self.e).sum() / self.s)

    def stored_gradients(self, W, J, g, lam):
        """g (J + lam W)(P^-1 + g lam I)^-1 with P^-1 = U diag(e / s) U'."""
        Y = ((J + lam * W) @ self.U) / (self.e / self.s + g * lam)
        return g * (Y @ self.U.T)


def row_step(v, s, r, y):
    """The new errors q of the rows of a group: q = softmax(v - s (q - r)) - e_y, the errors at the point AFTER the step (v: scores before it, r: stored errors, s: step times |x|^2).
    For a given l the probabilities omega(c - l + log s)/s are explicit; Newton finds the l for which they add up to 1."""
    e, s = np.arange(len(v)), s[:, None]
    c = v + s * r
    c[e, y] += s[:, 0]
    top = v.max(1, keepdims=True)
    low = c.max(1, keepdims=True) - s
    l, ls, last = np.maximum(top + np.log(np.exp(v - top).sum(1, keepdims=True)), low), np.log(np.maximum(s, 1e-300)), np.inf
    for _ in range(200):
        P = wrightomega(c - l + ls) / np.maximum(s, 1e-300)
        S = P.sum(1, keepdims=True)
        move = (S - 1) / (P / (1 + s * P)).sum(1, keepdims=True)
        far, err = np.abs(move), np.abs(S - 1)
        if ((far <= 1e-15 * (1 + np.abs(l))) | (err <= 1e-15) | (far >= last / 2) & (err < 1e-9)).all():
            break
        last, low = far, np.where(S >= 1, np.maximum(low, l), low)
        l = np.maximum(l + move, low)
    q = P / S
    q[e, y] = 0.0
    q[e, y] = -q.sum(1)
    return q


def curvature(q, y):
    """Mean curvature of the softmax at the errors q: tr(C^2)/tr(C), C = diag(p) - pp'. Times |x|_P^2: the curvature of the row."""
    e = np.arange(len(q))
    p = np.maximum(q, 0.0)
    p[e, y] = 1 + q[e, y]
    m = p.argmax(1)
    top = p[e, m].copy()
    p[e, m] = 0.0
    rest, o2, o3 = p.sum(1), (p ** 2).sum(1), (p ** 3).sum(1)
    tr = top * rest + rest - o2
    return np.where(tr > 0, (top ** 2 * (rest ** 2 + 2 * o2) + o2 - 2 * o3 + o2 ** 2) / np.where(tr > 0, tr, 1.0), 0.0)


def visits(T, L, u, rng, o):
    """The order of pass T: (rows in the order of their visits, visits planned for each row). u: what is left of the visits of each row from pass to pass, changed in place."""
    n = len(L)
    if not o["even"]:
        return rng.permutation(n), np.ones(n)
    v = np.clip(1 / (2 * T) + np.sqrt(1 / (4 * T * T) + L / L.mean()), 1 / 4, 50.0)      # a row four times more curved comes twice as often, once the table is good
    count = (np.floor(u + v) - np.floor(u)).astype(int)
    i = np.repeat(np.arange(n), count)
    j = np.concatenate([np.arange(1, k + 1) for k in count])
    time = (j - (u[i] - np.floor(u[i])) + o["jitter"] * (rng.random(len(i)) - 0.5)) / v[i]
    u += v
    return i[np.argsort(np.abs(1 - np.abs(1 - np.abs(time))), kind="stable")], v


# ------------------------------------------------------------------ the method
def run_saga(prob, knobs, seed, rec):
    o, n, d, K, lam = knobs, prob.n, prob.d, prob.K, prob.lam
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    y, B, G = prob.labels(), int(o["block"]) or (8 if K == 2 else 16), int(o["group"])
    order, u = rng.permutation(n), rng.random(n)
    W, J, A = (np.zeros((K, d)) for _ in range(3))                                      # the point; the mean of the stored gradients; the average, which is returned
    r, L = np.zeros((n, K)), np.zeros(n)                                                # the table: last error and last curvature of each row
    s = {"t": 0, "overlap": 1.0, "S": 0.0, "sum": np.zeros(d), "sq": np.zeros(d), "len": 0.0}
    fm = bool(o["full"]) and d <= o["full"] and not prob.sparse
    acc = {"on": fm, "Gc": np.zeros((d, d)), "G1": np.zeros((d, d)), "x2": 0.0, "c": 0.0, "w": 0.0}
    hk = fm and o["mu"] == 3 and K > 2
    if hk:
        acc["Hb"] = np.zeros((K, K, d, d))
    rec.note_memory(n * (K + 2) + 2 * K * d + 64 * d)

    def full(X):
        return X if isinstance(X, np.ndarray) else X.toarray()

    def chunk(rows, eta, N, P, v):
        """Visits of these rows with the step eta; N visits in the whole pass; v: visits planned for each row, None in the first pass. False when the run is over."""
        beta, num, den, w = max(1.0, s["overlap"]), 0.0, 0.0, 1.0
        for j in range(0, len(rows), B):
            block = rows[j:j + B]
            W[:] -= P.stored_gradients(W, J if v is not None else 0.0, eta * len(block) * n / N, lam)
            for k in range(0, len(block), G):
                i = np.array(list(dict.fromkeys(block[k:k + G].tolist())))              # a row met twice in the group is taken once
                x = full(prob.rows(i))                                                  # charged: one read per row
                xP = P.times(x)
                x2 = (xP * np.asarray(x)).sum(1) if isinstance(P, FullMetric) else (xP * x).sum(1)
                if v is None:
                    own = np.full(len(i), eta)
                    s["sum"] += x.sum(0)
                    s["sq"] += (x * x).sum(0)
                else:
                    own = eta / v[i]
                    own = np.maximum(own / 2, own - o["cut"] / np.maximum(L[i], 1e-300))
                q = row_step(x @ W.T, beta * own * x2, r[i], y[i])
                g = own[:, None] * (q - r[i])
                Z, ZP = g.T @ x, g.T @ xP
                W[:] -= ZP
                J[:] += (q - r[i]).T @ x / n
                num += (Z * ZP).sum()                                                   # how much the steps of a group add up: beta shortens them
                den += ((g * g).sum(1) * x2).sum()
                cc = curvature(q, y[i])
                L[i] = np.maximum(cc * x2, L[i] / 10)
                if acc["on"]:                                                           # arithmetic on rows already read: d^2 per row
                    xa, wv = np.asarray(x), (np.ones(len(i)) if v is None else 1 / v[i])
                    acc["Gc"] += (xa * (wv * cc)[:, None]).T @ xa
                    acc["G1"] += (xa * wv[:, None]).T @ xa
                    acc["x2"] += (wv * x2).sum()
                    acc["c"] += (wv * cc).sum()
                    acc["w"] += wv.sum()
                    if hk:                                                              # multinomial Hessian blocks, K^2 d^2 per row, on these passes only
                        pp = np.maximum(q, 0.0)
                        pp[np.arange(len(i)), y[i]] = 1 + q[np.arange(len(i)), y[i]]
                        Dc = wv[:, None, None] * (pp[:, :, None] * np.eye(K)[None] - pp[:, :, None] * pp[:, None, :])
                        acc["Hb"] += np.einsum("ikl,ia,ib->klab", Dc, xa, xa)
                r[i] = q
                if v is None:
                    s["S"] += ((q * q).sum(1) * x2).sum()
                    s["len"] += x2.sum()
            for _ in range(len(block)):
                s["t"] += 1
                w *= 1 - min(1.0, max(3 / (s["t"] + 3), 1 / max(1e-9, o["average"] * n)))
            if (j + B) % 32 == 0 or j + B >= len(rows):
                A[:] += (1 - w) * (W - A)
                w = 1.0
            if rec(A):
                return False
        if den > 0:
            s["overlap"] = (s["overlap"] + num / den) / 2
        return True

    def longest(curv):                                                                  # the ridge stops the growth there: the accelerated step 1/sqrt(n mu L)
        mu = P.mu * lam / lam if lam > 0 else P.mu                                      # = P.mu up to rounding; written so to keep the reads of simp_mr bit for bit
        return 1 / np.sqrt(n * mu * curv) if curv > 0 else np.inf

    def first_step(curv):
        return min(1 / (2 * curv), longest(curv)) if curv > 0 else 0.0

    # --- the first pass: every row once; the step is the distance travelled over the size of the gradients met
    k0 = m = last = min(64, n)
    ahead = full(prob.rows(order[:k0]))
    P, m, D = Metric(ahead.mean(0), (ahead ** 2).mean(0), k0, n, lam, ahead, o, prob.along), 0, 0.0
    eta = first_step((P.times(ahead) * ahead).sum(1).mean() / K)
    while m < n:
        size = min(-(-min(max(24, m // 8), max(1, n // 20)) // B) * B, n - m)
        if not chunk(order[m:m + size], eta, n, P, None):
            return
        m += size
        if 2 * last <= m < n:                                                           # enough new rows: a better metric
            q = s["sq"] / m
            before, P = P.length(q), Metric(s["sum"] / m, q, m, n, lam, ahead, o, prob.along)
            f = P.length(q) / before if before > 0 else 1.0
            L *= f
            s["S"] *= f
            D, last = 0.0, m
        D = max(D, P.distance(W))
        eta = min(D / np.sqrt(s["S"]), longest(L[order[:m]].mean())) if D > 0 else first_step(s["len"] / m / K)
    c, q = min(1.0, eta * L.mean() / o["growth"]) if o["growth"] else 1.0, s["sq"] / n
    before, P = P.length(q), Metric(s["sum"] / n, q, n, n, lam, ahead, o, prob.along)
    L *= P.length(q) / before if before > 0 else 1.0

    def rebuild(P):
        """The full metric from the rows visited since the last rebuild; L rescaled by the change of the mean |x|_P^2 (as ramp_plain does)."""
        if acc["w"] <= 0 or acc["c"] <= 0:
            return P
        before = acc["x2"] / acc["w"]
        if not isinstance(P, FullMetric):                                               # x2 was measured in the metric before the one just made
            before = (P.M * np.diag(acc["G1"])).sum() / acc["w"] - P.c * (P.Ma @ acc["G1"] @ P.Ma) / acc["w"]
        Q = FullMetric(acc["Gc"] / acc["w"], acc["c"] / acc["w"], lam, (K == 2) if o["mu"] in (2, 3) else o["mu"])
        if hk:                                                                          # mu: smallest eigenvalue of P^1/2 (H + lam) P^1/2 on the class-sum-zero subspace
            Ph = (Q.U * np.sqrt(Q.s / Q.e)) @ Q.U.T
            Hm = (acc["Hb"] / acc["w"]).transpose(0, 2, 1, 3).reshape(K * d, K * d)
            S = np.kron(np.eye(K), Ph)
            Mm = S @ Hm @ S + lam * np.kron(np.eye(K), Q.P)
            Bz = np.linalg.qr(np.eye(K)[:, :K - 1] - 1.0 / K)[0]
            Zb = np.kron(Bz, np.eye(d))
            Q.mu = max(float(np.linalg.eigvalsh(Zb.T @ Mm @ Zb).min()), Q.mu_ridge)
            acc["Hb"][:] = 0.0
        after = (Q.P * acc["G1"]).sum() / acc["w"]
        L[:] *= after / before if before > 0 else 1.0
        for k in ("Gc", "G1"):
            acc[k][:] = 0.0
        acc["x2"] = acc["c"] = acc["w"] = 0.0
        return Q

    if fm:
        P = rebuild(P)

    # --- the later passes: the step grows by growth/(mean curvature) at each of them; at the end of each, the restart and the extrapolation
    T, Te, Wp, Dp, restarts, moves = 1, 1.0, W.copy(), None, 0, 0
    while True:
        T += 1
        Te += 1
        if fm and T > 2 and (T - 1) & (T - 2) == 0:                                        # end of passes 2, 4, 8, ...: a new full metric
            P = rebuild(P)
        if fm:
            acc["on"] = T & (T - 1) == 0
        mean = L.mean()
        rows, v = visits(T, L, u, rng, o)
        eta = min((o["growth"] * (c + Te - 1) or 1 / 3) / mean, longest(mean)) if mean > 0 else 0.0
        rec.log(step=eta * mean, overlap=s["overlap"], restarts=restarts, moves=moves)
        size = -(-max(1, n // 20) // B) * B
        for j in range(0, len(rows), size):
            if not chunk(rows[j:j + size], eta, len(rows), P, v):
                return
        D = W - Wp                                                                      # displacement of this pass; no read
        if Dp is not None:                                                              # restart: the pass turned back
            d0, p0, q0 = (P.ip(D, Dp), P.ip(Dp, Dp), P.ip(D, D)) if isinstance(P, FullMetric) else ((D * Dp / P.M).sum(), (Dp * Dp / P.M).sum(), (D * D / P.M).sum())
            c0 = d0 / np.sqrt(p0 * q0) if p0 > 0 and q0 > 0 else 0.0
            if c0 < 0.0:
                Te, restarts = max(1.0, Te / 2, o["rfloor"] * (T - 1)), restarts + 1
        if o["mom"] > 0 and Dp is not None:                                             # extrapolation: the pass went on in the same direction
            dd, pp, ddn = (P.ip(D, Dp), P.ip(Dp, Dp), P.ip(D, D)) if isinstance(P, FullMetric) else ((D * Dp / P.M).sum(), (Dp * Dp / P.M).sum(), (D * D / P.M).sum())
            cs = dd / np.sqrt(pp * ddn) if pp > 0 and ddn > 0 else 0.0
            if dd > 0 and cs > 0.0:
                W[:] += o["mom"] * D
                moves += 1
        Dp, Wp = D, W.copy()


# ================================================================== RampNewton (harness/methods/ramp_newton.py)
RULES = {"block": 64, "grow": 1 / 4, "largest": 1 / 10, "later": 5,                             # first block; next ones: part of the rows read, of all the rows; blocks in a later pass
         "vectors": 7,                                                                          # random vectors for the leverages; up to so many columns the leverages are exact
         "pay": 10.0, "more": 4.0, "still": 0.1, "flat": 1e-12,                                 # rows that pay for the curvature: C, its growth per pass; change of curvature that is not made; model without curvature
         "kept": 0.5, "near": 0.3, "chord": 2.0, "cut": (1 - 1e-6, 0.9),                        # drift after which the factor is renewed; row equation; chord beyond this move; largest s h (few columns, more)
         "memory": 0.75, "errors": 3.0}                                                         # test of the point returned (Q7)


# ------------------------------------------------------------------ Section Q3: random numbers
class Stream:
    """a <- a + constant; the two halves of the 128-bit product a (a xor constant), one xor the other."""
    def __init__(self, a):
        self.a = a % 2 ** 64

    def next(self):
        self.a = (self.a + 0xa0761d6478bd642f) % 2 ** 64
        p = self.a * (self.a ^ 0xe7037ed1a0b428db)
        return (p >> 64) ^ (p % 2 ** 64)


def stream(seed):
    """One sequence for the order of the rows, one for the signs."""
    return Stream(seed * 0x9E3779B97F4A7C15 + 1234567), Stream(seed * 0x9E3779B97F4A7C15 + 7654321)


def permutation(n, s):
    p = list(range(n))
    for i in range(0, n - 1, 2):
        R = s.next()
        for k, half in ((i, R % 2 ** 32), (i + 1, R >> 32)):
            j = k + (half * (n - k) >> 32)
            p[k], p[j] = p[j], p[k]
    return np.array(p, dtype=np.int64)


def signs(d, r, s):
    E = np.empty((r, d))
    for j in range(0, d, 8):
        R = s.next()
        for k in range(min(8, d - j)):
            for v in range(1, r + 1):
                E[v - 1, j + k] = -1.0 if R >> (8 * k + v) & 1 else 1.0
    return E / np.sqrt(r)


# ------------------------------------------------------------------ the loss of a row as a function of its signed score z
def q_(z):
    return np.exp(-np.logaddexp(0.0, 2 * z))                    # error of a row: slope of f is -q


def h_(z):
    return 2 * q_(z) * q_(-z)                                   # curvature 2 q (1 - q)


def chord(z0, z):
    """Q5 (d): curvature with which the model that touches the loss at z has the right value at z0 too."""
    f = lambda x: np.logaddexp(0.0, -2 * x) / 2
    e = z0 - z
    return 2 * np.maximum(0.0, f(z0) - f(z) + q_(z) * e - 1e-6 * (np.abs(z0) + np.abs(z))) / np.maximum(e * e, 1e-30)


def points(A, s, r, k, near):
    """Q5 (c): z with (z - A) k = s (r + q(z)), to the accuracy that the rules ask."""
    z = A.copy()
    far = np.flatnonzero(np.abs(s * (r + q_(A)) / (k + s * h_(A))) > near)
    if len(far):
        a, s, r, k = A[far], s[far], r[far], k[far]
        lo = a + s / k * r
        hi = lo + s / k
        x = np.where(lo >= 0, lo, np.minimum(0.0, hi))
        on = np.ones(len(far), bool)
        for _ in range(60):
            D = (s * (r + q_(x)) - (x - a) * k) / (k + s * h_(x))
            x = np.where(on, np.clip(x + D, lo, hi), x)
            on &= np.abs(D) > near
            if not on.any():
                break
        z[far] = x
    return z


def first_block(n, d, o=RULES):
    """Q4: rows of the first block (counted twice, Q8)."""
    b = -(-max(int(o["block"]), d) // 8) * 8
    return n if b + b // 4 >= n else b


def checkpoints(n, budget):
    """The checkpoints, in visits, at which the compiled program reports (grit.run: the grid of the final test, suite.fine_grid, times n, rounded up)."""
    g = [0.05, 0.1, 0.15, 0.2] + [i / 4 for i in range(1, 33)] + [8 + i / 2 for i in range(1, 25)] + list(range(21, int(budget) + 1))
    return np.unique(np.maximum(1, np.ceil(np.array([c for c in g if c <= budget], float) * n - 1e-6)).astype(np.int64))


def run_newton(prob, knobs, seed, rec):
    o = RULES
    if prob.K != 2 or prob.sparse:
        raise ValueError("RampNewton takes two classes and full rows")
    n, d, lam = prob.n, prob.d, prob.lam
    rng = stream(seed)
    r_ = int(o["vectors"])
    few = d <= r_
    order = permutation(n, rng[0])                              # row i below is the i-th row of this order
    t = 2.0 * np.asarray(prob.labels(), float)[order] - 1
    eye = np.eye(d)
    u = (np.arange(n) * 2654435769 % 2 ** 32 // 2 ** 9) / 2 ** 23    # the number of each row
    w, g, S = np.zeros(d), np.zeros(d), np.zeros((d, d))
    c, h, cs, M, lev, at = (np.zeros(n) for _ in range(6))
    mu, HD, HE, e = 0.0, 0.0, 0.0, 0.0
    P = B = None
    rec.note_memory(8 * n + 3 * d * d)
    zero = np.zeros((2, d))

    def take(a, b):
        """The rows a .. b - 1 of the order: one read each, which pays for their one evaluation, the score A = t w.x, formed under the meter (it counts its multiplications);
        the rest is arithmetic in the study's count, done on a plain copy that the meter does not see (so the column `multiplications` leaves it out)."""
        x = prob.rows(order[a:b])
        return np.asarray(x, float), t[a:b] * np.asarray(x @ w, float)

    def leverages(x):
        return (np.linalg.solve(P, x.T).T * x).sum(1) if few else ((x @ B.T) ** 2).sum(1)

    def pays(s, new, i, C):                                     # Q5 (e), for a row without curvature in S
        f = C * s
        return np.where(u[i] < f * new, np.maximum(new, 1 / np.maximum(f, 1e-300)), 0.0)

    def test(A, first):                                         # Q7: is w better than 0 on the rows of the block?
        nonlocal HD, HE
        gain = np.log(2) - np.logaddexp(0.0, -2 * A)
        D, E = gain.sum(), (gain ** 2).sum()
        if not first:
            return D >= -o["errors"] * np.sqrt(E)
        HD, HE = o["memory"] * HD + D, o["memory"] ** 2 * HE + E
        return HD > o["errors"] * np.sqrt(HE)

    grid, at_k = checkpoints(n, getattr(rec, "budget", 100)), [0]

    def report(visits, passed):
        """rec(point returned) at the blocks where the compiled program reports; True when the run is over."""
        k = at_k[0]
        if k < len(grid) and visits < grid[k]:
            return False
        while at_k[0] < len(grid) and visits >= grid[at_k[0]]:
            at_k[0] += 1
        return rec(np.array([-w, w]) if passed else zero)

    prob.charge(first_block(n, d, o))                           # Q8: the rows of the first block are summed before their visit
    m = 0
    while m < n:                                                # the first pass
        b = -(-max(int(o["block"]), d, min(int(m * o["grow"]), int(n * o["largest"] + 1e-9))) // 8) * 8
        if m + b + b // 4 >= n:
            b = n - m
        i = slice(m, m + b)
        (x, A), ti = take(m, m + b), t[i]
        old, mu = mu, (m + b) * lam
        s = (x * x).sum(1) / mu if m == 0 else leverages(x)
        z = at[i] = points(A, s, np.zeros(b), np.ones(b), o["near"])
        h[i] = h_(z)
        c[i] = -q_(z) - h[i] * z
        r1 = c[i] + h[i] * A
        M[i] = pays(s, h[i], i, o["pay"])
        cs[i] = r1 - M[i] * A
        k = M[i] > 0
        g += (ti * r1) @ x + (mu - old) * w
        S += (x[k].T * M[i][k]) @ x[k]
        P = S + mu * eye
        passed = test(A, True) if m else False
        w = w - np.linalg.solve(P, g)
        g[:] = 0.0
        m += b
        if not few:
            B = np.linalg.solve(np.linalg.cholesky(P).T, signs(d, r_, rng[1]).T).T     # b_v = L^-T D^(-1/2) e_v
        if report(m, passed):
            return
    T, C, last = 1, o["pay"], P
    size = 8 * -(-(-(-n // 8)) // int(o["later"]))
    while True:                                                 # the later passes, same order
        T += 1
        C *= o["more"]
        for a in range(0, n, size):
            i = slice(a, min(a + size, n))
            (x, A), ti = take(a, min(a + size, n)), t[i]
            if T == 2:
                lev[i] = leverages(x)                           # with the last factor of the first pass
            s = np.minimum(lev[i], o["cut"][0 if few else 1] / np.maximum(h[i], 1e-300))
            r = c[i] + h[i] * A
            z = points(A, s, r, 1 - h[i] * s, o["near"])
            new = np.where(np.abs(at[i] - z) > o["chord"], np.maximum(h_(z), chord(at[i], z)), h_(z))
            at[i] = z
            c[i] = -q_(z) - new * z
            r1 = c[i] + new * A
            f = np.maximum(C * s, 1e-300)
            top = np.maximum(new, 1 / f)
            M1 = np.where((M[i] > 0) & (h[i] > o["flat"]), np.minimum(M[i] * new / np.maximum(h[i], 1e-300), top), pays(s, new, i, C))
            M1 = np.where(np.abs(M1 - M[i]) <= o["still"] * np.maximum(M1, M[i]), M[i], M1)
            dM = M1 - M[i]
            k = dM != 0
            g += (ti * (r1 - cs[i] - M[i] * A)) @ x
            S += (x[k].T * dM[k]) @ x[k]
            e += (np.abs(dM) * s).sum()
            h[i], M[i], cs[i] = new, M1, r1 - M1 * A
            fresh = e > o["kept"]
            if fresh:
                last = S + mu * eye
                e = 0.0
            dw = np.linalg.solve(last, g)
            w = w - dw
            g = np.zeros(d) if fresh else g - (S @ dw + mu * dw)
            if report((T - 1) * n + i.stop, test(A, False)):
                return


# ------------------------------------------------------------------ Ramp's switch: the sizes alone choose the form
def newton_form(prob):
    """grit_rules.md Section 10 (grit.engine with SWITCH rows 1, columns 100): d counts every column of the table."""
    return prob.K == 2 and not prob.sparse and prob.n >= prob.d * prob.d and prob.d <= 100


def run(prob, knobs, seed, rec):
    if newton_form(prob):
        return run_newton(prob, knobs, seed, rec)
    return run_saga(prob, knobs, seed, rec)
